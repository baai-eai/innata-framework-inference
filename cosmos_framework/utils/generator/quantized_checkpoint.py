# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

"""Native Innata safetensors checkpoints with prepacked WAM Linear weights."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from cosmos_framework.utils.generator.quantization import _Int4Linear, _register_linear_input_scale

PACKED_QUANTIZATION_MANIFEST = "innata_quantization.json"
PACKED_RECIPES = {"fp8-rtn": "fp8", "fp8-sq": "fp8", "w4a8-sq-awq": "w4a8"}
PACKED_SAMPLING_MODE = "dmd2-euler-1v1a"
PACKED_SMOOTHQUANT_ALPHA = 0.75


@dataclass(frozen=True)
class PackedQuantization:
    recipe: str
    method: str
    sampling_mode: str
    source_checkpoint_sha256: str
    modules: tuple[str, ...]
    smoothquant_alpha: float | None
    smoothquant_statistics_sha256: str | None
    awq_scales_sha256: str | None


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read_packed_quantization(checkpoint: Path) -> PackedQuantization | None:
    path = checkpoint / PACKED_QUANTIZATION_MANIFEST
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or type(data.get("format_version")) is not int or data["format_version"] != 1:
        raise ValueError(f"Unsupported Innata packed checkpoint format in {path}")
    recipe = data.get("recipe")
    if not isinstance(recipe, str) or recipe not in PACKED_RECIPES or data.get("method") != PACKED_RECIPES[recipe]:
        raise ValueError(f"Unsupported Innata packed recipe in {path}")
    alpha = None if recipe == "fp8-rtn" else PACKED_SMOOTHQUANT_ALPHA
    if data.get("sampling_mode") != PACKED_SAMPLING_MODE or data.get("smoothquant_alpha") != alpha:
        raise ValueError(f"Unsupported sampling mode or SmoothQuant alpha in {path}")
    modules = data.get("modules")
    if (
        not isinstance(modules, list)
        or not modules
        or any(
            not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)+", name)
            for name in modules
        )
        or len(modules) != len(set(modules))
    ):
        raise ValueError(f"Expected unique packed Linear names in {path}")
    calibration = data.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError(f"Missing calibration provenance in {path}")
    parent = data.get("source_checkpoint_sha256")
    statistics = calibration.get("smoothquant_statistics_sha256")
    awq = calibration.get("awq_scales_sha256")
    if not _is_sha256(parent):
        raise ValueError(f"Invalid source checkpoint fingerprint in {path}")
    if (alpha is None and statistics is not None) or (alpha is not None and not _is_sha256(statistics)):
        raise ValueError(f"Invalid SmoothQuant fingerprint in {path}")
    if (recipe == "w4a8-sq-awq" and not _is_sha256(awq)) or (recipe != "w4a8-sq-awq" and awq is not None):
        raise ValueError(f"Invalid AWQ fingerprint in {path}")
    return PackedQuantization(
        recipe,
        PACKED_RECIPES[recipe],
        PACKED_SAMPLING_MODE,
        parent,
        tuple(modules),
        alpha,
        statistics,
        awq,
    )


class _PackedFloat8Linear(nn.Module):
    """Load ordinary safetensors buffers before constructing the TorchAO weight."""

    def __init__(self, linear: nn.Linear, *, smoothquant: bool):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.high_precision_dtype = linear.weight.dtype
        self.bias = linear.bias
        self.register_buffer("weight", linear.weight.new_empty(linear.weight.shape, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", linear.weight.new_empty((self.out_features, 1), dtype=torch.float32))
        if smoothquant:
            self.register_buffer(
                "_smoothquant_scale", linear.weight.new_empty((self.in_features,), dtype=torch.float32)
            )


def prepare_packed_linears(model: nn.Module, method: str, names: list[str], *, smoothquant: bool = True) -> None:
    """Replace meta Linear shapes before allocating the inference model."""
    if method not in PACKED_RECIPES.values():
        raise ValueError(f"Unsupported packed Linear method {method}")
    for name in names:
        linear = model.get_submodule(name)
        if not isinstance(linear, nn.Linear) or not linear.weight.is_meta:
            raise ValueError(f"Expected a meta Linear at {name} for packed checkpoint loading")
        replacement = (
            _PackedFloat8Linear(linear, smoothquant=smoothquant)
            if method == "fp8"
            else _Int4Linear(linear, packed_checkpoint=True)
        )
        model.set_submodule(name, replacement)


def validate_packed_tensors(
    packed: PackedQuantization,
    state_dict: dict[str, torch.Tensor],
    metadata: dict,
) -> None:
    """Refuse missing or mismatched packed buffers before the DCP copy."""
    expected_scales = {f"model.net.{name}.weight_scale" for name in packed.modules}
    indexed_scales = {key for key in metadata if key.startswith("model.net.") and key.endswith(".weight_scale")}
    if indexed_scales != expected_scales:
        raise ValueError("Packed weight scales do not match the Linear names in the checkpoint manifest")
    expected_input_scales = (
        {f"model.net.{name}._smoothquant_scale" for name in packed.modules}
        if packed.smoothquant_alpha is not None
        else set()
    )
    indexed_input_scales = {
        key for key in metadata if key.startswith("model.net.") and key.endswith("._smoothquant_scale")
    }
    if indexed_input_scales != expected_input_scales:
        raise ValueError("Packed SmoothQuant scales do not match the recipe in the checkpoint manifest")
    suffixes = ("weight", "weight_scale", "_smoothquant_scale") if expected_input_scales else ("weight", "weight_scale")
    for name in packed.modules:
        for suffix in suffixes:
            key = f"model.net.{name}.{suffix}"
            target = state_dict.get(key)
            stored = metadata.get(key)
            if (
                target is None
                or stored is None
                or target.shape != stored.size
                or target.dtype != stored.properties.dtype
            ):
                raise ValueError(f"Packed checkpoint has an incompatible or missing tensor at {key}")


def finish_packed_linears(model: nn.Module, packed: PackedQuantization) -> list[str]:
    """Restore the same FP8 inference representation used by runtime PTQ."""
    names = [name for name, module in model.named_modules() if isinstance(module, (_PackedFloat8Linear, _Int4Linear))]
    canonical = {".".join(part for part in name.split(".") if part != "_orig_mod") for name in names}
    if canonical != set(packed.modules):
        raise ValueError("The constructed packed Linear set differs from the checkpoint manifest")
    if packed.method == "w4a8":
        return sorted(names)

    from torchao.float8.inference import Float8MMConfig
    from torchao.quantization import PerRow
    from torchao.quantization.quantize_.workflows import Float8Tensor
    from torchao.quantization.quantize_.workflows.float8.float8_tensor import QuantizeTensorToFloat8Kwargs
    from torchao.quantization.utils import recommended_inductor_config_setter

    recommended_inductor_config_setter()
    mm_config = Float8MMConfig(use_fast_accum=True)
    activation_config = QuantizeTensorToFloat8Kwargs(torch.float8_e4m3fn, PerRow(), hp_value_lb=1e-12)
    for name in names:
        packed_linear = model.get_submodule(name)
        linear = nn.Linear(packed_linear.in_features, packed_linear.out_features, bias=False, device="meta")
        linear.weight = nn.Parameter(
            Float8Tensor(
                packed_linear.weight,
                packed_linear.weight_scale,
                block_size=[1, packed_linear.in_features],
                mm_config=mm_config,
                act_quant_kwargs=activation_config,
                dtype=packed_linear.high_precision_dtype,
            ),
            requires_grad=False,
        )
        linear.bias = packed_linear.bias
        if packed.smoothquant_alpha is not None:
            _register_linear_input_scale(linear, packed_linear._smoothquant_scale)
        linear.train(packed_linear.training)
        model.set_submodule(name, linear)
    return sorted(names)
