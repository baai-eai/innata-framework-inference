# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

"""Export a packed Innata-0 RoboCasa365 quantization recipe."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.inference.robocasa_sampling import checkpoint_fingerprint
from cosmos_framework.utils.generator.quantization import (
    _apply_torchao_quantization,
    _Int4Linear,
    _scale_linear_inputs_inplace,
    _smoothquant_scales,
)
from cosmos_framework.utils.generator.quantized_checkpoint import (
    PACKED_QUANTIZATION_MANIFEST,
    PACKED_RECIPES,
    PACKED_SAMPLING_MODE,
    PACKED_SMOOTHQUANT_ALPHA,
)

_INDEX = "model.safetensors.index.json"
_SQ_FILE = "mixed96-1v1a.stats.json"
_AWQ_FILE = "smoothquant-awq-w4a8.json"
_BASE_SHA256 = "8bf81344fc9116e4cfd865b3204c981784acb0e9cbc595abef333fabe2b57a94"
_PREFIX = "model.net."
_FFN_WEIGHT = re.compile(
    r"^model\.net\.(language_model\.model\.layers\..*\."
    r"(?:gate_proj|up_proj|down_proj)(?:_moe_gen(?:_action)?)?)\.weight$"
)
_MODEL_FILES = (
    "config.json",
    "checkpoint.json",
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


def _pack_linear(
    weight: torch.Tensor, activation_amax: list[float] | None, awq_scales: list[float] | None, method: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise ValueError(f"Expected a BF16 Linear weight, got {weight.dtype} with shape {tuple(weight.shape)}")

    out_features, in_features = weight.shape
    linear = nn.Linear(in_features, out_features, bias=False, device="meta", dtype=weight.dtype)
    linear.weight = nn.Parameter(weight.clone(), requires_grad=False)
    holder = nn.Sequential(linear)
    input_scale = None
    if activation_amax is not None:
        input_scale = _smoothquant_scales(holder, ["0"], {"0": activation_amax}, PACKED_SMOOTHQUANT_ALPHA)["0"]
        if awq_scales is not None:
            awq = torch.as_tensor(awq_scales, dtype=torch.float32, device=weight.device)
            if awq.shape != input_scale.shape or not awq.isfinite().all() or (awq <= 0).any():
                raise ValueError("Invalid AWQ input scales")
            input_scale = input_scale * awq
            if not input_scale.isfinite().all() or (input_scale <= 0).any():
                raise ValueError("Invalid combined SmoothQuant and AWQ input scales")
        _scale_linear_inputs_inplace(holder, {"0": input_scale})

    if method == "w4a8":
        packed = _Int4Linear(linear)
        return packed.weight, packed.weight_scale, input_scale

    if weight.is_cuda:
        _apply_torchao_quantization(
            holder,
            QuantizationConfig(method="fp8", fp8_fast_accum=True),
            lambda module, name: name == "0",
            ["0"],
        )
        return linear.weight.qdata.contiguous(), linear.weight.scale.contiguous(), input_scale

    from torchao.quantization import PerRow
    from torchao.quantization.quantize_.common import KernelPreference
    from torchao.quantization.quantize_.workflows import Float8Tensor

    # Use the same plain weight packing as TorchAO's dynamic FP8 handler.
    # The handler checks GEMM hardware, while from_hp can pack on CPU.
    packed = Float8Tensor.from_hp(
        linear.weight.detach(),
        float8_dtype=torch.float8_e4m3fn,
        granularity=PerRow(),
        kernel_preference=KernelPreference.TORCH,
    )
    zero_scale = packed.scale == 0
    if zero_scale.any():
        packed.qdata.view(torch.uint8).masked_fill_(zero_scale, 0)
        packed.scale.masked_fill_(zero_scale, 1.0)
    return packed.qdata.contiguous(), packed.scale.contiguous(), input_scale


def _export_shard(
    source: Path,
    destination: Path,
    expected_keys: set[str],
    modules: dict[str, str],
    activation_amax: dict[str, list[float]],
    awq_scales: dict[str, list[float]],
    method: str,
    device: torch.device,
) -> tuple[list[str], int]:
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as shard:
        if set(shard.keys()) != expected_keys:
            raise ValueError(f"Safetensors shard does not match the checkpoint index: {source.name}")
        for key in shard.keys():
            tensor = shard.get_tensor(key)
            fqn = modules.get(key)
            if fqn is not None:
                try:
                    tensor, weight_scale, input_scale = _pack_linear(
                        tensor.to(device), activation_amax.get(fqn), awq_scales.get(fqn), method
                    )
                except ValueError as error:
                    raise ValueError(f"{key}: {error}") from error
                tensor = tensor.cpu()
                tensors[f"{_PREFIX}{fqn}.weight_scale"] = weight_scale.cpu()
                if input_scale is not None:
                    tensors[f"{_PREFIX}{fqn}._smoothquant_scale"] = input_scale.cpu()
            tensors[key] = tensor
        save_file(tensors, destination, metadata=shard.metadata())
    total_size = sum(tensor.nbytes for tensor in tensors.values())
    return list(tensors), total_size


def export(
    checkpoint: Path,
    destination: Path,
    recipe: str,
    smoothquant_statistics: Path | None = None,
    awq_scales_path: Path | None = None,
    device: str = "cpu",
) -> None:
    checkpoint = checkpoint.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")
    method = PACKED_RECIPES[recipe]
    if (smoothquant_statistics is not None) != (recipe != "fp8-rtn"):
        raise ValueError("Provide --smoothquant-statistics for fp8-sq and w4a8-sq-awq only")
    if (awq_scales_path is not None) != (recipe == "w4a8-sq-awq"):
        raise ValueError("Provide --awq-scales for w4a8-sq-awq only")
    packing_device = torch.device(device)
    if packing_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA weight packing requires a visible CUDA device")

    if checkpoint_fingerprint(checkpoint) != _BASE_SHA256:
        raise ValueError("These recipes require the evaluated Innata-0-WAM-RoboCasa365 29k BF16 EMA checkpoint")
    source_index = json.loads((checkpoint / _INDEX).read_text(encoding="utf-8"))
    shards: dict[str, set[str]] = defaultdict(set)
    modules = {}
    for key, shard in source_index["weight_map"].items():
        if not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid checkpoint shard: {shard}")
        shards[shard].add(key)
        if match := _FFN_WEIGHT.fullmatch(key):
            modules[key] = match[1]
    if len(modules) != 324:
        raise ValueError(f"Expected 324 RoboCasa FFN weights, found {len(modules)}")

    expected_modules = set(modules.values())
    sq_bytes = None
    sq_digest = None
    activation_amax = {}
    if smoothquant_statistics is not None:
        sq_bytes = smoothquant_statistics.read_bytes()
        sq_digest = hashlib.sha256(sq_bytes).hexdigest()
        activation_amax = json.loads(sq_bytes)["activation_amax"]
        if set(activation_amax) != expected_modules:
            raise ValueError("SmoothQuant statistics must cover exactly the 324 target FFN modules")

    awq_bytes = None
    awq_digest = None
    awq_scales = {}
    if awq_scales_path is not None:
        from cosmos_framework.utils.generator.int4_gemm import INT4_GROUP_SIZE

        awq_bytes = awq_scales_path.read_bytes()
        awq_digest = hashlib.sha256(awq_bytes).hexdigest()
        awq = json.loads(awq_bytes)
        expected = {
            "method": "awq-w4a8-input-scaling",
            "checkpoint_sha256": _BASE_SHA256,
            "sampling_mode": PACKED_SAMPLING_MODE,
            "group_size": INT4_GROUP_SIZE,
            "smoothquant_alpha": PACKED_SMOOTHQUANT_ALPHA,
            "smoothquant_statistics_sha256": sq_digest,
        }
        if any(awq.get(key) != value for key, value in expected.items()):
            raise ValueError("AWQ calibration does not match the checkpoint, sampling mode, or SmoothQuant recipe")
        awq_scales = awq["input_scales"]
        if set(awq_scales) != expected_modules:
            raise ValueError("AWQ calibration must cover exactly the 324 target FFN modules")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        out = Path(temp)
        for name in _MODEL_FILES:
            shutil.copyfile(checkpoint / name, out / name)
        if sq_bytes is not None:
            calibration = out / "calibration"
            calibration.mkdir()
            (calibration / _SQ_FILE).write_bytes(sq_bytes)
            if awq_bytes is not None:
                (calibration / _AWQ_FILE).write_bytes(awq_bytes)

        weight_map = {}
        total_size = 0
        for shard_name, expected_keys in sorted(shards.items()):
            keys, size = _export_shard(
                checkpoint / shard_name,
                out / shard_name,
                expected_keys,
                modules,
                activation_amax,
                awq_scales,
                method,
                packing_device,
            )
            weight_map.update(dict.fromkeys(keys, shard_name))
            total_size += size
            print(f"Exported {shard_name} ({size / 2**30:.2f} GiB)", flush=True)

        source_index["weight_map"] = dict(sorted(weight_map.items()))
        source_index["metadata"]["total_size"] = total_size
        (out / _INDEX).write_text(json.dumps(source_index, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "format_version": 1,
            "method": method,
            "recipe": recipe,
            "sampling_mode": PACKED_SAMPLING_MODE,
            "source_checkpoint_sha256": _BASE_SHA256,
            "modules": sorted(expected_modules),
            "smoothquant_alpha": PACKED_SMOOTHQUANT_ALPHA if sq_digest is not None else None,
            "packing_device": packing_device.type,
            "calibration": {
                "smoothquant_statistics_sha256": sq_digest,
                "awq_scales_sha256": awq_digest,
            },
        }
        (out / PACKED_QUANTIZATION_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if destination.exists():
            raise FileExistsError(f"Output directory already exists: {destination}")
        out.rename(destination)
    print(f"Exported {recipe} to {destination} ({total_size / 2**30:.2f} GiB of tensors)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recipe", choices=tuple(PACKED_RECIPES), required=True)
    parser.add_argument("--smoothquant-statistics", type=Path, help="Activation statistics for the calibrated recipes")
    parser.add_argument("--awq-scales", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Device used to pack Linear weights")
    args = parser.parse_args()
    export(
        args.checkpoint_path, args.output_dir, args.recipe, args.smoothquant_statistics, args.awq_scales, args.device
    )


if __name__ == "__main__":
    main()
