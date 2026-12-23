# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torch import nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict

from cosmos_framework.inference.model import _MmapSafeHuggingFaceStorageReader
from cosmos_framework.scripts.export_quantized_wam import _pack_linear
from cosmos_framework.utils.generator.quantization import _Int4Linear
from cosmos_framework.utils.generator.quantized_checkpoint import (
    PACKED_QUANTIZATION_MANIFEST,
    finish_packed_linears,
    prepare_packed_linears,
    read_packed_quantization,
    validate_packed_tensors,
)


@pytest.mark.parametrize("recipe,method", [("fp8-rtn", "fp8"), ("fp8-sq", "fp8"), ("w4a8-sq-awq", "w4a8")])
def test_packed_linears_load_safetensors_on_prepacked_shapes(tmp_path, recipe, method):
    if method == "fp8":
        pytest.importorskip("torchao")

    smoothquant = recipe != "fp8-rtn"
    manifest = {
        "format_version": 1,
        "recipe": recipe,
        "method": method,
        "sampling_mode": "dmd2-euler-1v1a",
        "source_checkpoint_sha256": "a" * 64,
        "modules": ["block.proj"],
        "smoothquant_alpha": 0.75 if smoothquant else None,
        "calibration": {
            "smoothquant_statistics_sha256": "b" * 64 if smoothquant else None,
            "awq_scales_sha256": "c" * 64 if method == "w4a8" else None,
        },
    }
    (tmp_path / PACKED_QUANTIZATION_MANIFEST).write_text(json.dumps(manifest))
    packed = read_packed_quantization(tmp_path)
    assert packed is not None

    inputs = 256
    outputs = 32
    source = nn.Linear(inputs, outputs, dtype=torch.bfloat16)
    input_scale = torch.linspace(0.5, 1.5, inputs)
    if method == "fp8":
        from torchao.quantization.quantize_.workflows import Float8Tensor

        quantized = Float8Tensor.from_hp(source.weight)
        weight, scale = quantized.qdata, quantized.scale
        if not smoothquant:
            rtn_weight, rtn_scale, rtn_input_scale = _pack_linear(source.weight, None, None, method)
            torch.testing.assert_close(rtn_weight.view(torch.uint8), weight.view(torch.uint8), atol=0, rtol=0)
            torch.testing.assert_close(rtn_scale, scale, atol=0, rtol=0)
            assert rtn_input_scale is None
            weight, scale = rtn_weight, rtn_scale
    else:
        source.register_buffer("_smoothquant_scale", input_scale, persistent=False)
        quantized = _Int4Linear(source)
        weight, scale = quantized.weight, quantized.weight_scale

    shard = "model-00001-of-00001.safetensors"
    prefix = "model.net.block.proj."
    tensors = {
        prefix + "weight": weight,
        prefix + "bias": source.bias.detach(),
        prefix + "weight_scale": scale,
    }
    if smoothquant:
        tensors[prefix + "_smoothquant_scale"] = input_scale
    save_file(tensors, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, shard)}))

    wrapper = nn.Module()
    wrapper.model = nn.Module()
    wrapper.model.net = nn.Module()
    wrapper.model.net.block = nn.Sequential()
    wrapper.model.net.block.add_module("proj", nn.Linear(inputs, outputs, dtype=torch.bfloat16, device="meta"))
    prepare_packed_linears(wrapper.model.net, method, list(packed.modules), smoothquant=smoothquant)
    wrapper.to_empty(device="cpu")
    state = get_model_state_dict(wrapper)
    assert state[prefix + "weight"].dtype == weight.dtype
    assert state[prefix + "weight"].shape == weight.shape

    reader = _MmapSafeHuggingFaceStorageReader(str(tmp_path))
    metadata = reader.read_metadata().state_dict_metadata
    validate_packed_tensors(packed, state, metadata)
    invalid = {**state, prefix + "weight_scale": scale.bfloat16()}
    with pytest.raises(ValueError, match="weight_scale"):
        validate_packed_tensors(packed, invalid, metadata)
    if not smoothquant:
        invalid = {**metadata, prefix + "_smoothquant_scale": metadata[prefix + "weight_scale"]}
        with pytest.raises(ValueError, match="SmoothQuant scales"):
            validate_packed_tensors(packed, state, invalid)
    dcp.load(state_dict=state, storage_reader=reader, no_dist=True)
    assert finish_packed_linears(wrapper.model.net, packed) == ["block.proj"]
    result = wrapper.model.net.block.proj
    if smoothquant:
        torch.testing.assert_close(result._smoothquant_scale, input_scale, atol=0, rtol=0)
    else:
        assert not hasattr(result, "_smoothquant_scale")
        assert not result._forward_pre_hooks
    if method == "fp8":
        assert result.weight.act_quant_kwargs.hp_value_lb == 1e-12
        assert result.weight.mm_config.use_fast_accum
        torch.testing.assert_close(result.weight.qdata.view(torch.uint8), weight.view(torch.uint8), atol=0, rtol=0)
        torch.testing.assert_close(result.weight.scale, scale, atol=0, rtol=0)
    else:
        torch.testing.assert_close(result.weight, weight, atol=0, rtol=0)
        torch.testing.assert_close(result.weight_scale, scale, atol=0, rtol=0)
