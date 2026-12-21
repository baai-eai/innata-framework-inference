# Copyright (c) 2026, BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.utils.generator.quantization import apply_quantization_inplace


@pytest.mark.parametrize("use_smoothquant,use_awq", [(False, False), (True, False), (False, True), (True, True)])
def test_w4a8_packing_and_groupwise_integer_gemm(use_smoothquant, use_awq, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("W4A8 uses CUDA integer GEMM")
    pytest.importorskip("triton")
    torch.manual_seed(19)
    in_features, out_features, group_size = 263, 29, 128
    linear = nn.Linear(in_features, out_features, device="cuda", dtype=torch.bfloat16)
    model = nn.Sequential(linear)
    config = QuantizationConfig(method="w4a8", smoothquant_alpha=0.75)
    input_scale = torch.ones(in_features, device="cuda")
    with torch.inference_mode():
        linear.weight[0].zero_()
        weight = linear.weight.detach().clone()
        bias = linear.bias.detach().cpu()
        if use_smoothquant:
            maxima = torch.linspace(0.5, 8.0, in_features, device="cuda")
            stats_path = tmp_path / "stats.json"
            stats_path.write_text(json.dumps({"activation_amax": {"0": maxima.tolist()}}))
            config.smoothquant_statistics = str(stats_path)
            input_scale *= maxima.pow(0.75) / weight.abs().amax(dim=0).float().clamp_min(1e-5).pow(0.25)
        if use_awq:
            awq_scale = torch.linspace(1.25, 0.75, in_features, device="cuda")
            awq_path = tmp_path / "awq.json"
            awq_path.write_text(json.dumps({"input_scales": {"0": awq_scale.tolist()}}))
            config.awq_scales = str(awq_path)
            input_scale *= awq_scale

        padded_weight = F.pad((weight.float() * input_scale).bfloat16(), (0, -in_features % group_size))
        groups = padded_weight.reshape(out_features, -1, group_size).float()
        w_scale = groups.abs().amax(dim=-1, keepdim=True) / 7
        w_scale[w_scale == 0] = 1
        w_int = (groups / w_scale).round().int().cpu()
        w_scale = w_scale.squeeze(-1).cpu()

        assert apply_quantization_inplace(model, config) == ["0"]
        assert model[0].weight.dtype == torch.uint8
        assert model[0].weight.numel() == padded_weight.numel() // 2
        packed = model[0].weight.T.int().cpu()
        unpacked = torch.stack(((packed & 15), (packed >> 4)), dim=-1).reshape(w_int.shape)
        torch.testing.assert_close((unpacked ^ 8) - 8, w_int)

        inputs = torch.randn(1, 19, in_features, device="cuda", dtype=torch.bfloat16)
        inputs[0, 0].zero_()
        x = F.pad(inputs[0] / input_scale.bfloat16(), (0, -in_features % group_size)).float()
        x_scale = x.abs().amax(dim=-1, keepdim=True) / 127
        x_scale[x_scale == 0] = 1
        x_int = (x / x_scale).round().int().cpu().reshape(x.shape[0], -1, group_size)
        grouped_result = sum(
            (x_int[:, group] @ w_int[:, group].T).float() * w_scale[:, group]
            for group in range(w_int.shape[1])
        )
        expected = (grouped_result * x_scale.cpu() + bias).bfloat16().unsqueeze(0)
        actual = model(inputs).cpu()
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=8e-3)
        torch.testing.assert_close(actual[0, 0], bias, atol=0, rtol=0)
