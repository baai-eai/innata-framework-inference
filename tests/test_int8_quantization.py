# Copyright (c) 2026, BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from torch import nn

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.utils.generator.quantization import apply_quantization_inplace


@pytest.mark.parametrize("alpha", [None, 0.75], ids=["rtn", "smoothquant"])
def test_runtime_int8_matches_integer_reference(alpha, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("Runtime INT8 uses CUDA integer GEMM")

    torch.manual_seed(19)
    linear = nn.Linear(23, 31, device="cuda", dtype=torch.bfloat16)
    model = nn.Sequential(linear)
    stats_path = None
    with torch.no_grad():
        linear.weight[0].zero_()
        weights = linear.weight.detach().clone()
        bias = linear.bias.detach().clone()
        if alpha is not None:
            maxima = torch.linspace(0.5, 8.0, 23, device="cuda")
            stats_path = tmp_path / "stats.json"
            stats_path.write_text(json.dumps({"activation_amax": {"0": maxima.tolist()}}))
            smooth_scale = maxima.pow(alpha) / weights.abs().amax(dim=0).float().clamp_min(1e-5).pow(1 - alpha)
            weights = (weights.float() * smooth_scale).bfloat16()

    def quantize_reference(values):
        values = values.float()
        scales = values.abs().amax(dim=-1, keepdim=True) / 127
        scales[scales == 0] = 1
        return (values / scales).round().int().cpu(), scales.cpu()

    weight_int, weight_scale = quantize_reference(weights)
    config = QuantizationConfig(
        method="int8",
        smoothquant_statistics=str(stats_path) if stats_path else None,
        smoothquant_alpha=alpha if alpha is not None else 0.5,
    )
    with torch.inference_mode():
        assert apply_quantization_inplace(model, config) == ["0"]
        assert model[0].weight.dtype == torch.int8
        assert model[0].weight_scale.dtype == torch.float32

        for token_count in (1, 7, 19):
            inputs = torch.randn(1, token_count, 23, device="cuda", dtype=torch.bfloat16)
            inputs[0, 0].zero_()
            values = inputs[0] / smooth_scale.bfloat16() if alpha is not None else inputs[0]
            activation_int, activation_scale = quantize_reference(values)
            expected = (activation_int @ weight_int.T).float() * activation_scale * weight_scale.T
            expected = (expected + bias.cpu()).bfloat16().unsqueeze(0)
            torch.testing.assert_close(model(inputs).cpu(), expected, atol=0, rtol=0)

        empty = model(torch.empty(2, 0, 23, device="cuda", dtype=torch.bfloat16))
        assert empty.shape == (2, 0, 31)
