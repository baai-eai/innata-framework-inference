# Copyright (c) 2026, BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.utils.generator.quantization import apply_quantization_inplace


@pytest.mark.parametrize("granularity", ["per_tensor", "per_row"])
@pytest.mark.parametrize("zero_all_weights", [False, True])
def test_runtime_fp8_preserves_bias_for_zero_groups(granularity, zero_all_weights):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Runtime FP8 requires an FP8-capable CUDA device")
    pytest.importorskip("torchao")

    with torch.inference_mode():
        # Match a WAM action FFN shape so TorchAO dispatches the normal GEMM.
        linear = nn.Linear(1280, 3840, device="cuda", dtype=torch.bfloat16)
        model = nn.Sequential(linear)
        inputs = torch.randn(17, 1280, device="cuda", dtype=torch.bfloat16)
        inputs[0].zero_()
        if zero_all_weights:
            linear.weight.zero_()
        else:
            linear.weight[0].zero_()

        apply_quantization_inplace(
            model, QuantizationConfig(method="fp8", fp8_granularity=granularity)
        )
        output = model(inputs)

        assert output.isfinite().all()
        torch.testing.assert_close(output[0], linear.bias, atol=0, rtol=0)
        torch.testing.assert_close(output[:, 0], linear.bias[0].expand(17), atol=0, rtol=0)
        if zero_all_weights:
            torch.testing.assert_close(output, linear.bias.expand_as(output), atol=0, rtol=0)
