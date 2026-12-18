# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

import torch

from cosmos_framework.inference.quantization_calibration import _AWQActivationRows
from cosmos_framework.scripts.calibrate_robocasa_awq import _fit_layer, _w4a8_output


def test_awq_observer_keeps_bounded_rows_and_counts_every_activation():
    capture = _AWQActivationRows(rows_per_module=4)
    values = torch.arange(30, dtype=torch.float32).reshape(10, 3) - 20
    for chunk in values.split(2):
        capture.observe("linear", chunk, chunk.abs())
    snapshot = capture.snapshot()
    assert snapshot["activation_tokens"] == {"linear": 10}
    torch.testing.assert_close(snapshot["activation_abs_mean"]["linear"], values.abs().mean(dim=0))
    rows = snapshot["activation_rows"]["linear"]
    assert rows.shape == (4, 3)
    assert (rows[:, None] == values).all(dim=2).any(dim=1).all()


def test_awq_search_includes_plain_and_smoothquant_identity():
    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(16, 32, generator=generator).bfloat16()
    rows = torch.randn(12, 32, generator=generator).bfloat16()
    rows[:, 0] *= 20
    rows[0] = 0
    mean = rows.float().abs().mean(dim=0)
    reference = rows.float() @ weight.float().T
    for base_scale in (torch.ones_like(mean), torch.linspace(0.1, 2, len(mean))):
        result, metrics = _fit_layer(weight, rows, mean, base_scale, 8, [0.0, 0.25, 0.5, 0.75, 1.0], reference)
        input_scale = torch.tensor(result) * base_scale
        quantized = _w4a8_output(rows, weight, input_scale, 8)
        assert torch.isfinite(quantized).all() and (input_scale > 0).all()
        assert quantized[0].count_nonzero() == 0
        assert metrics["selected_mse"] <= metrics["baseline_mse"]
        torch.testing.assert_close((quantized - reference).square().mean(), torch.tensor(metrics["selected_mse"]))
