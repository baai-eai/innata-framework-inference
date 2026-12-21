# Copyright (c) 2026, BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed groupwise W4A8 kernels for replicated CUDA inference."""

import torch
import triton
import triton.language as tl

INT4_GROUP_SIZE = 128


@triton.jit
def _int4_gemm_kernel(
    activations,
    activation_scales,
    packed_weights,
    weight_scales,
    bias,
    output,
    rows,
    columns: tl.constexpr,
    groups: tl.constexpr,
    group_size: tl.constexpr,
    has_bias: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) * block_m + tl.arange(0, block_m)
    column = tl.program_id(1) * block_n + tl.arange(0, block_n)
    k = tl.arange(0, group_size)
    total = tl.full((block_m, block_n), 0, tl.float32)
    for group in range(groups):
        input_channel = group * group_size + k
        x = tl.load(
            activations + row[:, None] * (groups * group_size) + input_channel[None, :],
            row[:, None] < rows,
            other=0,
        )
        bits = tl.load(
            packed_weights + (input_channel[:, None] // 2) * columns + column[None, :],
            column[None, :] < columns,
            other=0,
        ).to(tl.int32)
        nibble = (bits >> (4 * (k[:, None] % 2))) & 15
        weight = ((nibble ^ 8) - 8).to(tl.int8)
        group_result = tl.dot(x, weight, out_dtype=tl.int32)
        scale = tl.load(weight_scales + group * columns + column, column < columns, other=0)
        total += group_result.to(tl.float32) * scale[None, :]
    activation_scale = tl.load(activation_scales + row, row < rows, other=0)
    total *= activation_scale[:, None]
    if has_bias:
        total += tl.load(bias + column, column < columns, other=0)[None, :].to(tl.float32)
    tl.store(
        output + row[:, None] * columns + column[None, :],
        total,
        (row[:, None] < rows) & (column[None, :] < columns),
    )


@torch.library.triton_op("cosmos_framework::int4_gemm", mutates_args={})
def int4_gemm(
    activations: torch.Tensor,
    activation_scales: torch.Tensor,
    packed_weights: torch.Tensor,
    weight_scales: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Multiply signed INT8 activations by packed signed INT4 weights."""
    rows = activations.shape[0]
    groups, columns = weight_scales.shape
    output = torch.empty((rows, columns), dtype=output_dtype, device=activations.device)
    block_m, block_n = 16, 64
    grid = (triton.cdiv(rows, block_m), triton.cdiv(columns, block_n))
    torch.library.wrap_triton(_int4_gemm_kernel)[grid](
        activations,
        activation_scales,
        packed_weights,
        weight_scales,
        bias,
        output,
        rows,
        columns,
        groups,
        INT4_GROUP_SIZE,
        bias is not None,
        block_m,
        block_n,
    )
    return output
