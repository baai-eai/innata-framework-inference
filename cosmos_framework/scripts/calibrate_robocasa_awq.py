# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

"""Fit AWQ input scaling for plain and SmoothQuant W4A8 RoboCasa inference."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from cosmos_framework.inference.robocasa_sampling import DMD2_ONE_STEP_SAMPLING, checkpoint_fingerprint
from cosmos_framework.utils.generator.int4_gemm import INT4_GROUP_SIZE
from cosmos_framework.utils.generator.quantization import _quantize_symmetric_rows


def _symmetric_dequantize(values: torch.Tensor, bound: int) -> torch.Tensor:
    quantized, scale = _quantize_symmetric_rows(values, bound)
    return quantized.float() * scale


def _w4a8_output(rows: torch.Tensor, weight: torch.Tensor, input_scale: torch.Tensor, group_size: int) -> torch.Tensor:
    inputs = rows / input_scale.to(rows.dtype)
    weights = (weight.float() * input_scale).to(weight.dtype)
    # Mirror signed W4 per output/input group and signed A8 per activation row.
    quantized_inputs = _symmetric_dequantize(inputs, bound=127)
    quantized_weights = _symmetric_dequantize(weights.view(weights.shape[0], -1, group_size), bound=7)
    result = quantized_inputs @ quantized_weights.reshape_as(weights).T
    return result.to(rows.dtype).float()


def _fit_layer(weight, rows, mean, base_scale, group_size, ratios, reference):
    smooth_mean = (mean / base_scale).clamp_min(1e-6)
    candidates = []
    errors = []
    for ratio in ratios:
        scale = smooth_mean.pow(ratio)
        scale = scale / (scale.amax() * scale.amin()).sqrt()
        candidates.append(scale)
        output = _w4a8_output(rows, weight, base_scale * scale, group_size)
        errors.append((output - reference).square().mean())
    errors = torch.stack(errors).cpu()
    if not torch.isfinite(errors).all():
        raise ValueError("AWQ search produced nonfinite output errors")
    selected = int(errors.argmin())
    return candidates[selected].cpu().tolist(), {
        "ratio": ratios[selected],
        "baseline_mse": float(errors[0]),
        "selected_mse": float(errors[selected]),
        "rows": len(rows),
    }


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@torch.inference_mode()
def fit(args):
    checkpoint = args.checkpoint.resolve(strict=True)
    captured = torch.load(args.activations, map_location="cpu", weights_only=True)
    digest = checkpoint_fingerprint(checkpoint)
    if (
        captured["version"] != 1
        or captured["provenance"]["sampling_mode"] != DMD2_ONE_STEP_SAMPLING
        or captured["provenance"]["checkpoint_sha256"] != digest
    ):
        raise ValueError("Expected 1v1a calibration from the same checkpoint")
    sq_bytes = args.smoothquant_statistics.read_bytes()
    sq_amax = json.loads(sq_bytes)["activation_amax"]
    means, rows = captured["activation_abs_mean"], captured["activation_rows"]
    if not rows or set(rows) != set(means) or set(rows) != set(sq_amax):
        raise ValueError("AWQ and SmoothQuant calibration must cover the same Linear modules")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    names_by_shard = defaultdict(list)
    for name in sorted(rows):
        key = f"model.net.{name}.weight"
        names_by_shard[index[key]].append((name, key))

    base = {
        "version": 1,
        "method": "awq-w4a8-input-scaling",
        "checkpoint_sha256": digest,
        "sampling_mode": DMD2_ONE_STEP_SAMPLING,
        "calibration_requests": captured["requests"],
        "group_size": INT4_GROUP_SIZE,
    }
    plain = {**base, "input_scales": {}, "search": {}}
    smoothed = {
        **base,
        "smoothquant_alpha": args.smoothquant_alpha,
        "smoothquant_statistics_sha256": hashlib.sha256(sq_bytes).hexdigest(),
        "input_scales": {},
        "search": {},
    }
    ratios = [step / args.grid_steps for step in range(args.grid_steps + 1)]
    for shard, pairs in names_by_shard.items():
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as archive:
            for name, key in pairs:
                weight = archive.get_tensor(key).to(args.device)
                sample = rows[name].to(args.device, dtype=weight.dtype)
                activation_mean = means[name].to(args.device)
                maximum = torch.tensor(sq_amax[name], device=args.device, dtype=torch.float32)
                channels = weight.shape[1]
                if (
                    channels % INT4_GROUP_SIZE
                    or sample.ndim != 2 or sample.shape[1] != channels or len(sample) == 0
                    or activation_mean.shape != (channels,) or maximum.shape != (channels,)
                ):
                    raise ValueError(f"{name}: invalid group size or calibration dimensions")
                reference = (sample.float() @ weight.float().T).to(sample.dtype).float()
                weight_amax = weight.float().abs().amax(dim=0).clamp_min(1e-5)
                sq_scale = maximum.clamp_min(1e-5).pow(args.smoothquant_alpha) / weight_amax.pow(
                    1 - args.smoothquant_alpha
                )
                for payload, scale in ((plain, torch.ones_like(sq_scale)), (smoothed, sq_scale.clamp(1e-3, 1e3))):
                    fitted, metrics = _fit_layer(
                        weight, sample, activation_mean, scale, INT4_GROUP_SIZE, ratios, reference
                    )
                    payload["input_scales"][name] = fitted
                    payload["search"][name] = metrics
        print(f"Fitted {len(plain['input_scales'])}/{len(rows)} Linear modules", flush=True)
    _write_json(args.awq_output, plain)
    _write_json(args.smoothquant_awq_output, smoothed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--activations", required=True, type=Path, help="Capture from --awq-calibration-output")
    parser.add_argument("--smoothquant-statistics", required=True, type=Path)
    parser.add_argument("--awq-output", required=True, type=Path)
    parser.add_argument("--smoothquant-awq-output", required=True, type=Path)
    parser.add_argument("--smoothquant-alpha", default=0.75, type=float)
    parser.add_argument("--grid-steps", default=10, type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.grid_steps <= 0 or not 0 <= args.smoothquant_alpha <= 1:
        parser.error("Use positive grid steps, with SmoothQuant alpha in [0, 1]")
    if args.awq_output.resolve() == args.smoothquant_awq_output.resolve():
        parser.error("Set distinct output paths for AWQ and SmoothQuant with AWQ")
    fit(args)


if __name__ == "__main__":
    main()
