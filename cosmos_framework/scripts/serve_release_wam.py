# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

"""Serve an Innata RoboDojo or RoboCasa HF EMA checkpoint for closed-loop evaluation."""

import argparse
import json
import os
from pathlib import Path

from cosmos_framework.inference.release_models import WAM_CHECKPOINT_NAMES, read_hf_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    release_names = " or ".join(WAM_CHECKPOINT_NAMES.values())
    parser.add_argument("--checkpoint-path", type=Path, required=True, help=f"Local HF directory for {release_names}")
    parser.add_argument("--vae-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--quantization-method", choices=("fp8",))
    parser.add_argument("--fp8-granularity", choices=("per_row", "per_tensor"), default="per_row")
    parser.add_argument("--fp8-weight-dtype", choices=("e4m3", "e5m2"), default="e4m3")
    parser.add_argument("--fp8-fast-accum", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fp8-activation-dtype", choices=("e4m3", "e5m2"), default="e4m3")
    parser.add_argument("--quantization-include-regex", action="append")
    parser.add_argument("--quantization-exclude-regex", action="append", default=[])
    parser.add_argument("--profile-request", type=int, help="Write kernel timings for this 1-based request")
    parser.add_argument(
        "--profile-full-request",
        action="store_true",
        help="Trace the selected request, including all denoising steps",
    )
    parser.add_argument("--calibration-output", type=Path)
    parser.add_argument("--calibration-save-every", type=int, default=1)
    parser.add_argument("--smoothquant-statistics", type=Path)
    parser.add_argument("--smoothquant-alpha", type=float, default=0.5)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--cuda-graphs", action="store_true", help="Enable CUDA graphs for compiled language blocks")
    args = parser.parse_args()

    if args.calibration_save_every <= 0:
        parser.error("--calibration-save-every must be positive")
    if args.profile_request is not None and args.profile_request <= 0:
        parser.error("--profile-request must be positive")
    if args.profile_full_request and args.profile_request is None:
        parser.error("--profile-full-request requires --profile-request")
    if args.cuda_graphs and args.eager:
        parser.error("--cuda-graphs requires compiled inference")
    if args.calibration_output is not None and (args.quantization_method is not None or not args.eager):
        parser.error("--calibration-output requires eager BF16 inference (--eager without quantization)")
    if args.smoothquant_statistics is not None and args.quantization_method != "fp8":
        parser.error("--smoothquant-statistics requires --quantization-method fp8")

    checkpoint = args.checkpoint_path.resolve(strict=True)
    vae = args.vae_path.resolve(strict=True)
    profile = read_hf_config(checkpoint).get("innata_wam_profile")
    if profile not in WAM_CHECKPOINT_NAMES or not (checkpoint / "model.safetensors.index.json").is_file():
        parser.error(f"--checkpoint-path must be an exported {release_names} HF EMA checkpoint")
    if not vae.is_file() or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("use a local Wan2.2 VAE and one process per GPU")
    if (args.calibration_output is not None or args.profile_request is not None) and profile != "robocasa":
        parser.error("Calibration and profiling currently support RoboCasa only")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    from cosmos_framework.inference.common.init import init_script

    init_script(env={"COSMOS_TRAINING": "0", "COSMOS_INTERNAL": "0"})

    import torch
    import uvicorn

    from cosmos_framework.inference.action_server import DistributedActionService, initialize_single_rank_distributed
    from cosmos_framework.inference.action_serving import create_app
    from cosmos_framework.inference.args import OmniSetupOverrides
    from cosmos_framework.inference.robocasa_serving import RoboCasaService
    from cosmos_framework.utils import misc

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    overrides = [
        "model.config.ema.enabled=false",
        "model.config.fixed_sequence_length.enabled=false",
        "model.config.action_tower_und_short_tokens=0",
        "model.config.action_tower_init=checkpoint",
        "model.config.action_tower_attention_backend=flash3",
        "model.config.compile.mix_order_reduction_split_size=null",
        "model.config.tokenizer.bucket_name=''",
        f"model.config.tokenizer.vae_path={json.dumps(str(vae))}",
    ]
    if profile == "robodojo":
        overrides.append("model.config.rectified_flow_training_config.train_time_weight=uniform")
    output = args.output_dir.resolve()
    setup = OmniSetupOverrides(
        checkpoint_path=str(checkpoint),
        output_dir=output,
        experiment_overrides=overrides,
        use_torch_compile=not args.eager,
        quantization_method=args.quantization_method,
        quantization_fp8_granularity=args.fp8_granularity,
        quantization_fp8_weight_dtype=args.fp8_weight_dtype,
        quantization_fp8_activation_dtype=args.fp8_activation_dtype,
        quantization_fp8_fast_accum=args.fp8_fast_accum,
        quantization_smoothquant_statistics=str(args.smoothquant_statistics.resolve(strict=True))
        if args.smoothquant_statistics is not None else None,
        quantization_smoothquant_alpha=args.smoothquant_alpha,
        quantization_include_regex=args.quantization_include_regex or [
            r"^language_model\.model\.layers\..*\.(gate_proj|up_proj|down_proj)(?:_moe_gen(?:_action)?)?$"
        ],
        quantization_exclude_regex=args.quantization_exclude_regex,
        compiled_region="language",
        compile_dynamic=False,
        use_cuda_graphs=args.cuda_graphs,
        guardrails=False,
        dp_shard_size=1,
        dp_replicate_size=1,
        cp_size=1,
        cfgp_size=1,
    ).build_setup()
    info = {
        "checkpoint_path": str(checkpoint),
        "output_dir": str(output),
        "weight_variant": "ema",
        "ema_weights": True,
        "compile": not args.eager,
        "cuda_graphs": args.cuda_graphs,
        "quantization": {
            "method": setup.quantization_method,
            "granularity": setup.quantization_fp8_granularity,
            "weight_dtype": setup.quantization_fp8_weight_dtype,
            "activation_dtype": setup.quantization_fp8_activation_dtype,
            "fast_accum": setup.quantization_fp8_fast_accum,
            "smoothquant_statistics": setup.quantization_smoothquant_statistics,
            "smoothquant_alpha": setup.quantization_smoothquant_alpha,
            "include_regex": setup.quantization_include_regex,
            "exclude_regex": setup.quantization_exclude_regex,
        },
        "reuse_small_action_metadata": True,
    }
    if profile == "robodojo":
        info["sft_profile"] = profile
    initialize_single_rank_distributed()
    try:
        pipe = setup.get_inference_cls().create(setup)
        service_class = RoboCasaService if profile == "robocasa" else DistributedActionService
        if args.profile_request is not None:
            class ProfiledService(service_class):
                requests_seen = 0

                def execute(self, request, batch):
                    self.requests_seen += 1
                    if self.requests_seen != args.profile_request:
                        return super().execute(request, batch)
                    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                    torch.cuda.reset_peak_memory_stats()
                    original_velocity = self.model._get_velocity
                    trace = None
                    forward_count = 0

                    def profile_first_velocity(**kwargs):
                        nonlocal trace
                        if trace is not None:
                            return original_velocity(**kwargs)
                        with torch.profiler.profile(activities=activities) as trace:
                            value = original_velocity(**kwargs)
                            torch.cuda.synchronize()
                        return value

                    def mark_velocity(**kwargs):
                        nonlocal forward_count
                        forward_count += 1
                        with torch.profiler.record_function("wam.denoiser_forward"):
                            return original_velocity(**kwargs)

                    self.model._get_velocity = (
                        mark_velocity if args.profile_full_request else profile_first_velocity
                    )
                    try:
                        if args.profile_full_request:
                            torch.cuda.synchronize()
                            with torch.profiler.profile(activities=activities) as trace:
                                with torch.profiler.record_function("wam.execute"):
                                    result = super().execute(request, batch)
                                torch.cuda.synchronize()
                        else:
                            result = super().execute(request, batch)
                    finally:
                        del self.model._get_velocity
                    if trace is None or (args.profile_full_request and not forward_count):
                        raise RuntimeError("The selected request did not execute a velocity forward")
                    rows = [
                        {
                            "name": entry.key,
                            "count": entry.count,
                            "self_cpu_us": entry.self_cpu_time_total,
                            "self_device_us": entry.self_device_time_total,
                        }
                        for entry in trace.key_averages()
                    ]
                    if args.profile_full_request:
                        trace.export_chrome_trace(str(output / "kernel-trace.json.gz"))
                    summary = {
                        "request_number": self.requests_seen,
                        "profile_scope": "full_request" if args.profile_full_request else "first_denoiser_forward",
                        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "events": rows,
                    }
                    if args.profile_full_request:
                        summary["denoiser_forward_count"] = forward_count
                    (output / "kernel-profile.json").write_text(json.dumps(summary, indent=2) + "\n")
                    return result

            service_class = ProfiledService
        if args.calibration_output is not None:
            from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
            from cosmos_framework.inference.quantization_calibration import ActivationCalibration

            class CalibratingRoboCasaService(service_class):
                def execute(self, request, batch):
                    result = super().execute(request, batch)
                    calibration.finish_request(args.calibration_save_every)
                    return result

            service = CalibratingRoboCasaService(pipe, None, info)
            calibration = ActivationCalibration(
                service.model.net,
                QuantizationConfig(
                    include_regex=setup.quantization_include_regex,
                    exclude_regex=setup.quantization_exclude_regex,
                ),
                args.calibration_output.resolve(),
            )
            service.model._activation_calibration = calibration
        else:
            service = service_class(pipe, None, info)
        info["quantization"]["matched_modules"] = list(getattr(service.model, "_quantized_module_names", ()))
        info["cuda_memory_after_load_bytes"] = torch.cuda.memory_allocated()
        misc.set_torch_compile_options(recompile_limit=256, use_duck_shape=False)
        app = create_app(service, profile_on_main_thread=args.profile_request is not None)
        uvicorn.run(app, host=args.host, port=args.port, workers=1)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
