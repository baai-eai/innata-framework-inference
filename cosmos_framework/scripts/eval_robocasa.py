# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

"""Run the Innata RoboCasa365 policy on the frozen target50 simulator cases."""

import argparse
import io
import json
import math
import shutil
import sys
import time
import uuid
from pathlib import Path

from cosmos_framework.inference.robocasa_sampling import (
    DMD2_GUIDANCE,
    DMD2_STEP_COUNTS,
    RELEASE_SAMPLING,
    SAMPLING_MODES,
    policy_config_fingerprint,
)

CAMERAS = ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"]
LAYOUT = [
    ["main", "top", 640, 480],
    ["left_wrist", "bottom_left", 320, 240],
    ["auxiliary_0", "bottom_right", 320, 240],
]
SUITES = {"atomic_seen": 900, "composite_seen": 800, "composite_unseen": 800}


def load_cases(path):
    cases = json.loads(path.read_text())["cases"]
    indexed = {}
    for row in cases:
        case = row["case_id"]
        if Path(case).name != case or not case.startswith("target50-") or case in indexed:
            raise ValueError(f"Invalid or duplicate RoboCasa case: {case!r}")
        indexed[case] = row
    return indexed


def make_request(observation, case, path, seed, shift, sampling_mode=RELEASE_SAMPLING):
    import numpy as np
    import torch
    from PIL import Image
    from torch.nn.functional import interpolate

    meta, arrays = observation.metadata, observation.arrays
    match = case["match"]
    if meta["task_name"] != match["task_name"] or meta["case_id"] != case["case_id"]:
        raise ValueError("Simulator returned the wrong task or case")
    if meta["camera_names"] != CAMERAS or meta["control_frequency_hz"] != 20:
        raise ValueError("Unexpected RoboCasa camera order or control frequency")
    if meta["horizon"] != match["official_horizon"]:
        raise ValueError("Simulator changed the official case horizon")
    if meta.get("success_check_interval") != 1:
        raise ValueError("The reference simulator must check success at every control step")
    step = meta["step"]
    if arrays["history_steps"][-1] != step:
        raise ValueError("Expected the current synchronized observation")
    rgb, state = arrays["history_rgb"][-1], arrays["state_history"][-1]
    if rgb.shape != (3, 256, 256, 3) or rgb.dtype != np.uint8 or state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Expected three RGB cameras and finite native State16")

    canvas = torch.zeros((3, 720, 640), dtype=torch.uint8)
    regions = ((0, 0, 640, 480), (0, 480, 320, 240), (320, 480, 320, 240))
    for image, (x, y, width, height) in zip(rgb, regions, strict=True):
        with io.BytesIO() as buffer:
            Image.fromarray(image).save(
                buffer, format="JPEG", quality=95, subsampling=2, optimize=False, progressive=False
            )
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                pixels = torch.from_numpy(np.array(decoded.convert("RGB"))).permute(2, 0, 1)[None].float()
        h, w = pixels.shape[-2:]
        scale = max(width / w, height / h)
        h, w = math.ceil(h * scale), math.ceil(w * scale)
        pixels = interpolate(pixels, (h, w), mode="bilinear", align_corners=False).round_().clamp_(0, 255)
        dx, dy = (w - width) // 2, (h - height) // 2
        canvas[:, y : y + height, x : x + width] = pixels[0, :, dy : dy + height, dx : dx + width]
    canvas[:, 478:482] = 0
    canvas[:, 480:, 318:322] = 0
    Image.fromarray(canvas.permute(1, 2, 0).numpy()).save(path)

    caption = {
        "command": case["command"],
        "embodiment": "panda_omron_mobile__parallel_gripper",
        "duration": "0.8s",
        "fps": 20.0,
        "action_frequency_hz": 20,
        "resolution": {"W": 640, "H": 720},
        "aspect_ratio": "8:9",
        "camera_layout": LAYOUT,
    }
    return {
        "name": f"{case['case_id']}_step{step:05d}",
        "model_mode": "wam",
        "prompt": json.dumps(caption, ensure_ascii=False),
        "vision_path": str(path),
        "fps": 20,
        "action_chunk_size": 16,
        "num_frames": 17,
        "condition_frame_indexes_vision": [0],
        "num_steps": max(DMD2_STEP_COUNTS[sampling_mode]) if sampling_mode in DMD2_STEP_COUNTS else 30,
        "guidance": DMD2_GUIDANCE if sampling_mode in DMD2_STEP_COUNTS else 2.0,
        "shift": shift,
        "seed": seed,
        "extra": {
            "action128": {
                "action_domain": "panda_omron_mobile/native_control12/robocasa365_source_controller_v1",
                "action_dim_mask": [True] * 12,
                "action_fps": 20,
                "camera_layout": LAYOUT,
                "selected_roles": [role[0] for role in LAYOUT],
                "return_video": False,
            },
            "sft": {
                "state_history": [state.tolist()],
                "state_mask_history": [[True] * 16],
                "state_domain": "panda_omron_mobile/state_eef20_base9/current_canonical_tcp_world_v1",
            },
        },
    }


def check_dmd2_sampling(sampling, mode, shift):
    from cosmos_framework.model.generator.diffusion.samplers.joint_euler import joint_euler_schedule

    video_steps, action_steps = DMD2_STEP_COUNTS[mode]
    video_sigmas, action_sigmas = joint_euler_schedule(video_steps, action_steps, video_shift=shift, action_shift=3.0)
    expected = {
        "mode": mode,
        "solver": "euler",
        "video_steps": video_steps,
        "action_steps": action_steps,
        "video_shift": shift,
        "action_shift": 3.0,
        "guidance": DMD2_GUIDANCE,
        "video_sigmas": list(video_sigmas),
        "action_sigmas": list(action_sigmas),
        "network_forwards": max(video_steps, action_steps),
    }
    if not isinstance(sampling, dict) or any(sampling.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Response does not match the RoboCasa {mode} sampling protocol")


def policy_actions(
    http,
    url,
    request,
    checkpoint,
    *,
    sampling_mode=RELEASE_SAMPLING,
    checkpoint_sha256=None,
    policy_config_sha256=None,
    chunk_metrics=None,
):
    import numpy as np

    deadline = time.monotonic() + 1200
    started = time.monotonic()
    while True:
        response = http.post(f"{url}/generate", json=request, timeout=1200)
        if response.status_code != 503 or "Retry-After" not in response.headers or time.monotonic() >= deadline:
            break
        time.sleep(1)
    response.raise_for_status()
    result = response.json()
    if result["status"] != "success":
        raise RuntimeError("WAM inference failed")
    content = result["outputs"][0]["content"]
    meta = content["action128"]
    if (
        meta["checkpoint_path"] != checkpoint
        or meta["weight_variant"] != "ema"
        or meta["action_schema"]["version"] != "robocasa-sft-eval-action-v1"
    ):
        raise ValueError("Unexpected RoboCasa WAM checkpoint or action contract")
    sampling = meta.get("sampling") or {"mode": RELEASE_SAMPLING}
    if sampling.get("mode") != sampling_mode:
        raise ValueError(f"Server did not use requested sampling mode {sampling_mode}")
    if sampling_mode in DMD2_STEP_COUNTS:
        if not checkpoint_sha256 or meta.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError("Unexpected checkpoint fingerprint in DMD2 response")
        check_dmd2_sampling(sampling, sampling_mode, request["shift"])
    if policy_config_sha256 is not None and meta.get("policy_config_sha256") != policy_config_sha256:
        raise ValueError("WAM returned actions using a different policy configuration")
    actions = np.array(content["action"], dtype=np.float32)
    if actions.shape != (16, 12) or not np.isfinite(actions).all():
        raise ValueError("Expected finite native Control12 [16,12]")
    if chunk_metrics is not None:
        chunk_metrics.append(
            {
                "seed": request["seed"],
                "model_seconds": meta.get("elapsed_seconds"),
                "round_trip_seconds": time.monotonic() - started,
                "sampling": sampling,
                "policy_config_sha256": policy_config_sha256,
            }
        )
    return actions


def rollout_policy_identity(receipt):
    """Compare stored fingerprints or reconstruct one from a complete policy configuration."""
    policy_hash = receipt.get("policy_config_sha256")
    policy = receipt.get("policy_config")
    if policy is not None and type(receipt.get("cuda_graphs")) is bool:
        policy = {**policy, "cuda_graphs": receipt["cuda_graphs"]}
    if policy is not None and type(policy.get("cuda_graphs")) is bool and {"quantization", "compile"} <= policy.keys():
        computed_hash = policy_config_fingerprint(policy)
        if policy_hash is not None and computed_hash != policy_hash:
            raise ValueError("Policy fingerprint disagrees with the recorded inference configuration")
        return computed_hash
    return policy_hash if policy_hash is not None else policy


def run_episode(case, directory, environment, http, args, *, checkpoint_sha256=None, stopping=None):
    case_id = case["case_id"]
    suite = case["match"]["suite"]
    shift = 8.0 if args.protocol == "mixed-shift" and suite != "atomic_seen" else 5.0
    sampling_mode = getattr(args, "sampling_mode", RELEASE_SAMPLING)
    policy_config = {key: args.model_info.get(key) for key in ("quantization", "compile")}
    policy_receipt = {"policy_config": policy_config}
    if "cuda_graphs" in args.model_info:
        policy_receipt["cuda_graphs"] = args.model_info["cuda_graphs"]
    policy_config_sha256 = args.model_info.get("policy_config_sha256")
    if policy_config_sha256 is not None:
        policy_receipt["policy_config_sha256"] = policy_config_sha256
    summary_path = directory / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if summary["status"] == "completed":
            if (summary["case_id"], summary["checkpoint"], summary["shift"]) != (case_id, args.checkpoint, shift):
                raise ValueError(f"{case_id}: an existing result uses another policy or protocol")
            if summary.get("sampling_mode", RELEASE_SAMPLING) != sampling_mode or (
                summary.get("checkpoint_sha256") != checkpoint_sha256
            ):
                raise ValueError(f"{case_id}: an existing result uses another sampling mode or checkpoint fingerprint")
            if rollout_policy_identity(summary) != rollout_policy_identity(policy_receipt) or any(
                key in summary and summary[key] != policy_receipt.get(key) for key in ("policy_config", "cuda_graphs")
            ):
                raise ValueError(
                    f"{case_id}: an existing result uses a different inference configuration; use a new output directory"
                )
            return

    import numpy as np
    from robocasa_env_client.client import RemoteError

    request_id = uuid.uuid4().hex
    started = time.monotonic()
    model_seconds = 0.0
    simulation_seconds = 0.0
    directory = directory / request_id
    directory.mkdir(parents=True, exist_ok=False)
    request_dir = directory
    request_scratch = getattr(args, "request_scratch", None)
    if request_scratch is not None and not args.keep_steps:
        request_dir = request_scratch / request_id
        request_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "case_id": case_id,
        "suite": suite,
        "shift": shift,
        "checkpoint": args.checkpoint,
        "weight_variant": "ema",
        "sampling_mode": sampling_mode,
        **policy_receipt,
    }
    if checkpoint_sha256 is not None:
        summary["checkpoint_sha256"] = checkpoint_sha256
    if getattr(args, "renderer_gpu", None) is not None:
        summary.update(renderer_gpu=args.renderer_gpu, renderer_url=args.renderer_url)
    record_latency = getattr(args, "record_latency", False) or sampling_mode in DMD2_STEP_COUNTS
    chunk_metrics = [] if record_latency else None
    observation = None
    try:
        deadline = time.monotonic() + 1800
        while True:
            try:
                observation = environment.create(case_id=case_id, request_id=f"{request_id}-create")
                break
            except RemoteError as exc:
                if exc.status != 429 or time.monotonic() >= deadline:
                    raise
                time.sleep(5)
        chunk = 0
        while not observation.done:
            if stopping is not None and stopping.is_set():
                break
            step = observation.metadata["step"]
            if args.max_control_steps and step >= args.max_control_steps:
                break
            path = request_dir / f"step_{step:05d}.png"
            policy_started = time.monotonic()
            request = make_request(observation, case, path, seed=42 + chunk, shift=shift, sampling_mode=sampling_mode)
            t = time.monotonic()
            commands = policy_actions(
                http,
                args.model_url,
                request,
                args.checkpoint,
                sampling_mode=sampling_mode,
                checkpoint_sha256=checkpoint_sha256,
                policy_config_sha256=policy_config_sha256,
                chunk_metrics=chunk_metrics,
            )
            model_seconds += time.monotonic() - t
            if chunk_metrics is not None:
                chunk_metrics[-1]["policy_seconds"] = time.monotonic() - policy_started
            remaining = observation.metadata["horizon"] - step
            if args.max_control_steps:
                remaining = min(remaining, args.max_control_steps - step)
            commands = commands[:remaining]
            t = time.monotonic()
            observation = environment.step(
                observation, commands, request_id=f"{request_id}-step-{step}", return_transitions=True
            )
            simulation_seconds += time.monotonic() - t
            applied = observation.arrays["applied_actions"]
            np.testing.assert_array_equal(applied, commands[: len(applied)])
            if len(applied) < len(commands) and not observation.done:
                raise RuntimeError("Unexpected partial control chunk")
            if args.keep_steps:
                np.save(path.with_suffix(".npy"), applied)
                path.with_suffix(".json").write_text(json.dumps(request, indent=2) + "\n")
            else:
                path.unlink()
            chunk += 1
        meta = observation.metadata
        summary.update(
            status="completed" if observation.done else "partial",
            success=meta["success"],
            terminated=meta["terminated"],
            truncated=meta["truncated"],
            steps=meta["step"],
            chunks=chunk,
        )
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        try:
            if observation is not None:
                environment.close(observation.environment_id)
        finally:
            if request_dir != directory:
                shutil.rmtree(request_dir, ignore_errors=True)
            summary.update(
                elapsed_seconds=time.monotonic() - started,
                model_seconds=model_seconds,
                simulation_seconds=simulation_seconds,
            )
            if chunk_metrics is not None:
                metrics_path = directory / "chunk-metrics.json"
                metrics_path.write_text(json.dumps(chunk_metrics, indent=2, allow_nan=False) + "\n")
                summary["chunk_metrics"] = str(metrics_path.relative_to(summary_path.parent))
            record = directory / "summary.json"
            record.write_text(json.dumps(summary, indent=2) + "\n")
            record.replace(summary_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True, help="Frozen target50 case and detailed command manifest")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path reported by the WAM server")
    parser.add_argument("--env-url", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--sdk-zip", type=Path, required=True)
    parser.add_argument("--model-url", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", choices=("mixed-shift", "uniform-shift5"), default="mixed-shift")
    parser.add_argument("--sampling-mode", choices=SAMPLING_MODES, default=RELEASE_SAMPLING)
    parser.add_argument("--record-latency", action="store_true", help="Record per-chunk model and round-trip wall time")
    parser.add_argument("--case", action="append", help="Run a selected case. Repeat to select several.")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--max-control-steps", type=int, default=0, help="Optional short-run limit, zero uses the full horizon"
    )
    parser.add_argument("--keep-steps", action="store_true")
    args = parser.parse_args()
    if args.max_control_steps < 0 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Invalid control step limit or shard")
    cases = load_cases(args.cases)
    if args.case and (args.num_shards != 1 or not set(args.case) <= cases.keys()):
        parser.error("--case requires existing case IDs and a single shard")
    selected = [key for key in sorted(cases) if not args.case or key in args.case]
    args.model_url = args.model_url.rstrip("/")
    args.checkpoint = str(Path(args.checkpoint).expanduser().resolve())
    output = args.output_dir.resolve()
    sys.path.insert(0, str(args.sdk_zip.resolve(strict=True)))

    import fcntl

    import requests
    import torch
    from robocasa_env_client.client import Client

    torch.set_num_threads(1)
    environment = Client(args.env_url, token_file=args.token_file, timeout=600)
    environment.health()
    with requests.Session() as http:
        http.trust_env = False
        identity = http.get(f"{args.model_url}/info", timeout=30)
        identity.raise_for_status()
        info = identity.json()
        if (info["checkpoint_path"], info["weight_variant"], info["sft_profile"]) != (
            args.checkpoint,
            "ema",
            "robocasa",
        ):
            raise ValueError("Model server does not match the selected RoboCasa checkpoint")
        if info.get("sampling_mode", RELEASE_SAMPLING) != args.sampling_mode:
            raise ValueError(f"Model server does not offer sampling mode {args.sampling_mode}")
        checkpoint_sha256 = info.get("checkpoint_sha256")
        if args.sampling_mode in DMD2_STEP_COUNTS and not checkpoint_sha256:
            raise ValueError("DMD2 model server must expose its checkpoint fingerprint")
        args.model_info = info
        for name in selected[args.shard_index :: args.num_shards]:
            directory = output / name
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / ".rollout.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                run_episode(cases[name], directory, environment, http, args, checkpoint_sha256=checkpoint_sha256)


if __name__ == "__main__":
    main()
