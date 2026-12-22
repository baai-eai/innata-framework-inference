<!-- SPDX-FileCopyrightText: Copyright (c) 2026, BAAI -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Quantized Innata-0-WAM-RoboCasa365

Both checkpoints derive from the **step 29,000 EMA** command-only RoboCasa365
policy. They take a three-camera observation, State16 and a task instruction,
and predict 16 native Control12 actions at 20 Hz. [Base checkpoint](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365)

| Checkpoint | Feed-forward linear quantization | Packed tensor payload |
| --- | --- | ---: |
| [FP8 SmoothQuant](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant) | E4M3 weights and activations, per-row scales, dynamic activation quantization and fast accumulation | 19.54 GiB |
| [W4A8 SmoothQuant + AWQ](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365-W4A8-SmoothQuant-AWQ) | Packed INT4 weights in groups of 128 along the input dimension, dynamic per-token INT8 activations, INT32 accumulation within each group | 14.55 GiB |

The recipes cover 324 feed-forward linear layers across the Understanding,
Video and Action towers. Other layers retain their source precision.
Both use SmoothQuant with `alpha = 0.75` and statistics from 96 Human300
inputs. The W4A8 recipe applies AWQ input-channel scaling after SmoothQuant,
then uses a Triton kernel that unpacks the weights for integer dot products
and applies FP32 per-group scales. The FP8 recipe uses TorchAO.

## Set up the runtime

The measurements below used NVIDIA H100 80 GB GPUs, PyTorch 2.10.0 with
CUDA 13 and TorchAO 0.16.0 for FP8. From the inference repository root,
install the CUDA and HTTP serving dependencies. Install TorchAO for FP8.

```bash
uv sync --no-dev --group cu130 --group serving

# FP8 only
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cu130 'torchao==0.16.0+cu130'
```

Download the Wan2.2 VAE separately. The download examples use the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

```bash
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir checkpoints/wan22
export WAN_VAE="$PWD/checkpoints/wan22/Wan2.2_VAE.pth"
```

## Load a packed checkpoint

Choose one checkpoint to download and serve.

```bash
# FP8 SmoothQuant
MODEL=BAAI/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant
# Or W4A8 SmoothQuant + AWQ
# MODEL=BAAI/Innata-0-WAM-RoboCasa365-W4A8-SmoothQuant-AWQ
PACKED_CHECKPOINT="checkpoints/${MODEL##*/}"
hf download "$MODEL" --local-dir "$PACKED_CHECKPOINT"

CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cosmos_framework.scripts.serve_release_wam \
  --checkpoint-path "$PACKED_CHECKPOINT" --vae-path "$WAN_VAE" \
  --output-dir outputs/robocasa-packed --port 8000 \
  --sampling-mode dmd2-euler-1v1a --cuda-graphs
```

The runtime reads `innata_quantization.json` from the packed checkpoint and
loads the stored weights and scales. Activations are quantized dynamically
during inference. The command needs only local checkpoint and VAE files
after download.

Each package includes `SHA256SUMS` and an aggregate evaluation receipt at
`evaluation/robocasa-target50.json`. Run `sha256sum -c SHA256SUMS` from the
checkpoint directory to verify the downloaded files.

## Quantize the BF16 checkpoint at service startup

To reproduce the evaluated runtime recipes, download the BF16 base checkpoint
and use the calibration files bundled with the corresponding packed release.
The two commands are alternatives. Run one service at a time on the chosen
GPU.

```bash
BASE_CHECKPOINT=checkpoints/Innata-0-WAM-RoboCasa365
hf download BAAI/Innata-0-WAM-RoboCasa365 \
  --revision b5fbe70a7647cdcee071cc9ee545232ec9b92879 --local-dir "$BASE_CHECKPOINT"
```

### FP8 SmoothQuant

```bash
FP8_CAL=checkpoints/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant/calibration
hf download BAAI/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant \
  calibration/mixed96-1v1a.stats.json --local-dir "${FP8_CAL%/calibration}"

CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cosmos_framework.scripts.serve_release_wam \
  --checkpoint-path "$BASE_CHECKPOINT" --vae-path "$WAN_VAE" \
  --output-dir outputs/robocasa-fp8-sq --port 8000 \
  --sampling-mode dmd2-euler-1v1a --cuda-graphs \
  --quantization-method fp8 --fp8-granularity per_row \
  --fp8-weight-dtype e4m3 --fp8-activation-dtype e4m3 --fp8-fast-accum \
  --smoothquant-statistics "$FP8_CAL/mixed96-1v1a.stats.json" --smoothquant-alpha 0.75
```

### W4A8 SmoothQuant + AWQ

```bash
W4A8_CAL=checkpoints/Innata-0-WAM-RoboCasa365-W4A8-SmoothQuant-AWQ/calibration
hf download BAAI/Innata-0-WAM-RoboCasa365-W4A8-SmoothQuant-AWQ \
  calibration/mixed96-1v1a.stats.json calibration/smoothquant-awq-w4a8.json \
  --local-dir "${W4A8_CAL%/calibration}"

CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cosmos_framework.scripts.serve_release_wam \
  --checkpoint-path "$BASE_CHECKPOINT" --vae-path "$WAN_VAE" \
  --output-dir outputs/robocasa-w4a8-sq-awq --port 8000 \
  --sampling-mode dmd2-euler-1v1a --cuda-graphs \
  --quantization-method w4a8 \
  --smoothquant-statistics "$W4A8_CAL/mixed96-1v1a.stats.json" --smoothquant-alpha 0.75 \
  --awq-scales "$W4A8_CAL/smoothquant-awq-w4a8.json"
```

## Send an action request

The `dmd2-euler-1v1a` service requires `num_steps: 1` and `guidance: 1.0`.
The example below adapts the bundled RoboCasa request to these settings.
Run it from the repository root in a second terminal on the serving host.

```bash
uv run --no-sync python - <<'PY' |
import json
from pathlib import Path

fixture = Path("examples/release-smoke/robocasa.json").resolve()
request = json.loads(fixture.read_text())
request["vision_path"] = str(fixture.parent / request["vision_path"])
request.update(num_steps=1, guidance=1.0)
request["extra"]["action128"]["return_video"] = False
print(json.dumps(request))
PY
  curl --fail-with-body -sS http://127.0.0.1:8000/generate \
    -H 'Content-Type: application/json' --data-binary @-
```

The response contains the native action chunk at `outputs[0].content.action`.

## Run the Target50 closed-loop evaluation

Use the frozen Target50 cases and the matching simulator environment SDK.
Set `CASA_CASES` to the case manifest, `CASA_ENV_URL` to the environment
service URL, `CASA_ENV_TOKEN_FILE` to its token file and `CASA_ENV_SDK` to
the SDK ZIP. See the [RoboCasa365 evaluation guide](release-evaluation.md#robocasa365).

The example targets the packed FP8 service on port 8000. Set `WAM_HF` to
the absolute `checkpoint_path` reported by the service's `/info` endpoint.
For startup conversion, this is the BF16 directory. Use a separate `RUN`
directory for each checkpoint and runtime configuration.

```bash
WAM_URL=http://127.0.0.1:8000
WAM_HF="$(realpath checkpoints/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant)"
RUN=outputs/robocasa-target50-fp8-packed

uv run --no-sync python -m cosmos_framework.scripts.eval_robocasa \
  --cases "$CASA_CASES" --checkpoint "$WAM_HF" \
  --env-url "$CASA_ENV_URL" --token-file "$CASA_ENV_TOKEN_FILE" \
  --sdk-zip "$CASA_ENV_SDK" --model-url "$WAM_URL" \
  --protocol mixed-shift --sampling-mode dmd2-euler-1v1a --output-dir "$RUN/episodes"

uv run --no-sync python -m cosmos_framework.scripts.score_robocasa \
  --cases "$CASA_CASES" --results "$RUN/episodes" \
  --checkpoint "$WAM_HF" --protocol mixed-shift --sampling-mode dmd2-euler-1v1a \
  --output "$RUN/robocasa-scores.json"
```

## Target50 closed-loop results

The runtime recipes ran all 2,500 frozen cases with one joint Euler forward
per action chunk, CFG 1, video shift 5 for Atomic-Seen and 8 for both
Composite groups, and action shift 3. The BF16 comparison is a 29k EMA
archive under the same `1v1a` protocol. Each result uses that group's
original horizon and the simulator's native success condition.

| Recipe | Atomic-Seen /900 | Composite-Seen /800 | Composite-Unseen /800 | Overall /2,500 |
| --- | ---: | ---: | ---: | ---: |
| BF16 archive | 773 | 410 | 250 | 1,433 (57.32%) |
| FP8 SmoothQuant | 773 | 399 | 253 | 1,425 (57.00%) |
| W4A8 SmoothQuant + AWQ | 756 | 376 | 252 | 1,384 (55.36%) |

## H100 replay measurements

Each service ran the same 12 held-out input requests once for warmup and
twice for measurement, with one request in flight and CUDA Graphs enabled.
The benchmark used separate H100 80 GB GPUs without other compute
processes and omitted the simulator. Device memory was sampled every 100 ms.
Startup, warmup and steady state are separate phases.

| Runtime recipe | Startup peak (MiB) | Warmup peak (MiB) | Steady peak (MiB) | Warm model P50 (ms) | Warm HTTP P50 / P95 (ms) | Action chunks/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 33,717 | 34,841 | 34,923 | 110.8 | 185.9 / 658.2 | 3.09 |
| FP8 SmoothQuant | 34,405 | 25,417 | 25,501 | 98.6 | 157.8 / 584.4 | 3.38 |
| W4A8 SmoothQuant + AWQ | 34,567 | 21,923 | 22,003 | 518.8 | 587.8 / 997.9 | 1.39 |

Both quantized recipes above loaded BF16 weights and converted them at
service startup. The packed checkpoints use a different loading path, so
these startup measurements apply to the BF16-to-quantized conversion path.
FP8 delivered the higher warm request throughput. W4A8 used the least
steady-state device memory and ran more slowly.

### Packed checkpoint replay

For each released checkpoint, the H100 replay matched the corresponding
startup-conversion recipe on all 6,912 action values from 36 request pairs.
The pairs cover 12 inputs over one warmup pass and two measured passes, with
CUDA Graphs enabled. The 2,500-episode results above come from startup
conversion. This replay tests the equivalence of the two loading paths.

| Recipe | Startup peak, conversion → packed (MiB) | Steady peak, conversion → packed (MiB) | Packed warm action chunks/s |
| --- | ---: | ---: | ---: |
| FP8 SmoothQuant | 34,405 → 22,775 | 25,501 → 23,997 | 3.49 |
| W4A8 SmoothQuant + AWQ | 34,567 → 17,535 | 22,003 → 18,773 | 1.45 |

## Rebuild a packed checkpoint

The exporter checks the 29k EMA fingerprint and writes a safetensors directory
with the model configuration, tokenizer, packed weights, scales and calibration
files. Use `--device cuda` to reproduce the H100 packing path used for the
release. The exporter also supports CPU packing for local experiments.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 uv run --no-sync python -m cosmos_framework.scripts.export_quantized_wam \
  --checkpoint-path "$BASE_CHECKPOINT" --output-dir checkpoints/robocasa-fp8-export \
  --recipe fp8-sq --device cuda --smoothquant-statistics "$FP8_CAL/mixed96-1v1a.stats.json"
```

For W4A8 use `--recipe w4a8-sq-awq`, the SmoothQuant statistics in `$W4A8_CAL`,
and `--awq-scales "$W4A8_CAL/smoothquant-awq-w4a8.json"`.
