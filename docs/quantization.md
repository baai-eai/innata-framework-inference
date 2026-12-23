<!-- SPDX-FileCopyrightText: Copyright (c) 2026, BAAI -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Quantized Innata-0-WAM-RoboCasa365

Both checkpoints derive from the **step 29,000 EMA** command-only RoboCasa365
policy. They take a three-camera observation, State16 and a task instruction,
and predict 16 native Control12 actions at 20 Hz. [Base checkpoint](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365)

| Checkpoint | Feed-forward linear quantization | Packed tensor payload |
| --- | --- | ---: |
| [FP8 RTN](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant/tree/fp8-rtn) | E4M3 weights and activations, per-output-row weight scales, dynamic per-token activation scales and fast accumulation | 19.53 GiB |
| [W4A8 SmoothQuant + AWQ](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365-W4A8-SmoothQuant-AWQ) | Packed INT4 weights in groups of 128 along the input dimension, dynamic per-token INT8 activations, INT32 accumulation within each group | 14.55 GiB |

The recipes cover 324 feed-forward linear layers across the Understanding,
Video and Action towers. Other layers retain their source precision.
FP8 RTN is the default quantized recipe. It uses TorchAO round-to-nearest
conversion and needs no calibration data. W4A8 SmoothQuant + AWQ is the
lower-memory option. It uses SmoothQuant with `alpha = 0.75` and statistics
from 96 Human300 inputs, followed by AWQ input-channel scaling. Its Triton
kernel unpacks the weights for integer dot products and applies FP32 per-group
scales.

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

The FP8 RTN release uses the original FP8 repository ID on the Hub. The
`fp8-rtn` revision identifies the RTN package. The earlier calibrated
package is available under the [fp8-smoothquant revision](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant/tree/fp8-smoothquant).

```bash
# FP8 RTN
MODEL=BAAI/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant
REVISION=fp8-rtn
PACKED_CHECKPOINT=checkpoints/Innata-0-WAM-RoboCasa365-FP8-RTN
# Or W4A8 SmoothQuant + AWQ
# MODEL=BAAI/Innata-0-WAM-RoboCasa365-W4A8-SmoothQuant-AWQ
# REVISION=main
# PACKED_CHECKPOINT=checkpoints/Innata-0-WAM-RoboCasa365-W4A8-SmoothQuant-AWQ
hf download "$MODEL" --revision "$REVISION" --local-dir "$PACKED_CHECKPOINT"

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

Download the BF16 base checkpoint to reproduce the evaluated runtime recipes.
The W4A8 command also uses the calibration files bundled with its release.
Run one service at a time on the chosen GPU.

```bash
BASE_CHECKPOINT=checkpoints/Innata-0-WAM-RoboCasa365
hf download BAAI/Innata-0-WAM-RoboCasa365 \
  --revision b5fbe70a7647cdcee071cc9ee545232ec9b92879 --local-dir "$BASE_CHECKPOINT"
```

### FP8 RTN

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cosmos_framework.scripts.serve_release_wam \
  --checkpoint-path "$BASE_CHECKPOINT" --vae-path "$WAN_VAE" \
  --output-dir outputs/robocasa-fp8-rtn --port 8000 \
  --sampling-mode dmd2-euler-1v1a --cuda-graphs \
  --quantization-method fp8 --fp8-granularity per_row \
  --fp8-weight-dtype e4m3 --fp8-activation-dtype e4m3 --fp8-fast-accum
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
WAM_HF="$(realpath checkpoints/Innata-0-WAM-RoboCasa365-FP8-RTN)"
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
| FP8 RTN | 769 | 418 | 255 | 1,442 (57.68%) |
| W4A8 SmoothQuant + AWQ | 756 | 376 | 252 | 1,384 (55.36%) |
| FP8 SmoothQuant (historical comparison) | 773 | 399 | 253 | 1,425 (57.00%) |
| W4A8 RTN (comparison) | 753 | 303 | 193 | 1,249 (49.96%) |

RTN and SmoothQuant reached similar FP8 success rates with this protocol.
RTN simplifies deployment by dropping the calibration step. For W4A8,
SmoothQuant + AWQ added 135 successes over W4A8 RTN. In the closed-loop
services, checkpoint load allocated 20.86 GiB for FP8 RTN and 15.92 GiB for
W4A8 SmoothQuant + AWQ.

## H100 replay measurements

Each service ran the same 12 held-out input requests once for warmup and
twice for measurement, with one request in flight and CUDA Graphs enabled.
The benchmark used separate H100 80 GB GPUs without other compute
processes and omitted the simulator. Device memory was sampled every 100 ms.
Startup, warmup and steady state are separate phases. The FP8 RTN figures
come from a subsequent replay using the same inputs and settings.

| Runtime recipe | Startup peak (MiB) | Warmup peak (MiB) | Steady peak (MiB) | Warm model P50 (ms) | Warm HTTP P50 / P95 (ms) | Action chunks/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 33,717 | 34,841 | 34,923 | 110.8 | 185.9 / 658.2 | 3.09 |
| FP8 RTN | 34,397 | 25,395 | 25,479 | 97.8 | 142.0 / 662.3 | 3.31 |
| FP8 SmoothQuant | 34,405 | 25,417 | 25,501 | 98.6 | 157.8 / 584.4 | 3.38 |
| W4A8 SmoothQuant + AWQ | 34,567 | 21,923 | 22,003 | 518.8 | 587.8 / 997.9 | 1.39 |

The quantized recipes in this table are the measured startup-conversion
services. W4A8 used the least steady-state device memory and had the lowest
warm request throughput.

### Packed checkpoint replay

For each recipe below, H100 replay matched the corresponding
startup-conversion recipe on all 6,912 action values from 36 request pairs.
The pairs cover 12 inputs over one warmup pass and two measured passes, with
CUDA Graphs enabled. The 2,500-episode results above come from startup
conversion. This replay tests the equivalence of the two loading paths.

| Recipe | Startup peak, conversion → packed (MiB) | Steady peak, conversion → packed (MiB) | Packed warm action chunks/s |
| --- | ---: | ---: | ---: |
| FP8 RTN | 34,397 → 22,769 | 25,479 → 23,973 | 3.12 |
| FP8 SmoothQuant | 34,405 → 22,775 | 25,501 → 23,997 | 3.49 |
| W4A8 SmoothQuant + AWQ | 34,567 → 17,535 | 22,003 → 18,773 | 1.45 |

## Rebuild a packed checkpoint

The exporter checks the 29k EMA fingerprint and writes the configuration,
tokenizer, packed weights and scales. Calibrated recipes also include their
calibration files. Use `--device cuda` to reproduce H100 packing. CPU packing
is also available.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 uv run --no-sync python -m cosmos_framework.scripts.export_quantized_wam \
  --checkpoint-path "$BASE_CHECKPOINT" --output-dir checkpoints/robocasa-fp8-export \
  --recipe fp8-rtn --device cuda
```

For W4A8 use `--recipe w4a8-sq-awq`, the SmoothQuant statistics in `$W4A8_CAL`,
and `--awq-scales "$W4A8_CAL/smoothquant-awq-w4a8.json"`. The historical
FP8 SmoothQuant package can be rebuilt with `--recipe fp8-sq` and its
`--smoothquant-statistics` file.
