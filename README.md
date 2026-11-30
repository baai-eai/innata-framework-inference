<!-- Copyright (c) 2026, BAAI. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Innata Framework Inference

**RoboCasa365 v1.0.1: 63.04% overall (1,576/2,500 episodes).** In our closed-loop evaluation,
Innata-0-WAM-RoboCasa365-OriginalCmd achieved 90.0% on Atomic-Seen, 64.125% on Composite-Seen,
and 31.625% on Composite-Unseen. The policy used the original task instruction without a planner.
[Evaluation tutorial](#robocasa365-closed-loop-evaluation)

An inference runtime for **world action models (WAM)**. Given a visual
observation and a task instruction, WAM predicts an action chunk while jointly
modeling the future visual state. This repository provides the offline
inference path without a training loop.

Innata Framework builds on [NVIDIA Cosmos Framework](https://github.com/NVIDIA/cosmos-framework) and extends it for Innata-0 world action models.

[Project page](https://baai-eai.github.io/innata-0/) · Technical report ([arXiv](https://arxiv.org/abs/2611.30254) · [Hugging Face](https://huggingface.co/papers/2611.30254))

<img src="assets/innata-wam-film.jpg" alt="Innata-0 World Action Model with understanding, world modelling, and action towers" width="736">

[Quick start](#quick-start) · [Release checkpoints](#release-checkpoint-inference) · [WAM inputs](#wam-inputs) ·
[Action output](#action-output) · [Checkpoint compatibility](#checkpoint-compatibility) ·
[Project layout](#project-layout) · [License](#license) ·
[Contributors](CONTRIBUTORS.md)

> [!IMPORTANT]
> **Release candidate.** Model weights and robot data are distributed separately.
> See [Release checkpoint inference](#release-checkpoint-inference) for the
> tested checkpoint-specific requests.

## WAM at a glance

| | RoboCasa365 OriginalCmd |
| --- | --- |
| Input | Original task command, three current camera views and State16. |
| Output | 16 native Control12 actions at 20 Hz. |
| Example | [Run one closed-loop episode](#robocasa365-closed-loop-evaluation). |

For training, checkpoint conversion and export, see
[Innata Framework](https://github.com/baai-eai/innata-framework). Both
distributions use the `cosmos_framework` Python namespace and should be
installed in **separate environments**.

## Quick start

Install the inference environment from the repository root.

```bash
uv sync --no-dev --group cu130
```

Activate the installed environment in both terminals (`source .venv/bin/activate`).

### RoboCasa365 closed-loop evaluation

Use the [OriginalCmd weights](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365-OriginalCmd)
and follow the [setup instructions](examples/robocasa33k/README.md) for the checkpoint,
VAE and simulator connection. Start the policy server in one terminal:

```bash
bash examples/robocasa33k/run.sh serve
```

In a second terminal with the same configuration, run one fixed case, then the full evaluation:

```bash
bash examples/robocasa33k/run.sh eval --case target50-001-00
bash examples/robocasa33k/run.sh eval
bash examples/robocasa33k/run.sh score
```

This recipe uses the 33k EMA checkpoint, CFG 2 and shift 5 for every task.

## Release checkpoint inference

[**BAAI/Innata-0-WAM-RoboCasa365-OriginalCmd**](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365-OriginalCmd) is the checkpoint evaluated on this branch. RoboCasa fine-tuning used Human300 demonstrations with their original commands. We report the EMA weights at iteration 33,000 (fixed EMA decay 0.995). Use the [download and evaluation instructions](examples/robocasa33k/README.md) to select the matching snapshot.

## WAM inputs

The **only task instruction** is the original RoboCasa dataset command, unchanged throughout the episode. For example, the language field for `target50-001-00` in the [case manifest](examples/robocasa33k/cases.json) is:

```json
{"command": "Close the lid blender by securely placing the lid on top."}
```

This excerpt shows the instruction, not the entire HTTP request. Unlike the detailed-command example on the main branch, this recipe does not rewrite the command or send `task_plan`, `plan`, `current_task` or `history_task` (not even as empty fields).

At each decision, the [request builder](cosmos_framework/scripts/eval_robocasa.py) serializes the command together with camera layout, embodiment and timing metadata into `prompt`. It also supplies the latest left external, wrist and right external images (JPEG95 per view, tiled into one image) and the current 16-dimensional robot state. Only the command stays fixed; the observations update after each action chunk.

## Action output

The policy server returns a `16 × 12` action array in `outputs[0].content.action`. Each row is one native RoboCasa control step. The client executes up to 16 steps at 20 Hz, then queries the policy again unless the episode has ended. It does not request predicted video.

## Checkpoint compatibility

Set `WAM_HF` to the **downloaded OriginalCmd snapshot directory**, not an individual shard or a training checkpoint. Keep the seven safetensors shards, `model.safetensors.index.json`, `config.json` and bundled tokenizer files together. The export contains EMA weights only; no online/EMA switch or training YAML is needed. Supply a compatible Wan2.2 VAE separately via `WAN_VAE`.

Use the [RoboCasa release server](cosmos_framework/scripts/serve_release_wam.py) with the native State16 / Control12 contract. To match the reported score, use CFG 2, shift 5 on **all** tasks, 30 denoising steps and seed `42 + chunk_index` (starting at zero).

## Project layout

```text
cosmos_framework/
  inference/      WAM request handling, model setup and sampling
  model/          model, action and tokenizer implementations
  scripts/        offline inference entry point
examples/         WAM request template
```

## License

BAAI-original code and other BAAI material marked Apache-2.0 are released
under the [Apache License 2.0](LICENSE). File headers identify the applicable
terms and provenance. NVIDIA Cosmos material retained in this repository,
including adapted upstream files, remains subject to its
[OpenMDW-1.1 license](LICENSES/OpenMDW-1.1.txt). See [NOTICE](NOTICE),
[ASSET_PROVENANCE.md](ASSET_PROVENANCE.md), [ATTRIBUTIONS.md](ATTRIBUTIONS.md), and
[LICENSES/](LICENSES/) for source and third-party terms. Model weights and
datasets have separate terms.
