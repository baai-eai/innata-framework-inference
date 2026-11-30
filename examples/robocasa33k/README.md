# RoboCasa365: 33k EMA, original commands

This recipe runs the standalone policy. All 2,500 fixed cases use the original simulator instruction, CFG 2 and shift 5. Each decision uses the current three camera views (per-camera JPEG95) and State16, with 30 denoising steps and 16 predicted and executed actions. Neither the history-task nor the current-task key is included. No planner or recovery agent is used.

## Checkpoint

Use [BAAI/Innata-0-WAM-RoboCasa365-OriginalCmd](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365-OriginalCmd), not the similarly named checkpoint without the OriginalCmd suffix. RoboCasa fine-tuning used Human300 demonstrations with original commands only, without recaptioning or plan supervision. The evaluated weights are the EMA at training iteration 33,000 (fixed decay 0.995); the export contains no online weights.

Once the weights are published, download the snapshot from the repository root. For reproducible runs, set `HF_REVISION` to the full commit SHA from the model repository, not a GitHub source commit.

```bash
export WAM_HF="$PWD/checkpoints/Innata-0-WAM-RoboCasa365-OriginalCmd"
hf download BAAI/Innata-0-WAM-RoboCasa365-OriginalCmd \
    --revision "${HF_REVISION:?Set the Hugging Face model commit SHA}" --local-dir "$WAM_HF"
```

## Run a closed-loop evaluation

Install the [release evaluation dependencies](../../docs/release-evaluation.md). Set `WAM_HF` and the variables below in both terminals. The case manifest provides original commands and initial-state hashes, not simulator assets. Supply an independently deployed compatible RoboCasa365 v1.0.1 environment service, its SDK and access token, and the matching frozen cases. The `serve` command below starts the policy server, not the simulator.

    export WAN_VAE=/absolute/path/to/wan-vae
    export RUN=/absolute/path/to/new-run
    export CASA_ENV_URL=... CASA_ENV_TOKEN_FILE=... CASA_ENV_SDK=...

Start the policy server in one terminal, then run the evaluator in another:

    bash examples/robocasa33k/run.sh serve
    bash examples/robocasa33k/run.sh eval --case target50-001-00
    bash examples/robocasa33k/run.sh eval
    bash examples/robocasa33k/run.sh score

The reference evaluation achieved 810/900 Atomic-Seen, 513/800 Composite-Seen and 253/800 Composite-Unseen (1,576/2,500 overall). These are the original evaluation results, not a rerun of this release.
