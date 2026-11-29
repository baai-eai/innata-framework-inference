# RoboCasa365: 33k EMA, original commands

This recipe runs the standalone policy. All 2,500 fixed cases use the original simulator instruction, CFG 2 and shift 5. Each decision uses the current three camera views (per-camera JPEG95) and State16, with 30 denoising steps and 16 predicted and executed actions. Neither the history-task nor the current-task key is included. No planner or recovery agent is used.

Install the [release evaluation dependencies](../../docs/release-evaluation.md), download the 33k EMA snapshot, and set the following variables in both terminals. The simulator and policy server must have access to the frozen case assets and shared request paths as described in the release guide.

    export WAM_HF=/absolute/path/to/33k-ema
    export WAN_VAE=/absolute/path/to/wan-vae
    export RUN=/absolute/path/to/new-run
    export CASA_ENV_URL=... CASA_ENV_TOKEN_FILE=... CASA_ENV_SDK=...

Start the policy server in one terminal, then run the evaluator in another:

    bash examples/robocasa33k/run.sh serve
    bash examples/robocasa33k/run.sh eval --case target50-001-00
    bash examples/robocasa33k/run.sh eval
    bash examples/robocasa33k/run.sh score

The reference evaluation achieved 810/900 Atomic-Seen, 513/800 Composite-Seen and 253/800 Composite-Unseen (1,576/2,500 overall). These are the original evaluation results, not a rerun of this release.
