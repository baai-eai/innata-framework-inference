#!/usr/bin/env bash
# Run from any directory in a configured Innata inference environment.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
: "${WAM_HF:?Set WAM_HF to the downloaded 33k EMA directory}"
: "${RUN:?Set RUN to a dedicated output directory}"
WAM_HF=$(realpath -e "$WAM_HF")
mode=${1:-help}
shift || true
case "$mode" in
  serve)
    exec python -m cosmos_framework.scripts.serve_release_wam \
      --checkpoint-path "$WAM_HF" --vae-path "${WAN_VAE:?}" --host "${HOST:-127.0.0.1}" \
      --port "${PORT:-8040}" --output-dir "$RUN/server" ;;
  eval)
    exec python -m cosmos_framework.scripts.eval_robocasa "$@" \
      --cases examples/robocasa33k/cases.json --protocol uniform-shift5 --checkpoint "$WAM_HF" \
      --env-url "${CASA_ENV_URL:?}" --token-file "${CASA_ENV_TOKEN_FILE:?}" --sdk-zip "${CASA_ENV_SDK:?}" \
      --model-url "${WAM_URL:-http://127.0.0.1:8040}" --output-dir "$RUN/episodes" ;;
  score)
    exec python -m cosmos_framework.scripts.score_robocasa \
      --cases examples/robocasa33k/cases.json --protocol uniform-shift5 --checkpoint "$WAM_HF" \
      --results "$RUN/episodes" --output "$RUN/scores.json" ;;
  *) echo "Usage: bash examples/robocasa33k/run.sh {serve|eval [--case ID]|score}" >&2; exit 2 ;;
esac
