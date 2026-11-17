#!/usr/bin/env bash
# Evaluate saved training checkpoints on the 500 fixed eval prompts, one at a time, for
# reward-vs-KL curves. Each checkpoint gets results/<run>_<step dir>/ (e.g. results/ppo_judge_s0_step_0050/).
# Checkpoints that already have results are skipped. Paths are relative to the repo root.
# This script does not commit; run it through scripts/run_queue.sh to commit + push the results.
#
#   bash scripts/eval_checkpoints.sh checkpoints/ppo_judge_s0/step_0050 checkpoints/ppo_judge_s0/step_0100

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "Usage: bash scripts/eval_checkpoints.sh <checkpoint dir> [<checkpoint dir> ...]" >&2
    exit 1
fi

cd "$(dirname "$0")/.."
source .venv/bin/activate

for checkpoint in "$@"; do
    if [ ! -d "$checkpoint" ]; then
        echo "Not a checkpoint folder: $checkpoint" >&2
        exit 1
    fi
    run_dir="$(basename "$(dirname "$checkpoint")")"
    name="${run_dir}_$(basename "$checkpoint")"
    if [ -f "results/$name/eval_metrics.json" ]; then  # results/ = results_dir in configs/base.yaml
        echo "skip $name (already evaluated)"
        continue
    fi
    echo "evaluating $checkpoint -> results/$name"
    python -m src.evaluate --policy "$checkpoint" --run_name "$name"
done
