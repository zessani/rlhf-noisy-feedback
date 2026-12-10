#!/usr/bin/env bash
# Evaluate checkpoints for reward-vs-KL curves; results go to results/<run>_<step dir>/. Skips done ones.
# Does not commit; run it through scripts/run_queue.sh to push results.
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
