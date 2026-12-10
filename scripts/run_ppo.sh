#!/usr/bin/env bash
# Lab PC: PPO with the judge as reward (the upper-bound run), then eval, summary, commit, push.
#
#   tmux new -s ppo
#   bash scripts/run_ppo.sh        # seed 0
#   bash scripts/run_ppo.sh 1      # another seed
#
# Run it from a clean `lab-pc` branch, with no other GPU job running and `wandb login` done.

set -euo pipefail

SEED="${1:-0}"
RUN_NAME="ppo_judge_s${SEED}"  # must match make_run_name in src/train.py; used in the commit message only

cd "$(dirname "$0")/.."
source .venv/bin/activate

if [ "$(git branch --show-current)" != "lab-pc" ]; then
    echo "Switch to the lab-pc branch first: git switch lab-pc" >&2
    exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
    echo "Uncommitted changes found. Commit or stash them first." >&2
    exit 1
fi
git fetch origin
git rebase origin/main

python -m pytest -q
python -m scripts.check_generation  # exits non-zero on FAIL, which stops this script

if [ ! -f results/base/eval_metrics.json ]; then
    python -m src.evaluate --policy lvwerra/gpt2-imdb --run_name base
fi

python -m src.train --method ppo --seed "$SEED"

python -m scripts.summarize_results

git add results/
git commit -m "Results: ${RUN_NAME} (PPO with judge reward) on the lab PC"
git push origin lab-pc
