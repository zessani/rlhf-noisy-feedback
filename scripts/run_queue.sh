#!/usr/bin/env bash
# Lab PC: run jobs one after another (never two GPU jobs at once). After each job that
# succeeds, commit and push whatever it wrote to results/, so finished runs are saved
# even if a later job crashes. Stops at the first job that fails.
#
#   tmux new -s lab
#   bash scripts/run_queue.sh \
#       "python -m src.train --method ppo --config configs/ppo_trials/trial_c.yaml" \
#       "python -m src.train --method dpo --seed 1"
#
# Rerunning the same queue after a crash is safe: src/train.py skips runs that already
# have results and resumes a PPO run from its newest checkpoint.
# Console output of each job: logs/<time>_<job number>.log. One line per job: logs/queue.txt.

set -uo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p logs

if [ "$(git branch --show-current)" != "lab-pc" ]; then
    echo "Switch to the lab-pc branch first: git switch lab-pc" >&2
    exit 1
fi

# Without a W&B login, wandb would wait for input forever; log offline instead (wandb sync later).
if ! python -c "import sys, wandb; sys.exit(0 if wandb.login(prompt=False) else 1)" > /dev/null 2>&1; then
    echo "W&B is not logged in: logging offline (upload later with: wandb sync wandb/offline-run-*)"
    export WANDB_MODE=offline
fi

job_number=0
for cmd in "$@"; do
    job_number=$((job_number + 1))
    log="logs/$(date +%Y%m%d_%H%M%S)_job${job_number}.log"
    start=$(date +%s)
    echo "[$(date +%T)] start: $cmd  (log: $log)" | tee -a logs/queue.txt

    if ! bash -c "$cmd" > "$log" 2>&1; then
        echo "[$(date +%T)] FAILED after $(( $(date +%s) - start ))s: $cmd" | tee -a logs/queue.txt
        exit 1
    fi
    echo "[$(date +%T)] done in $(( $(date +%s) - start ))s: $cmd" | tee -a logs/queue.txt

    git add results/
    if ! git diff --cached --quiet -- results/; then
        git commit -q -m "Results: $cmd" -- results/
        # A failed push (no network, no credentials) must not stop or hang the queue:
        # never prompt, give up after 2 minutes, and let the next job's push retry it.
        if ! GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="ssh -o BatchMode=yes" timeout 120 git push -q origin lab-pc; then
            echo "[$(date +%T)] push failed, will retry after the next job" | tee -a logs/queue.txt
        fi
    fi
done
