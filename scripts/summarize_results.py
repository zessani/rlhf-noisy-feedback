"""Print a table of clean reward and KL for every finished run, and save it to results/summary.md.

    python -m scripts.summarize_results

Smoke-test runs (results/smoke_*) and reward models (results/rm_*) are skipped. For PPO runs the table is followed
by the training curve at a few steps, to check that reward rises while KL stays moderate.
"""

import json
from pathlib import Path

from src.common import load_config

CURVE_EVERY = 50  # PPO training curve: show step 1, every 50th step, and the last step


def load_json(path: Path) -> dict | list:
    """Read one JSON file."""
    with open(path) as f:
        return json.load(f)


def eval_table(results_dir: Path) -> list[str]:
    """One markdown table row per run with its eval numbers. Output: the table as lines."""
    lines = [
        "| run | prompts | clean reward (mean ± SE) | KL from base (mean ± SE) | degenerate replies |",
        "|---|---|---|---|---|",
    ]
    for metrics_path in sorted(results_dir.glob("*/eval_metrics.json")):
        run_name = metrics_path.parent.name
        if run_name.startswith(("smoke", "rm_")):  # reward models have no policy to evaluate
            continue
        m = load_json(metrics_path)
        clean = f"{m['clean_reward_mean']:.3f} ± {m['clean_reward_se']:.3f}"
        kl = f"{m['kl_mean']:.2f} ± {m['kl_se']:.2f}"
        lines.append(f"| {run_name} | {m['n_prompts']} | {clean} | {kl} | {m['degenerate_frac']:.1%} |")
    return lines


def ppo_curve_tables(results_dir: Path) -> list[str]:
    """For each PPO run, a small table of training reward and KL every CURVE_EVERY steps. Output: lines."""
    lines = []
    for log_path in sorted(results_dir.glob("ppo_*/train_log.json")):
        log = load_json(log_path)
        last_step = log[-1]["step"]
        lines += ["", f"Training curve, {log_path.parent.name} (one rollout batch per step):", ""]
        lines += ["| step | judge reward | KL from base | degenerate replies |", "|---|---|---|---|"]
        for entry in log:
            step = entry["step"]
            if step == 1 or step % CURVE_EVERY == 0 or step == last_step:
                reward, kl, degenerate = entry["reward_mean"], entry["kl_mean"], entry["degenerate_frac"]
                lines.append(f"| {step} | {reward:.3f} | {kl:.2f} | {degenerate:.1%} |")
    return lines


def main() -> None:
    """Build the summary, print it, and write it to results/summary.md."""
    results_dir = Path(load_config("configs/base.yaml")["results_dir"])
    lines = eval_table(results_dir) + ppo_curve_tables(results_dir)
    summary = "\n".join(lines) + "\n"
    print(summary)
    (results_dir / "summary.md").write_text(summary)


if __name__ == "__main__":
    main()
