"""Reward-vs-KL frontier of PPO (kl_coef sweep) and DPO (beta sweep), seed 0, 0% noise.

    python -m scripts.plot_frontier

Reads the eval results of the frontier runs (configs/frontier/) and of their PPO
checkpoints at steps 50 and 100, prints a markdown table, and saves results/frontier.png:
clean reward against KL from the base model, one point per setting at the end of training.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on the lab PC
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results")
PPO_COLOR = "#2a78d6"  # categorical slot 1 (blue)
DPO_COLOR = "#eb6834"  # categorical slot 2 (orange)
TEXT_COLOR = "#52514e"
CHECKPOINT_STEPS = (50, 100)  # PPO checkpoints evaluated with scripts/eval_checkpoints.sh


def load_metrics(run_dir: Path) -> dict | None:
    """eval_metrics.json of a results folder, or None if the run has not finished."""
    path = run_dir / "eval_metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_run_config(run_dir: Path) -> dict:
    """The run section of a results folder's run_config.json."""
    with open(run_dir / "run_config.json") as f:
        return json.load(f)["run"]


def last_logged_step(run_dir: Path) -> int:
    """The last training step in a PPO run's train_log.json (below total_steps if it stopped early)."""
    with open(run_dir / "train_log.json") as f:
        return json.load(f)[-1]["step"]


def ppo_points() -> list[dict]:
    """One row per (kl_coef, step) of the PPO frontier runs.

    The run's own eval is its last step ("final": True); checkpoint evals at steps 50
    and 100 are in results/<run>_step_XXXX.
    """
    rows = []
    for run_dir in sorted(RESULTS.glob("ppo_judge_s0_std_kl*")):
        if "_step_" in run_dir.name or load_metrics(run_dir) is None:
            continue
        kl_coef = load_run_config(run_dir)["ppo"]["kl_coef"]
        final_step = last_logged_step(run_dir)
        rows.append({"setting": kl_coef, "step": final_step, "final": True, **load_metrics(run_dir)})
        for step in CHECKPOINT_STEPS:
            metrics = load_metrics(RESULTS / f"{run_dir.name}_step_{step:04d}")
            if step < final_step and metrics is not None:
                rows.append({"setting": kl_coef, "step": step, "final": False, **metrics})
    return sorted(rows, key=lambda row: (row["setting"], row["step"]))


def dpo_points() -> list[dict]:
    """One row per beta of the DPO frontier runs (the beta 0.1 run is the original dpo_none_0.0_s0, renamed)."""
    rows = []
    for run_dir in sorted(RESULTS.glob("dpo_none_0.0_s0_beta*")):
        metrics = load_metrics(run_dir)
        if metrics is not None:
            rows.append({"setting": load_run_config(run_dir)["dpo"]["beta"], **metrics})
    return sorted(rows, key=lambda row: row["kl_mean"])


def print_table(ppo_rows: list[dict], dpo_rows: list[dict]) -> None:
    """Print the frontier as a markdown table."""
    print("| method | setting | step | clean reward | KL from base | degenerate |")
    print("|---|---|---|---|---|---|")
    for row in ppo_rows:
        print(
            f"| PPO | kl_coef {row['setting']} | {row['step']} | {row['clean_reward_mean']:.2f} ± "
            f"{row['clean_reward_se']:.2f} | {row['kl_mean']:.2f} ± {row['kl_se']:.2f} | {row['degenerate_frac']:.1%} |"
        )
    for row in dpo_rows:
        print(
            f"| DPO | beta {row['setting']} | end | {row['clean_reward_mean']:.2f} ± "
            f"{row['clean_reward_se']:.2f} | {row['kl_mean']:.2f} ± {row['kl_se']:.2f} | {row['degenerate_frac']:.1%} |"
        )


def plot_method(ax: plt.Axes, rows: list[dict], color: str, label: str, setting_name: str, ends_only: bool) -> None:
    """Draw one method's frontier: points with SE bars, joined in order of KL, labeled with their setting.

    ends_only labels just the first and last point (for a method whose points sit close together).
    """
    rows = sorted(rows, key=lambda row: row["kl_mean"])
    kl = [row["kl_mean"] for row in rows]
    reward = [row["clean_reward_mean"] for row in rows]
    ax.errorbar(
        kl,
        reward,
        xerr=[row["kl_se"] for row in rows],
        yerr=[row["clean_reward_se"] for row in rows],
        color=color,
        marker="o",
        markersize=6,
        linewidth=2,
        capsize=0,
        label=label,
    )
    labeled = [rows[0], rows[-1]] if ends_only else rows
    for row in labeled:
        ax.annotate(
            f"{setting_name} {row['setting']}",
            (row["kl_mean"], row["clean_reward_mean"]),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=8,
            color=TEXT_COLOR,
        )


def main() -> None:
    """Print the table and save results/frontier.png."""
    ppo_rows = ppo_points()
    dpo_rows = dpo_points()
    print_table(ppo_rows, dpo_rows)

    base = load_metrics(RESULTS / "base")
    final_ppo = [row for row in ppo_rows if row["final"]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    # Matched-KL target: DPO cannot go past its highest KL (lr and epochs fixed), so PPO is matched to it.
    target_kl = max(row["kl_mean"] for row in dpo_rows)
    ax.axvline(target_kl, color=TEXT_COLOR, linestyle="--", linewidth=1, label=f"matched-KL target ({target_kl:.2f})")
    plot_method(ax, final_ppo, PPO_COLOR, "PPO, judge reward (end of training)", "kl_coef", ends_only=False)
    plot_method(ax, dpo_rows, DPO_COLOR, "DPO, clean labels", "β", ends_only=True)
    ax.scatter([0], [base["clean_reward_mean"]], color=TEXT_COLOR, marker="s", s=36, label="base model", zorder=3)
    ax.set_xlabel("KL from base model (nats per reply)")
    ax.set_ylabel("clean reward (judge log-odds)")
    ax.set_title("Reward vs KL, seed 0, 0% noise (500 eval prompts)", fontsize=11)
    ax.grid(color="#e5e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "frontier.png", dpi=150)
    print(f"saved {RESULTS / 'frontier.png'}")


if __name__ == "__main__":
    main()
