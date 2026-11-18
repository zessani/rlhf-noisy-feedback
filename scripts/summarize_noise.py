"""Seed-0 noise results: one table by method and noise setting, and a plot of clean reward vs random noise.

    python -m scripts.summarize_noise [--seed 0]

Reads results/<run>/eval_metrics.json of the DPO and PPO-vs-RM runs (and GRPO where it
exists), the reward models' clean validation accuracy, and each run's measured flip rate.
Prints a markdown table (paste it into results/noise_seed<seed>.md) and saves
results/noise_seed<seed>.png. Runs that have not finished show as "–".
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on the lab PC
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results")
NOISE_SETTINGS = [
    ("none", 0.0),
    ("random", 0.1),
    ("random", 0.2),
    ("random", 0.3),
    ("random", 0.4),
    ("hard_pair", 0.3),
    ("length_bias", 0.3),
]
METHODS = ["dpo", "ppo", "grpo"]
METHOD_COLORS = {"dpo": "#eb6834", "ppo": "#2a78d6", "grpo": "#1baf7a"}  # categorical slots 2, 1, 3
TEXT_COLOR = "#52514e"


def load_json(path: Path) -> dict | None:
    """A JSON file's content, or None if it does not exist (run not finished)."""
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def run_name(prefix: str, noise_type: str, noise_rate: float, seed: int) -> str:
    """Results folder name for a run, e.g. ppo_random_0.1_s0 or rm_none_0.0_s0 (as make_run_name writes it)."""
    return f"{prefix}_{noise_type}_{noise_rate}_s{seed}"


def get_value(data: dict | None, key: str) -> float | None:
    """data[key], or None when the file was missing (data is None) or has no such key."""
    if data is None:
        return None
    return data.get(key)


def fmt(value: float | None, digits: int = 2) -> str:
    """A number for the table, or "–" when missing."""
    return "–" if value is None else f"{value:.{digits}f}"


def table_rows(seed: int) -> list[str]:
    """Markdown table: one row per (noise setting, method) with every metric of the write-up."""
    lines = [
        "| noise | flip rate | RM val acc | method | clean reward | drop vs 0% | KL | degenerate | hacking gap |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    clean_at_zero = {}
    for noise_type, noise_rate in NOISE_SETTINGS:
        rm = load_json(RESULTS / run_name("rm", noise_type, noise_rate, seed) / "eval_metrics.json")
        noise = load_json(RESULTS / run_name("rm", noise_type, noise_rate, seed) / "noise_stats.json")
        for method in METHODS:
            metrics = load_json(RESULTS / run_name(method, noise_type, noise_rate, seed) / "eval_metrics.json")
            if metrics is None:
                continue
            clean = metrics["clean_reward_mean"]
            if noise_type == "none":
                clean_at_zero[method] = clean
            drop = clean_at_zero[method] - clean if method in clean_at_zero else None
            flip_rate = get_value(noise, "measured_flip_rate")
            rm_accuracy = get_value(rm, "val_accuracy")
            hacking_gap = get_value(metrics, "reward_hacking_gap")  # None for DPO: it has no reward model
            lines.append(
                f"| {noise_type} {noise_rate} | {fmt(flip_rate, 3)} | {fmt(rm_accuracy, 3)} | {method.upper()} "
                f"| {clean:.2f} ± {metrics['clean_reward_se']:.2f} | {fmt(drop)} "
                f"| {metrics['kl_mean']:.2f} | {metrics['degenerate_frac']:.1%} | {fmt(hacking_gap)} |"
            )
    return lines


def plot_random_noise(seed: int, out_path: Path) -> None:
    """Clean reward vs random flip rate, one line per method (with SE bars), base model as a reference line."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    random_settings = [(t, r) for t, r in NOISE_SETTINGS if t in ("none", "random")]
    for method in METHODS:
        rates, means, ses = [], [], []
        for noise_type, noise_rate in random_settings:
            metrics = load_json(RESULTS / run_name(method, noise_type, noise_rate, seed) / "eval_metrics.json")
            if metrics is not None:
                rates.append(noise_rate)
                means.append(metrics["clean_reward_mean"])
                ses.append(metrics["clean_reward_se"])
        if len(rates) > 1:  # GRPO only has 0% noise: nothing to draw as a line
            ax.errorbar(
                rates, means, yerr=ses, color=METHOD_COLORS[method], marker="o", linewidth=2, label=method.upper()
            )
    base = load_json(RESULTS / "base" / "eval_metrics.json")
    ax.axhline(base["clean_reward_mean"], color=TEXT_COLOR, linestyle="--", linewidth=1, label="base model")
    ax.set_xlabel("share of flipped preference labels (random noise)")
    ax.set_ylabel("clean reward (judge log-odds)")
    ax.set_title(f"Clean reward vs label noise, seed {seed} (500 eval prompts)", fontsize=11)
    ax.grid(color="#e5e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def main() -> None:
    """Print the table and save the plot for one seed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    seed = parser.parse_args().seed
    print("\n".join(table_rows(seed)))
    out_path = RESULTS / f"noise_seed{seed}.png"
    plot_random_noise(seed, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
