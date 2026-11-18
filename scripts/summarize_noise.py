"""Noise results: tables by method and noise setting, and a plot of clean reward vs random noise.

    python -m scripts.summarize_noise [--seeds 0 1 2]

Reads results/<run>/eval_metrics.json of the DPO and PPO-vs-RM runs (and GRPO where it
exists), the reward models' clean validation accuracy, and each run's measured flip rate.

- One seed (default 0): prints a per-run table and saves results/noise_seed<seed>.png.
- Several seeds: prints a table of means over the seeds (± the std across seeds) and saves
  results/noise_seeds<seeds>.png, e.g. noise_seeds012.png. Only (setting, method) pairs that
  finished for every seed are included.

Paste the table into results/noise_seed<seed>.md or results/noise_seeds<seeds>.md.
"""

import argparse
import json
import statistics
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


def load_metrics(prefix: str, noise_type: str, noise_rate: float, seed: int) -> dict | None:
    """eval_metrics.json of one run, or None if it has not finished."""
    return load_json(RESULTS / run_name(prefix, noise_type, noise_rate, seed) / "eval_metrics.json")


def get_value(data: dict | None, key: str) -> float | None:
    """data[key], or None when the file was missing (data is None) or has no such key."""
    if data is None:
        return None
    return data.get(key)


def fmt(value: float | None, digits: int = 2) -> str:
    """A number for the table, or "–" when missing."""
    return "–" if value is None else f"{value:.{digits}f}"


def mean_or_none(values: list[float | None]) -> float | None:
    """Mean of the values, or None if any is missing (e.g. DPO has no hacking gap)."""
    if any(value is None for value in values):
        return None
    return statistics.mean(values)


def mean_and_std(values: list[float]) -> str:
    """Table cell "mean ± std" over the seeds."""
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def table_rows(seed: int) -> list[str]:
    """Markdown table for one seed: one row per (noise setting, method) with every metric of the write-up."""
    lines = [
        "| noise | flip rate | RM val acc | method | clean reward | drop vs 0% | KL | degenerate | hacking gap |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    clean_at_zero = {}
    for noise_type, noise_rate in NOISE_SETTINGS:
        rm = load_metrics("rm", noise_type, noise_rate, seed)
        noise = load_json(RESULTS / run_name("rm", noise_type, noise_rate, seed) / "noise_stats.json")
        for method in METHODS:
            metrics = load_metrics(method, noise_type, noise_rate, seed)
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


def seed_table_rows(seeds: list[int]) -> list[str]:
    """Markdown table over several seeds: means, with "± std across seeds" for clean reward and its drop.

    The drop is computed per seed (that seed's 0% run minus its noisy run), then averaged.
    Degenerate is the worst seed. A (setting, method) pair is left out unless every seed finished.
    """
    lines = [
        "| noise | flip rate | RM val acc | method | clean reward | drop vs 0% | KL | degenerate (max) | hacking gap |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    clean_at_zero = {}
    for noise_type, noise_rate in NOISE_SETTINGS:
        rms = [load_metrics("rm", noise_type, noise_rate, seed) for seed in seeds]
        rm_dirs = [RESULTS / run_name("rm", noise_type, noise_rate, seed) for seed in seeds]
        noises = [load_json(rm_dir / "noise_stats.json") for rm_dir in rm_dirs]
        flip_rate = mean_or_none([get_value(noise, "measured_flip_rate") for noise in noises])
        rm_accuracy = mean_or_none([get_value(rm, "val_accuracy") for rm in rms])
        for method in METHODS:
            runs = [load_metrics(method, noise_type, noise_rate, seed) for seed in seeds]
            if any(metrics is None for metrics in runs):
                continue
            clean = [metrics["clean_reward_mean"] for metrics in runs]
            if noise_type == "none":
                clean_at_zero[method] = clean
            if method in clean_at_zero:
                drops = [zero - value for zero, value in zip(clean_at_zero[method], clean, strict=True)]
                drop = mean_and_std(drops)
            else:
                drop = "–"
            kl = statistics.mean(metrics["kl_mean"] for metrics in runs)
            degenerate = max(metrics["degenerate_frac"] for metrics in runs)
            hacking_gap = mean_or_none([get_value(metrics, "reward_hacking_gap") for metrics in runs])
            lines.append(
                f"| {noise_type} {noise_rate} | {fmt(flip_rate, 3)} | {fmt(rm_accuracy, 3)} | {method.upper()} "
                f"| {mean_and_std(clean)} | {drop} | {kl:.2f} | {degenerate:.1%} | {fmt(hacking_gap)} |"
            )
    return lines


def random_noise_runs(method: str, seeds: list[int]) -> tuple[list[float], list[list[dict]]]:
    """For the 0% and random settings that finished for every seed: the rates, and each seed's eval metrics.

    Returns (rates, runs) where runs[i] lists one eval_metrics dict per seed for rates[i].
    """
    rates, runs = [], []
    for noise_type, noise_rate in NOISE_SETTINGS:
        if noise_type not in ("none", "random"):
            continue
        seed_runs = [load_metrics(method, noise_type, noise_rate, seed) for seed in seeds]
        if any(metrics is None for metrics in seed_runs):
            continue
        rates.append(noise_rate)
        runs.append(seed_runs)
    return rates, runs


def plot_random_noise(seeds: list[int], out_path: Path) -> None:
    """Clean reward vs random flip rate, one line per method, base model as a reference line.

    One seed: error bars are the standard error over prompts. Several seeds: the line is the mean
    over seeds, error bars are the std across seeds, and each seed is drawn as a faint dot.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method in METHODS:
        rates, runs = random_noise_runs(method, seeds)
        if len(rates) < 2:  # GRPO only has 0% noise: nothing to draw as a line
            continue
        color = METHOD_COLORS[method]
        clean = [[metrics["clean_reward_mean"] for metrics in seed_runs] for seed_runs in runs]
        means = [statistics.mean(values) for values in clean]
        if len(seeds) == 1:
            ses = [seed_runs[0]["clean_reward_se"] for seed_runs in runs]
        else:
            ses = [statistics.stdev(values) for values in clean]
            for rate, values in zip(rates, clean, strict=True):
                ax.scatter([rate] * len(values), values, color=color, alpha=0.35, s=14, linewidths=0)
        ax.errorbar(rates, means, yerr=ses, color=color, marker="o", linewidth=2, capsize=3, label=method.upper())
    base = load_json(RESULTS / "base" / "eval_metrics.json")
    ax.axhline(base["clean_reward_mean"], color=TEXT_COLOR, linestyle="--", linewidth=1, label="base model")
    ax.set_xlabel("share of flipped preference labels (random noise)")
    ax.set_ylabel("clean reward (judge log-odds)")
    if len(seeds) == 1:
        title = f"Clean reward vs label noise, seed {seeds[0]} (500 eval prompts)"
    else:
        title = f"Clean reward vs label noise, mean ± std over seeds {', '.join(map(str, seeds))}"
    ax.set_title(title, fontsize=11)
    ax.grid(color="#e5e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def main() -> None:
    """Print the table and save the plot for one seed, or for the mean over several seeds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    seeds = sorted(parser.parse_args().seeds)
    if len(seeds) == 1:
        print("\n".join(table_rows(seeds[0])))
        out_path = RESULTS / f"noise_seed{seeds[0]}.png"
    else:
        print("\n".join(seed_table_rows(seeds)))
        out_path = RESULTS / f"noise_seeds{''.join(map(str, seeds))}.png"
    plot_random_noise(seeds, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
