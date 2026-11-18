"""Noise results: tables by method and noise setting, and a plot of clean reward vs random noise.

    python -m scripts.summarize_noise [--seeds 0 1 2]

Reads results/<run>/eval_metrics.json of the DPO and PPO-vs-RM runs (and GRPO where it
exists), the reward models' clean validation accuracy, and each run's measured flip rate.

- One seed (default 0): prints a per-run table and saves results/noise_seed<seed>.png.
- Several seeds: prints a table of means over the seeds that finished (± the std across them,
  with their count n) and saves results/noise_seeds<seeds>.png, e.g. noise_seeds01234.png. It
  also prints the matched-KL table: DPO with the frozen settings, DPO in the matched-KL protocol
  (learning rate chosen per noise setting so that the seed-0 KL is closest to 3.1, by KL only),
  and PPO, over seeds 0-2.

Paste the table into results/noise_seed<seed>.md or results/noise_seeds<seeds>.md.
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

from src.common import load_config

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
MATCHED_KL_TARGET = 3.1  # DPO's KL at 0% noise with the frozen settings (results/frontier.md)
MATCHED_KL_SEEDS = [0, 1, 2]  # the seeds of the matched-KL protocol
FROZEN_DPO_LR = load_config("configs/dpo.yaml")["dpo"]["learning_rate"]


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


def mean_of_present(values: list[float | None]) -> float | None:
    """Mean of the values that are not None, or None if all are (e.g. DPO has no hacking gap)."""
    present = [value for value in values if value is not None]
    if not present:
        return None
    return statistics.mean(present)


def mean_and_std(values: list[float]) -> str:
    """Table cell "mean ± std" over the seeds (just the mean when there is only one seed)."""
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def finished_runs(prefix: str, noise_type: str, noise_rate: float, seeds: list[int]) -> dict[int, dict]:
    """{seed: eval_metrics} for the seeds whose run has finished."""
    runs = {}
    for seed in seeds:
        metrics = load_metrics(prefix, noise_type, noise_rate, seed)
        if metrics is not None:
            runs[seed] = metrics
    return runs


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
    """Markdown table over several seeds: means over the seeds that finished, "± std" across them, and n.

    The drop is computed per seed (that seed's 0% run minus its noisy run), then averaged over
    the seeds that have both. Degenerate is the worst seed.
    """
    lines = [
        "| noise | flip rate | RM val acc | method | n | clean reward | drop vs 0% | KL | degenerate (max) "
        "| hacking gap |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    zero_runs = {method: finished_runs(method, "none", 0.0, seeds) for method in METHODS}
    for noise_type, noise_rate in NOISE_SETTINGS:
        rms = [load_metrics("rm", noise_type, noise_rate, seed) for seed in seeds]
        rm_dirs = [RESULTS / run_name("rm", noise_type, noise_rate, seed) for seed in seeds]
        noises = [load_json(rm_dir / "noise_stats.json") for rm_dir in rm_dirs]
        flip_rate = mean_of_present([get_value(noise, "measured_flip_rate") for noise in noises])
        rm_accuracy = mean_of_present([get_value(rm, "val_accuracy") for rm in rms])
        for method in METHODS:
            runs = finished_runs(method, noise_type, noise_rate, seeds)
            if not runs:
                continue
            clean = [metrics["clean_reward_mean"] for metrics in runs.values()]
            drops = [
                zero_runs[method][seed]["clean_reward_mean"] - metrics["clean_reward_mean"]
                for seed, metrics in runs.items()
                if seed in zero_runs[method]
            ]
            drop = mean_and_std(drops) if drops else "–"
            kl = statistics.mean(metrics["kl_mean"] for metrics in runs.values())
            degenerate = max(metrics["degenerate_frac"] for metrics in runs.values())
            hacking_gap = mean_of_present([get_value(metrics, "reward_hacking_gap") for metrics in runs.values()])
            lines.append(
                f"| {noise_type} {noise_rate} | {fmt(flip_rate, 3)} | {fmt(rm_accuracy, 3)} | {method.upper()} "
                f"| {len(runs)} | {mean_and_std(clean)} | {drop} | {kl:.2f} | {degenerate:.1%} | {fmt(hacking_gap)} |"
            )
    return lines


def matched_kl_candidates(noise_type: str, noise_rate: float) -> dict[str, dict]:
    """Every seed-0 DPO run at one noise setting, by learning rate: the frozen run and the diag_lr sweep.

    Returns {run-name suffix: eval_metrics}, where the suffix is "" for the frozen run
    (lr from configs/dpo.yaml) and e.g. "_diag_lr1.0e-5" for a sweep run.
    """
    candidates = {}
    frozen = load_metrics("dpo", noise_type, noise_rate, 0)
    if frozen is not None:
        candidates[""] = frozen
    for run_dir in sorted(RESULTS.glob(f"{run_name('dpo', noise_type, noise_rate, 0)}_diag_lr*")):
        metrics = load_json(run_dir / "eval_metrics.json")
        if metrics is not None:
            candidates[run_dir.name.removeprefix(run_name("dpo", noise_type, noise_rate, 0))] = metrics
    return candidates


def choose_matched_lr(noise_type: str, noise_rate: float) -> str | None:
    """The run-name suffix of the learning rate whose seed-0 KL is closest to MATCHED_KL_TARGET (KL only).

    Returns None if no DPO run exists for this setting yet.
    """
    candidates = matched_kl_candidates(noise_type, noise_rate)
    if not candidates:
        return None
    return min(candidates, key=lambda suffix: abs(candidates[suffix]["kl_mean"] - MATCHED_KL_TARGET))


def lr_label(suffix: str) -> str:
    """The learning rate of a matched-KL run suffix, for the table ("" = the frozen run)."""
    return f"{FROZEN_DPO_LR} (frozen)" if suffix == "" else suffix.removeprefix("_diag_lr")


def matched_dpo_runs(noise_type: str, noise_rate: float, seeds: list[int]) -> tuple[str | None, dict[int, dict]]:
    """The chosen learning rate's suffix and {seed: eval_metrics} of its finished matched-KL DPO runs."""
    suffix = choose_matched_lr(noise_type, noise_rate)
    if suffix is None:
        return None, {}
    runs = {}
    for seed in seeds:
        metrics = load_json(RESULTS / f"{run_name('dpo', noise_type, noise_rate, seed)}{suffix}" / "eval_metrics.json")
        if metrics is not None:
            runs[seed] = metrics
    return suffix, runs


def clean_and_kl(runs: dict[int, dict]) -> str:
    """Table cell "clean reward (mean ± std) / KL mean (min-max over seeds), n" over the given runs."""
    if not runs:
        return "–"
    clean = [metrics["clean_reward_mean"] for metrics in runs.values()]
    kls = [metrics["kl_mean"] for metrics in runs.values()]
    return f"{mean_and_std(clean)} / {statistics.mean(kls):.2f} ({min(kls):.2f}-{max(kls):.2f}), n={len(runs)}"


def matched_kl_rows(seeds: list[int]) -> list[str]:
    """Markdown table: DPO with frozen settings vs DPO at matched KL vs PPO, clean reward / KL per setting."""
    lines = [
        "| noise | DPO frozen: clean / KL | DPO lr (picked on seed-0 KL) | DPO matched KL: clean / KL "
        "| PPO: clean / KL |",
        "|---|---|---|---|---|",
    ]
    for noise_type, noise_rate in NOISE_SETTINGS:
        suffix, matched = matched_dpo_runs(noise_type, noise_rate, seeds)
        frozen = finished_runs("dpo", noise_type, noise_rate, seeds)
        ppo = finished_runs("ppo", noise_type, noise_rate, seeds)
        lr = "–" if suffix is None else lr_label(suffix)
        lines.append(
            f"| {noise_type} {noise_rate} | {clean_and_kl(frozen)} | {lr} | {clean_and_kl(matched)} "
            f"| {clean_and_kl(ppo)} |"
        )
    return lines


def random_noise_runs(method: str, seeds: list[int]) -> tuple[list[float], list[list[dict]]]:
    """For the 0% and random settings: the rates, and the eval metrics of the seeds that finished.

    Returns (rates, runs) where runs[i] lists one eval_metrics dict per finished seed for rates[i];
    rates with no finished run are left out.
    """
    rates, runs = [], []
    for noise_type, noise_rate in NOISE_SETTINGS:
        if noise_type not in ("none", "random"):
            continue
        seed_runs = list(finished_runs(method, noise_type, noise_rate, seeds).values())
        if seed_runs:
            rates.append(noise_rate)
            runs.append(seed_runs)
    return rates, runs


def matched_random_noise_runs(seeds: list[int]) -> tuple[list[float], list[list[dict]]]:
    """Like random_noise_runs, for DPO in the matched-KL protocol (the chosen learning rate per rate)."""
    rates, runs = [], []
    for noise_type, noise_rate in NOISE_SETTINGS:
        if noise_type not in ("none", "random"):
            continue
        _, matched = matched_dpo_runs(noise_type, noise_rate, seeds)
        if matched:
            rates.append(noise_rate)
            runs.append(list(matched.values()))
    return rates, runs


def draw_line(ax: plt.Axes, rates: list[float], runs: list[list[dict]], color: str, label: str, dashed: bool) -> None:
    """One line of the plot: mean clean reward per rate, std across seeds as error bars, seeds as faint dots.

    With a single run per rate, the error bars are its standard error over prompts instead.
    """
    clean = [[metrics["clean_reward_mean"] for metrics in rate_runs] for rate_runs in runs]
    means = [statistics.mean(values) for values in clean]
    if all(len(values) == 1 for values in clean):
        errors = [rate_runs[0]["clean_reward_se"] for rate_runs in runs]
    else:
        errors = [statistics.stdev(values) if len(values) > 1 else 0.0 for values in clean]
        for rate, values in zip(rates, clean, strict=True):
            ax.scatter([rate] * len(values), values, color=color, alpha=0.35, s=14, linewidths=0)
    linestyle = "--" if dashed else "-"
    ax.errorbar(
        rates, means, yerr=errors, color=color, marker="o", linewidth=2, linestyle=linestyle, capsize=3, label=label
    )


def plot_random_noise(seeds: list[int], out_path: Path) -> None:
    """Clean reward vs random flip rate, one line per method, base model as a reference line.

    Each line is the mean over the seeds that finished (std across them as error bars, each seed a
    faint dot); with one seed, the error bars are the standard error over prompts. With several
    seeds, DPO in the matched-KL protocol (seeds 0-2) is drawn as a dashed line.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method in METHODS:
        rates, runs = random_noise_runs(method, seeds)
        if len(rates) > 1:  # GRPO only has 0% noise: nothing to draw as a line
            draw_line(ax, rates, runs, METHOD_COLORS[method], method.upper(), dashed=False)
    if len(seeds) > 1:
        rates, runs = matched_random_noise_runs(MATCHED_KL_SEEDS)
        if len(rates) > 1:
            seeds_label = ", ".join(map(str, MATCHED_KL_SEEDS))
            draw_line(ax, rates, runs, METHOD_COLORS["dpo"], f"DPO, matched KL (seeds {seeds_label})", dashed=True)
    base = load_json(RESULTS / "base" / "eval_metrics.json")
    ax.axhline(base["clean_reward_mean"], color=TEXT_COLOR, linestyle="--", linewidth=1, label="base model")
    ax.set_xlabel("share of flipped preference labels (random noise)")
    ax.set_ylabel("clean reward (judge log-odds)")
    if len(seeds) == 1:
        title = f"Clean reward vs label noise, seed {seeds[0]} (500 eval prompts)"
    else:
        title = f"Clean reward vs label noise, mean ± std over seeds {', '.join(map(str, seeds))} where finished"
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
        print()
        print("\n".join(matched_kl_rows(MATCHED_KL_SEEDS)))
        out_path = RESULTS / f"noise_seeds{''.join(map(str, seeds))}.png"
    plot_random_noise(seeds, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
