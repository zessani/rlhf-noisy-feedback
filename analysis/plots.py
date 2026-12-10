"""python -m analysis.plots: the five write-up figures from saved results."""

import statistics

import matplotlib

from scripts.summarize_noise import (
    MATCHED_KL_SEEDS,
    METHOD_COLORS,
    NOISE_SETTINGS,
    RESULTS,
    TEXT_COLOR,
    draw_line,
    finished_runs,
    load_json,
    matched_random_noise_runs,
    random_noise_runs,
    run_name,
)

matplotlib.use("Agg")  # no display on the lab PC
import matplotlib.pyplot as plt  # noqa: E402

FIGURES = RESULTS / "figures"
DPI = 200
NOISE_FIGSIZE = (6.0, 4.0)  # figures 1 and 2
RM_FIGSIZE = (5.5, 4.0)  # figure 3
KL_FIGSIZE = (6.5, 5.5)  # figure 4 (taller: the legend sits below the plot)
FIXED_SCALE_FIGSIZE = (9.0, 3.8)  # figure 5, two panels
KL_TICKS = [1, 2, 3, 5, 10, 20, 40]  # figure 4's log-scale KL axis
ALL_SEEDS = [0, 1, 2, 3, 4]
GRID_COLOR = "#e5e4e0"
JUDGE_PPO_COLOR = "#9a9893"  # neutral gray: PPO with the judge as reward is a reference, not a compared method
COLLAPSE_LOOP_FRAC = 0.05  # a run with at least this share of looping eval replies is marked as collapsed
GRPO_KL_TARGET = 3.3  # the KL the GRPO sweep aimed for (PPO's KL at 0% noise, judge reward)
GRPO_KL_LOSS_COEFS = ["0.05", "0.15", "0.4", "1.0"]  # configs/grpo_sweep/
GRPO_KL_IN_REWARD_RUNS = [  # the earlier GRPO design, KL inside the reward (results/STATUS.md)
    "grpo_none_0.0_s0_klreward",
    "grpo_none_0.0_s0_kl0.6",
    "grpo_none_0.0_s0_kl1.0",
    "grpo_none_0.0_s0_kl1.5",
]
CHECKPOINT_STEPS = (50, 100)  # GRPO sweep checkpoints evaluated with scripts/eval_checkpoints.sh (end: step 150)
# Figure 3's groups of PPO runs: (legend label, noise types, marker, hollow). length_bias is hollow
# because it is left out of the fit.
RM_GROUPS = [
    ("0% and random noise", ("none", "random"), "o", False),
    ("hard_pair", ("hard_pair",), "s", False),
    ("length_bias", ("length_bias",), "^", True),
]
FIXED_SCALE_RATES = [0.0, 0.2, 0.4]  # the fixed-scale ablation's noise levels (0% is the main run)
END_LABEL_ROOM = 0.13  # extra x-axis room (in noise rate) right of the last point, for the line-end labels


def require_metrics(run: str) -> dict:
    metrics = load_json(RESULTS / run / "eval_metrics.json")
    if metrics is None:
        raise FileNotFoundError(f"no results for {run} (results/{run}/eval_metrics.json)")
    return metrics


def zero_or_random_run(prefix: str, rate: float, seed: int) -> str:
    noise_type = "none" if rate == 0.0 else "random"
    return run_name(prefix, noise_type, rate, seed)


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str, legend: str = "inside") -> None:
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend == "below":
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    elif legend == "inside":
        ax.legend(frameon=False, fontsize=8)


def percent_axis(ax: plt.Axes, rates: list[float]) -> None:
    ax.set_xticks(rates)
    ax.set_xticklabels([f"{rate:.0%}" for rate in rates])


def label_line_end(ax: plt.Axes, x: float, y: float, text: str) -> None:
    ax.annotate(text, (x, y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT_COLOR)
    ax.set_xlim(right=x + END_LABEL_ROOM)


def mean_clean(runs: list[dict]) -> float:
    return statistics.mean(m["clean_reward_mean"] for m in runs)


def draw_base_line(ax: plt.Axes) -> None:
    base = require_metrics("base")
    ax.axhline(base["clean_reward_mean"], color=TEXT_COLOR, linestyle=":", linewidth=1, label="base model")


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=DPI, bbox_inches="tight")  # keeps legends placed outside the axes
    plt.close(fig)
    print(f"saved {FIGURES / name}")


def plot_noise_frozen() -> None:
    fig, ax = plt.subplots(figsize=NOISE_FIGSIZE)
    for method in ("dpo", "ppo"):
        rates, runs = random_noise_runs(method, ALL_SEEDS)
        draw_line(ax, rates, runs, METHOD_COLORS[method], method.upper(), dashed=False)
        label_line_end(ax, rates[-1], mean_clean(runs[-1]), method.upper())
    draw_base_line(ax)
    style_axes(
        ax,
        "Frozen settings: clean reward vs label noise (mean ± std over seeds)",
        "share of flipped preference labels (random noise)",
        "clean reward",
    )
    percent_axis(ax, rates)
    save(fig, "fig1_noise_frozen.png")


def plot_noise_matched() -> None:
    fig, ax = plt.subplots(figsize=NOISE_FIGSIZE)
    rates, runs = matched_random_noise_runs(MATCHED_KL_SEEDS)
    draw_line(ax, rates, runs, METHOD_COLORS["dpo"], "DPO, matched KL", dashed=False)
    label_line_end(ax, rates[-1], mean_clean(runs[-1]), "DPO, matched KL")
    rates, runs = random_noise_runs("dpo", MATCHED_KL_SEEDS)
    draw_line(ax, rates, runs, METHOD_COLORS["dpo"], "DPO, frozen settings", dashed=True)
    label_line_end(ax, rates[-1], mean_clean(runs[-1]), "DPO, frozen")
    rates, runs = random_noise_runs("ppo", MATCHED_KL_SEEDS)
    draw_line(ax, rates, runs, METHOD_COLORS["ppo"], "PPO", dashed=False)
    label_line_end(ax, rates[-1], mean_clean(runs[-1]), "PPO")
    draw_base_line(ax)
    style_axes(
        ax,
        "DPO at matched KL (near 3.1) vs PPO (mean ± std over seeds 0-2)",
        "share of flipped preference labels (random noise)",
        "clean reward",
    )
    percent_axis(ax, rates)
    save(fig, "fig2_noise_matched_kl.png")


def ppo_rm_points() -> list[dict]:
    points = []
    for noise_type, noise_rate in NOISE_SETTINGS:
        for seed, metrics in finished_runs("ppo", noise_type, noise_rate, ALL_SEEDS).items():
            rm = require_metrics(run_name("rm", noise_type, noise_rate, seed))
            points.append(
                {
                    "noise_type": noise_type,
                    "rm_accuracy": rm["val_accuracy"],
                    "clean": metrics["clean_reward_mean"],
                    "collapsed": metrics["degenerate_frac"] >= COLLAPSE_LOOP_FRAC,
                }
            )
    return points


def correlation(points: list[dict]) -> float:
    return statistics.correlation([p["rm_accuracy"] for p in points], [p["clean"] for p in points])


def draw_rm_groups(ax: plt.Axes, points: list[dict]) -> None:
    color = METHOD_COLORS["ppo"]
    for label, noise_types, marker, hollow in RM_GROUPS:
        group = [p for p in points if p["noise_type"] in noise_types]
        ax.scatter(
            [p["rm_accuracy"] for p in group],
            [p["clean"] for p in group],
            marker=marker,
            facecolors="none" if hollow else color,
            edgecolors=color,
            s=36,
            label=label,
        )


def annotate_collapsed(ax: plt.Axes, points: list[dict]) -> None:
    for p in points:
        if p["collapsed"]:
            ax.annotate(
                "collapsed run",
                (p["rm_accuracy"], p["clean"]),
                xytext=(20, 18),  # label offset in points, up and right of the marker
                textcoords="offset points",
                fontsize=7,
                color=TEXT_COLOR,
                arrowprops={"arrowstyle": "-", "color": TEXT_COLOR, "linewidth": 0.6},
            )


def draw_fit_line(ax: plt.Axes, points: list[dict], label: str) -> None:
    accuracies = [p["rm_accuracy"] for p in points]
    fit = statistics.linear_regression(accuracies, [p["clean"] for p in points])
    xs = [min(accuracies), max(accuracies)]
    ax.plot(xs, [fit.intercept + fit.slope * x for x in xs], color=TEXT_COLOR, linewidth=1, label=label)


def plot_ppo_vs_rm_accuracy() -> dict:
    points = ppo_rm_points()
    without_length_bias = [p for p in points if p["noise_type"] != "length_bias"]
    r_without = correlation(without_length_bias)
    fig, ax = plt.subplots(figsize=RM_FIGSIZE)
    draw_rm_groups(ax, points)
    annotate_collapsed(ax, points)
    draw_fit_line(ax, without_length_bias, f"fit without length_bias (r = {r_without:.2f})")
    style_axes(
        ax,
        "PPO clean reward vs reward model accuracy (every run, seeds 0-4)",
        "reward model accuracy on clean validation pairs",
        "PPO clean reward",
    )
    save(fig, "fig3_ppo_vs_rm_accuracy.png")
    return {
        "n": len(points),
        "n_without": len(without_length_bias),
        "r_without": r_without,
        "r_all": correlation(points),
        "length_bias_clean": [p["clean"] for p in points if p["noise_type"] == "length_bias"],
    }


def sorted_by_kl(runs: list[str]) -> list[dict]:
    return sorted((require_metrics(run) for run in runs), key=lambda m: m["kl_mean"])


def sweep_end_runs(pattern: str) -> list[str]:
    return [path.name for path in sorted(RESULTS.glob(pattern)) if "_step_" not in path.name]


def grpo_trajectory(coef: str) -> list[dict]:
    run = f"grpo_none_0.0_s0_klloss{coef}"
    return [require_metrics(f"{run}_step_{step:04d}") for step in CHECKPOINT_STEPS] + [require_metrics(run)]


def draw_kl_line(ax: plt.Axes, points: list[dict], **style) -> None:
    ax.plot([m["kl_mean"] for m in points], [m["clean_reward_mean"] for m in points], **style)


def draw_kl_dots(ax: plt.Axes, points: list[dict], **style) -> None:
    ax.scatter([m["kl_mean"] for m in points], [m["clean_reward_mean"] for m in points], **style)


def draw_grpo_sweep(ax: plt.Axes) -> None:
    color = METHOD_COLORS["grpo"]
    for index, coef in enumerate(GRPO_KL_LOSS_COEFS):
        points = grpo_trajectory(coef)
        label = "GRPO, KL loss (steps 50/100/150)" if index == 0 else None
        draw_kl_line(ax, points, color=color, marker="s", markersize=4, linewidth=1, label=label)
        end = points[-1]
        ax.annotate(
            coef,
            (end["kl_mean"], end["clean_reward_mean"]),
            xytext=(4, 2),  # label offset in points, just right of the end point
            textcoords="offset points",
            fontsize=7,
            color=TEXT_COLOR,
        )
    old = [require_metrics(run) for run in GRPO_KL_IN_REWARD_RUNS]
    draw_kl_dots(
        ax, old, facecolors="none", edgecolors=color, marker="s", s=30, label="GRPO, KL in reward (earlier design)"
    )


def plot_reward_vs_kl() -> None:
    fig, ax = plt.subplots(figsize=KL_FIGSIZE)
    judge_ppo = sorted_by_kl(sweep_end_runs("ppo_judge_s0_std_kl*"))
    draw_kl_line(
        ax,
        judge_ppo,
        color=JUDGE_PPO_COLOR,
        marker="o",
        markersize=4,
        linewidth=1,
        label="PPO, judge as reward (upper bound)",
    )
    dpo_beta = sorted_by_kl(sweep_end_runs("dpo_none_0.0_s0_beta*"))
    draw_kl_line(
        ax,
        dpo_beta,
        color=METHOD_COLORS["dpo"],
        marker="o",
        markersize=4,
        linewidth=1.5,
        label="DPO, beta sweep (seed 0)",
    )
    dpo_seeds = list(finished_runs("dpo", "none", 0.0, ALL_SEEDS).values())
    draw_kl_dots(
        ax, dpo_seeds, color=METHOD_COLORS["dpo"], marker="o", s=30, zorder=3, label="DPO, frozen settings (seeds 0-4)"
    )
    ppo_seeds = list(finished_runs("ppo", "none", 0.0, ALL_SEEDS).values())
    draw_kl_dots(ax, ppo_seeds, color=METHOD_COLORS["ppo"], marker="D", s=30, zorder=3, label="PPO vs RM (seeds 0-4)")
    draw_grpo_sweep(ax)
    target_label = f"GRPO's KL target ({GRPO_KL_TARGET})"
    ax.axvline(GRPO_KL_TARGET, color=TEXT_COLOR, linestyle=":", linewidth=1, label=target_label)
    ax.set_xscale("log")
    ax.set_xticks(KL_TICKS)
    ax.set_xticklabels([str(tick) for tick in KL_TICKS])
    ax.minorticks_off()
    style_axes(
        ax,
        "0% noise: clean reward vs KL from the base model (labels: GRPO kl_loss_coef)",
        "KL from the base model (nats, log scale)",
        "clean reward",
        legend="below",
    )
    save(fig, "fig4_reward_vs_kl_zero_noise.png")


def fixed_scale_runs(prefix: str, suffix: str) -> list[dict]:
    runs = []
    for rate in FIXED_SCALE_RATES:
        name = zero_or_random_run(prefix, rate, 0)
        if rate != 0.0:
            name += suffix
        runs.append(require_metrics(name))
    return runs


def draw_metric(ax: plt.Axes, runs: list[dict], key: str, color: str, label: str, dashed: bool) -> None:
    ax.errorbar(
        FIXED_SCALE_RATES,
        [m[f"{key}_mean"] for m in runs],
        yerr=[m[f"{key}_se"] for m in runs],
        color=color,
        marker="o",
        markerfacecolor="none" if dashed else color,
        linestyle="--" if dashed else "-",
        linewidth=2,
        capsize=3,
        label=label,
    )


def plot_fixed_scale() -> None:
    ppo, dpo = METHOD_COLORS["ppo"], METHOD_COLORS["dpo"]
    lines = [  # (runs, color, legend label, short end label, dashed)
        (fixed_scale_runs("ppo", ""), ppo, "PPO, each RM standardized (main)", "PPO, standardized", False),
        (fixed_scale_runs("ppo", "_fixed_scale"), ppo, "PPO, one fixed scale for every RM", "PPO, fixed scale", True),
        (fixed_scale_runs("dpo", ""), dpo, "DPO, frozen settings", "DPO", False),
    ]
    fig, (ax_clean, ax_kl) = plt.subplots(1, 2, figsize=FIXED_SCALE_FIGSIZE)
    for runs, color, label, end_label, dashed in lines:
        draw_metric(ax_clean, runs, "clean_reward", color, label, dashed)
        draw_metric(ax_kl, runs, "kl", color, label, dashed)
        label_line_end(ax_clean, FIXED_SCALE_RATES[-1], runs[-1]["clean_reward_mean"], end_label)
        label_line_end(ax_kl, FIXED_SCALE_RATES[-1], runs[-1]["kl_mean"], end_label)
    draw_base_line(ax_clean)
    xlabel = "share of flipped labels (random noise)"
    style_axes(ax_clean, "Clean reward (seed 0, ± standard error)", xlabel, "clean reward", legend="none")
    kl_label = "KL from the base model (nats)"
    style_axes(ax_kl, "KL from the base model (seed 0, ± standard error)", xlabel, kl_label, legend="none")
    handles, labels = ax_clean.get_legend_handles_labels()  # one legend below both panels (same lines)
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(labels), loc="upper center",
               bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    percent_axis(ax_clean, FIXED_SCALE_RATES)
    percent_axis(ax_kl, FIXED_SCALE_RATES)
    save(fig, "fig5_fixed_scale_ablation.png")


def grpo_bracket() -> tuple[tuple[str, dict], tuple[str, dict]]:
    ends = {coef: require_metrics(f"grpo_none_0.0_s0_klloss{coef}") for coef in GRPO_KL_LOSS_COEFS}
    below = [c for c in ends if ends[c]["kl_mean"] < GRPO_KL_TARGET]
    above = [c for c in ends if ends[c]["kl_mean"] >= GRPO_KL_TARGET]
    closest_below = max(below, key=lambda c: ends[c]["kl_mean"])
    closest_above = min(above, key=lambda c: ends[c]["kl_mean"])
    return (closest_below, ends[closest_below]), (closest_above, ends[closest_above])


def dpo_ppo_zero_noise_ranges() -> dict:
    points = sorted_by_kl(sweep_end_runs("dpo_none_0.0_s0_beta*"))
    points += list(finished_runs("dpo", "none", 0.0, ALL_SEEDS).values())
    points += list(finished_runs("ppo", "none", 0.0, ALL_SEEDS).values())
    kls = [m["kl_mean"] for m in points]
    cleans = [m["clean_reward_mean"] for m in points]
    return {"kl": (min(kls), max(kls)), "clean": (min(cleans), max(cleans))}


def write_captions(rm_fit: dict) -> None:
    (low_coef, low_end), (high_coef, high_end) = grpo_bracket()
    others = dpo_ppo_zero_noise_ranges()
    lb_low, lb_high = min(rm_fit["length_bias_clean"]), max(rm_fit["length_bias_clean"])
    coefs = ", ".join(GRPO_KL_LOSS_COEFS)
    captions = [
        "# Figure captions",
        "",
        "- **fig1_noise_frozen.png**: With DPO and PPO settings frozen at their 0%-noise values, PPO's clean"
        " reward holds up much better under random label noise than DPO's, but varies much more across seeds"
        " (mean ± std over seeds 0-4 where finished: 5 seeds at 0/30/40%, 3 at 10/20%; faint dots are single seeds).",
        "- **fig2_noise_matched_kl.png**: When DPO's learning rate is raised per noise level so its KL stays near"
        " 3.1 (chosen on seed-0 KL only), DPO is as robust as PPO or more and much steadier across seeds"
        " (seeds 0-2; dashed: DPO with the frozen settings).",
        f"- **fig3_ppo_vs_rm_accuracy.png**: PPO's clean reward tracks its reward model's accuracy on clean"
        f" validation pairs (r = {rm_fit['r_without']:.2f} over {rm_fit['n_without']} runs outside length_bias,"
        f" {rm_fit['r_all']:.2f} over all {rm_fit['n']}); the length_bias RMs are inaccurate, yet PPO still"
        f" scores {lb_low:.2f}-{lb_high:.2f} with them, presumably because every reply has the same length.",
        f"- **fig4_reward_vs_kl_zero_noise.png**: At 0% noise GRPO's kl_loss_coef sweep ({coefs}) brackets its KL"
        f" target of {GRPO_KL_TARGET}, but the two runs on either side reach a clean reward of only"
        f" {low_end['clean_reward_mean']:.2f} ({low_coef}, KL {low_end['kl_mean']:.1f}) and"
        f" {high_end['clean_reward_mean']:.2f} ({high_coef}, KL {high_end['kl_mean']:.1f}), against"
        f" {others['clean'][0]:.2f}-{others['clean'][1]:.2f} for DPO and PPO against the same reward model at KL"
        f" {others['kl'][0]:.1f}-{others['kl'][1]:.1f} (seed-0 sweeps; GRPO lines run through steps 50, 100 and 150).",
        "- **fig5_fixed_scale_ablation.png**: With one fixed scale for every reward model instead of per-RM"
        " standardization, PPO's KL shrinks under noise and its clean reward falls below DPO's, which suggests"
        " most of PPO's robustness comes from the rescaling (seed 0 only; error bars are standard errors over the"
        " 500 eval prompts).",
        "",
        "Written by `python -m analysis.plots`. All results are provisional (results/STATUS.md).",
        "",
    ]
    (FIGURES / "captions.md").write_text("\n".join(captions))
    print(f"saved {FIGURES / 'captions.md'}")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    plot_noise_frozen()
    plot_noise_matched()
    rm_fit = plot_ppo_vs_rm_accuracy()
    plot_reward_vs_kl()
    plot_fixed_scale()
    write_captions(rm_fit)


if __name__ == "__main__":
    main()
