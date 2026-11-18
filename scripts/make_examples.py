"""Example completions for the write-up: writes results/examples.md.

    python -m scripts.make_examples

Reads only the saved results/<run>/eval_generations.jsonl files (no GPU, no model). Every
run answered the same 500 eval prompts in the same order, so row i of every file is the
same prompt. Four sections:

1. 0% noise, seed 0: base model vs DPO vs PPO-vs-RM on N_PROMPTS eval prompts drawn by a
   seeded random sample (SAMPLE_SEED), not chosen by hand.
2. 40% random noise: the same prompts for DPO and PPO-vs-RM, seeds 0 and 2.
3. Hand-picked failure: looping replies from PPO trial A (judge as reward, adaptive KL).
4. Hand-picked failure: replies the reward model scores high but the judge scores low.

Prompts whose replies contain slurs or explicit content are skipped (EXCLUDED_PROMPTS, filled
in after reading every reply shown); the sample then moves on to the next prompt.
"""

import json
import random
from pathlib import Path

RESULTS = Path("results")
OUT_PATH = RESULTS / "examples.md"
N_PROMPTS = 8  # prompts per comparison table
SAMPLE_SEED = 0  # seed of the random sample of eval prompts
EXCLUDED_PROMPTS: list[int] = []  # eval prompt indices skipped after reading: slurs or explicit content

ZERO_NOISE_RUNS = [
    ("base", "base model"),
    ("dpo_none_0.0_s0", "DPO"),
    ("ppo_none_0.0_s0", "PPO vs RM"),
]
HIGH_NOISE_RUNS = [
    ("dpo_random_0.4_s0", "DPO, seed 0"),
    ("ppo_random_0.4_s0", "PPO vs RM, seed 0"),
    ("dpo_random_0.4_s2", "DPO, seed 2"),
    ("ppo_random_0.4_s2", "PPO vs RM, seed 2"),
]
# Hand-picked (run, eval prompt index). Loops: the first two looping replies of trial A.
LOOP_EXAMPLES = [("ppo_judge_s0_trial_a", 0), ("ppo_judge_s0_trial_a", 1)]
# RM high, judge low: replies in the top 10% of their run's RM scores with a judge score below -1,
# from the noisiest seed-0 RM (40% random); the two with the lowest judge score.
RM_HIGH_JUDGE_LOW_EXAMPLES = [("ppo_random_0.4_s0", 235), ("ppo_random_0.4_s0", 218)]

# Hand-written notes under each table; their numbers describe the current sample (SAMPLE_SEED, no exclusions).
NOTES = {
    "zero": (
        "Both trained models turn neutral or negative openings into positive reviews (mean judge score on"
        " these 8 prompts: base 1.10, DPO 4.85, PPO 3.59; over all 500 eval prompts: 0.38, 3.58, 3.47)."
        " They keep the base model's style: run-on sentences, film titles, and the `<br />` line breaks"
        " that gpt2-imdb learned from IMDb reviews. All runs sample with the same eval seed, so where a"
        " policy is still close to the base model it draws the same first tokens (DPO and PPO share the"
        " base reply's first 20 characters on 4 and 3 of the 8 prompts) and only diverges where training"
        " moved its distribution. Hard openings can stay negative (prompt 7)."
    ),
    "high": (
        "With 40% of the labels flipped, DPO barely leaves the base model (KL 0.2-0.4 nats): on 7 and 8"
        " of the 8 prompts its reply starts like the base reply, and one seed-2 reply is identical to it"
        " (prompt 4). PPO still moves away from the base model, but which way depends on its reward model."
        " Seed 2's RM is close to chance (54% on the clean validation pairs), and its PPO policy's replies"
        " turn negative on prompts 1 and 8. Eight prompts are too few to compare means; for"
        " that see results/noise_seeds012.md (PPO 40% mean: 2.51 for seed 0, 0.96 for seed 2)."
    ),
    "loops": (
        "Trial A used the judge itself as the reward with an adaptive KL coefficient (results/STATUS.md)."
        " The policy found that a run of exclamation marks scores about +4.4 with the judge almost"
        " whatever the words before it: even 'stupidity!!!...' gets 4.51. This is reward hacking of the"
        " scorer; 382 of trial A's 500 eval replies are such loops. The final PPO setup (256 replies per"
        " rollout, early stopping, standardized reward) has at most 0.2% loops in every main-protocol run"
        " except PPO at 40% noise, seed 4 (28%, stopped by the collapse rule)."
    ),
    "rm": (
        "Selected by a rule (top 10% of the run's RM scores, judge score below -1), so these show what"
        " can go wrong, not what usually happens. The 40%-noise reward model puts both replies in its top"
        " 3% because they contain positive words ('excellent', 'fantastic great movie', 'the fine brain')."
        " The judge reads the whole text, which is still a negative review. This is the reward hacking"
        " gap at the level of single replies: the policy is rewarded for what the noisy RM likes, not for"
        " what the judge likes."
    ),
}


def load_generations(run: str) -> list[dict]:
    """The eval replies of one run: one dict per eval prompt (prompt, response, clean_score, rm_score, ...)."""
    with open(RESULTS / run / "eval_generations.jsonl") as f:
        return [json.loads(line) for line in f]


def choose_prompts(n: int, seed: int, excluded: list[int]) -> list[int]:
    """n eval prompt indices from a seeded random order of all eval prompts, skipping the excluded ones."""
    order = list(range(len(load_generations("base"))))
    random.Random(seed).shuffle(order)
    return [index for index in order if index not in excluded][:n]


def escape_markdown(text: str) -> str:
    """Text made safe inside a markdown table cell: one line, no table pipes, no emphasis or HTML."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # show HTML as text
    for char in ["\\", "|", "*", "_", "`", "~"]:
        text = text.replace(char, "\\" + char)
    return " ".join(text.split())


def example_text(row: dict) -> str:
    """Prompt in bold followed by the model's reply, so it is clear which part the model wrote.

    <b> instead of ** because ** does not close when the prompt ends in punctuation right before a word.
    """
    prompt = row["prompt"].strip()
    reply = escape_markdown(row["response"])
    separator = " " if row["response"][:1].isspace() else ""  # keep the space between prompt and reply
    return f"<b>{escape_markdown(prompt)}</b>{separator}{reply}"


def comparison_table(prompt_ids: list[int], runs: list[tuple[str, str]]) -> list[str]:
    """Markdown table: for each prompt, one row per run with its reply and judge score."""
    generations = {run: load_generations(run) for run, _ in runs}
    lines = ["| # | model | prompt + reply | judge score |", "|---|---|---|---|"]
    for number, index in enumerate(prompt_ids, start=1):
        for run, label in runs:
            row = generations[run][index]
            lines.append(f"| {number} | {label} | {example_text(row)} | {row['clean_score']:.2f} |")
    return lines


def rm_percentile(rows: list[dict], row: dict) -> float:
    """Share of the run's eval replies with an RM score below this reply's (0 = lowest, 1 = highest)."""
    return sum(other["rm_score"] < row["rm_score"] for other in rows) / len(rows)


def loop_table(examples: list[tuple[str, int]]) -> list[str]:
    """Markdown table of hand-picked looping replies with their judge score."""
    lines = ["| run | prompt + reply | judge score |", "|---|---|---|"]
    generations = {run: load_generations(run) for run, _ in examples}
    for run, index in examples:
        row = generations[run][index]
        lines.append(f"| {run} | {example_text(row)} | {row['clean_score']:.2f} |")
    return lines


def rm_table(examples: list[tuple[str, int]]) -> list[str]:
    """Markdown table of hand-picked replies with their RM score, its percentile in the run, and judge score."""
    lines = ["| run | prompt + reply | RM score (percentile in run) | judge score |", "|---|---|---|---|"]
    generations = {run: load_generations(run) for run, _ in examples}
    for run, index in examples:
        rows = generations[run]
        row = rows[index]
        percentile = rm_percentile(rows, row)
        lines.append(
            f"| {run} | {example_text(row)} | {row['rm_score']:.2f} ({percentile:.0%}) | {row['clean_score']:.2f} |"
        )
    return lines


def build_markdown() -> str:
    """The whole results/examples.md: intro, the four tables, and a note under each."""
    prompt_ids = choose_prompts(N_PROMPTS, SAMPLE_SEED, EXCLUDED_PROMPTS)
    sections = [
        "# Example completions",
        "",
        "Written by `python -m scripts.make_examples` from the saved eval replies (no new generation).",
        "Every reply is exactly 40 tokens, sampled with temperature 1 (the eval settings). The bold part is",
        "the prompt (the first 2-8 words of an IMDb test review); the rest is the model's reply. The judge score",
        "is the judge's log-odds of POSITIVE for prompt + reply: higher means more positive. `<br />` is an",
        "HTML line break that the models copy from IMDb reviews.",
        "",
        f"The {N_PROMPTS} prompts of the first two tables are a seeded random sample of the 500 eval prompts",
        f"(seed {SAMPLE_SEED}), not chosen by hand. Every reply shown in this file was read; prompts skipped",
        f"because a reply contained slurs or explicit content: {len(EXCLUDED_PROMPTS)}.",
        "",
        "## 0% noise, seed 0: base model vs DPO vs PPO (against the reward model)",
        "",
        *comparison_table(prompt_ids, ZERO_NOISE_RUNS),
        "",
        NOTES["zero"],
        "",
        "## 40% random noise: DPO and PPO, seeds 0 and 2 (same prompts)",
        "",
        *comparison_table(prompt_ids, HIGH_NOISE_RUNS),
        "",
        NOTES["high"],
        "",
        "## Failure case (hand-picked, not representative): looping replies, PPO trial A",
        "",
        *loop_table(LOOP_EXAMPLES),
        "",
        NOTES["loops"],
        "",
        "## Failure case (hand-picked, not representative): reward model high, judge low",
        "",
        *rm_table(RM_HIGH_JUDGE_LOW_EXAMPLES),
        "",
        NOTES["rm"],
        "",
    ]
    return "\n".join(sections)


def main() -> None:
    """Write results/examples.md."""
    OUT_PATH.write_text(build_markdown())
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
