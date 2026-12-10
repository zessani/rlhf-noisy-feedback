"""python -m src.data --config configs/base.yaml"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase

from src.common import (
    Judge,
    generate_fixed_length,
    get_device,
    load_config,
    load_policy_tokenizer,
    set_seed,
    write_jsonl,
)


def clean_review(text: str) -> str:
    return " ".join(text.replace("<br />", " ").split())


def make_prompts(reviews: list[str], rng: random.Random, min_words: int, max_words: int) -> list[str]:
    prompts = []
    for review in reviews:
        k = rng.randint(min_words, max_words)
        words = clean_review(review).split()
        prompts.append(" ".join(words[:k]))
    return prompts


def load_shuffled_reviews(dataset_name: str, rng: random.Random) -> tuple[list[str], list[str]]:
    imdb = load_dataset(dataset_name)
    train_reviews = list(imdb["train"]["text"])
    test_reviews = list(imdb["test"]["text"])
    rng.shuffle(train_reviews)
    rng.shuffle(test_reviews)
    return train_reviews, test_reviews


def sample_completions(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    cfg: dict,
    rng: random.Random,
) -> tuple[list[str], list[int]]:
    data_cfg = cfg["data"]
    samples = generate_fixed_length(
        model,
        tok,
        prompts,
        n_tokens=data_cfg["pair_max_tokens"],
        batch_size=data_cfg["gen_batch_size"],
        sampling_cfg=cfg["sampling"],
    )
    completions, lengths = [], []
    for _, response_ids in samples:
        length = rng.randint(data_cfg["pair_min_tokens"], data_cfg["pair_max_tokens"])
        completions.append(tok.decode(response_ids[:length]))
        lengths.append(length)
    return completions, lengths


def build_pairs(
    prompts: list[str],
    completions: list[str],
    lengths: list[int],
    scores: list[float],
) -> list[dict]:
    pairs = []
    for i, prompt in enumerate(prompts):
        a, b = 2 * i, 2 * i + 1
        pairs.append(
            {
                "prompt": prompt,
                "response_a": completions[a],
                "response_b": completions[b],
                "len_a": lengths[a],
                "len_b": lengths[b],
                "score_a": scores[a],
                "score_b": scores[b],
                "chosen": "a" if scores[a] >= scores[b] else "b",
            }
        )
    return pairs


def make_pairs(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    judge: Judge,
    prompts: list[str],
    cfg: dict,
    rng: random.Random,
) -> list[dict]:
    doubled = [p for p in prompts for _ in range(2)]  # [p0, p0, p1, p1, ...]
    completions, lengths = sample_completions(model, tok, doubled, cfg, rng)
    full_texts = [p + c for p, c in zip(doubled, completions, strict=True)]
    scores = judge.score(full_texts, cfg["judge"]["batch_size"])
    return build_pairs(prompts, completions, lengths, scores)


def pair_stats(pairs: list[dict]) -> dict:
    gaps = np.array([abs(p["score_a"] - p["score_b"]) for p in pairs])
    chosen_len = np.array([p["len_a"] if p["chosen"] == "a" else p["len_b"] for p in pairs])
    rejected_len = np.array([p["len_b"] if p["chosen"] == "a" else p["len_a"] for p in pairs])
    all_scores = [p["score_a"] for p in pairs] + [p["score_b"] for p in pairs]
    return {
        "n_pairs": len(pairs),
        "mean_score": float(np.mean(all_scores)),
        "gap_mean": float(gaps.mean()),
        "gap_median": float(np.median(gaps)),
        # length_bias can only flip pairs where the longer reply was rejected.
        "frac_longer_is_chosen": float((chosen_len > rejected_len).mean()),
        "frac_longer_is_rejected": float((chosen_len < rejected_len).mean()),
        "frac_equal_length": float((chosen_len == rejected_len).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    # Overrides for smoke tests only.
    parser.add_argument("--n_train", type=int)
    parser.add_argument("--n_val", type=int)
    parser.add_argument("--n_eval", type=int)
    parser.add_argument("--out_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    n_train = args.n_train or data_cfg["n_train_prompts"]
    n_val = args.n_val or data_cfg["n_val_prompts"]
    n_eval = args.n_eval or data_cfg["n_eval_prompts"]
    out_dir = Path(args.out_dir or data_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(data_cfg["seed"])
    rng = random.Random(data_cfg["seed"])
    device = get_device()
    print(f"device={device} n_train={n_train} n_val={n_val} n_eval={n_eval} out={out_dir}")

    # Train and val are disjoint slices of the train split; eval comes from the test split.
    train_reviews, test_reviews = load_shuffled_reviews(cfg["dataset"], rng)
    min_words, max_words = data_cfg["prompt_min_words"], data_cfg["prompt_max_words"]
    train_prompts = make_prompts(train_reviews[:n_train], rng, min_words, max_words)
    val_prompts = make_prompts(train_reviews[n_train : n_train + n_val], rng, min_words, max_words)
    eval_prompts = make_prompts(test_reviews[:n_eval], rng, min_words, max_words)

    tok = load_policy_tokenizer(cfg["policy_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["policy_model"]).to(device).eval()
    judge = Judge(cfg["judge_model"], device, cfg["judge"]["max_length"])

    train_pairs = make_pairs(model, tok, judge, train_prompts, cfg, rng)
    val_pairs = make_pairs(model, tok, judge, val_prompts, cfg, rng)

    write_jsonl(out_dir / "train_pairs.jsonl", train_pairs)
    write_jsonl(out_dir / "val_pairs.jsonl", val_pairs)
    write_jsonl(out_dir / "eval_prompts.jsonl", [{"prompt": p} for p in eval_prompts])

    stats = {"train": pair_stats(train_pairs), "val": pair_stats(val_pairs), "device": str(device)}
    with open(out_dir / "data_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
