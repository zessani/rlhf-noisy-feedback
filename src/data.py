"""Build the fixed datasets: prompts, preference pairs, judge labels.

Run once (on the lab PC for the real data):
    python -m src.data --config configs/base.yaml

Writes to data/:
    train_pairs.jsonl   5000 pairs from the IMDb train split (clean labels)
    val_pairs.jsonl     500 pairs from the train split, used to measure RM accuracy
    eval_prompts.jsonl  500 prompts from the IMDb test split (no completions)
    data_stats.json     summary numbers about the pairs
Noise is NOT applied here; noise.py applies it per run on top of these files.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoModelForCausalLM

from src.common import (
    Judge,
    generate_fixed_length,
    get_device,
    load_config,
    load_policy_tokenizer,
    set_seed,
    write_jsonl,
)


def clean_review(text):
    """IMDb reviews contain HTML line breaks; turn them into spaces."""
    return " ".join(text.replace("<br />", " ").split())


def make_prompts(reviews, n, rng, min_words, max_words):
    """Take the first k words (k uniform in [min_words, max_words]) of n reviews."""
    prompts = []
    for review in reviews[:n]:
        k = rng.randint(min_words, max_words)
        prompts.append(" ".join(clean_review(review).split()[:k]))
    return prompts


def sample_pairs(model, tok, judge, prompts, cfg, rng):
    """Two completions per prompt, each with its own random length, labeled by the judge.

    We sample pair_max_tokens for both completions, then cut each one to its own
    length L. Cutting an autoregressive sample after L tokens gives exactly a
    sample of length L, so this is the same as sampling L tokens directly.
    """
    d = cfg["data"]
    doubled = [p for p in prompts for _ in range(2)]  # [p0, p0, p1, p1, ...]
    gens = generate_fixed_length(model, tok, doubled, d["pair_max_tokens"], d["gen_batch_size"])

    responses, lengths = [], []
    for _, response_ids in gens:
        length = rng.randint(d["pair_min_tokens"], d["pair_max_tokens"])
        responses.append(tok.decode(response_ids[:length]))
        lengths.append(length)

    # The judge scores the full text: prompt + response.
    scores = judge.score([p + r for p, r in zip(doubled, responses)], cfg["eval"]["judge_batch_size"])

    pairs = []
    for i, prompt in enumerate(prompts):
        a, b = 2 * i, 2 * i + 1
        pairs.append(
            {
                "prompt": prompt,
                "response_a": responses[a],
                "response_b": responses[b],
                "len_a": lengths[a],
                "len_b": lengths[b],
                "score_a": scores[a],
                "score_b": scores[b],
                # Clean label: the judge prefers the more positive reply.
                "chosen": "a" if scores[a] >= scores[b] else "b",
            }
        )
    return pairs


def pair_stats(pairs):
    """Numbers we need later (e.g. to calibrate hard_pair and length_bias noise)."""
    gaps = np.array([abs(p["score_a"] - p["score_b"]) for p in pairs])
    chosen_len = np.array([p["len_" + p["chosen"]] for p in pairs])
    other_len = np.array([p["len_b" if p["chosen"] == "a" else "len_a"] for p in pairs])
    return {
        "n_pairs": len(pairs),
        "mean_score": float(np.mean([s for p in pairs for s in (p["score_a"], p["score_b"])])),
        "gap_mean": float(gaps.mean()),
        "gap_median": float(np.median(gaps)),
        "frac_gap_below_0.5": float((gaps < 0.5).mean()),
        # Fraction of pairs where the longer reply is the clean "chosen" one.
        # length_bias can only flip pairs where the longer reply was rejected.
        "frac_longer_is_chosen": float((chosen_len > other_len).mean()),
        "frac_equal_length": float((chosen_len == other_len).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    # Overrides for smoke tests only.
    parser.add_argument("--n_train", type=int)
    parser.add_argument("--n_val", type=int)
    parser.add_argument("--n_eval", type=int)
    parser.add_argument("--out_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    n_train = args.n_train or d["n_train_prompts"]
    n_val = args.n_val or d["n_val_prompts"]
    n_eval = args.n_eval or d["n_eval_prompts"]
    out_dir = Path(args.out_dir or d["out_dir"])

    set_seed(d["seed"])
    rng = random.Random(d["seed"])
    device = get_device()
    print(f"device={device} n_train={n_train} n_val={n_val} n_eval={n_eval} out={out_dir}")

    # Shuffle each split once, then slice. Train and val come from disjoint slices
    # of the train split; eval comes from the test split, so nothing overlaps.
    imdb = load_dataset(cfg["dataset"])
    train_reviews = list(imdb["train"]["text"])
    test_reviews = list(imdb["test"]["text"])
    rng.shuffle(train_reviews)
    rng.shuffle(test_reviews)

    lo, hi = d["prompt_min_words"], d["prompt_max_words"]
    train_prompts = make_prompts(train_reviews, n_train, rng, lo, hi)
    val_prompts = make_prompts(train_reviews[n_train:], n_val, rng, lo, hi)
    eval_prompts = make_prompts(test_reviews, n_eval, rng, lo, hi)

    tok = load_policy_tokenizer(cfg["policy_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["policy_model"]).to(device).eval()
    judge = Judge(cfg["judge_model"], device)

    train_pairs = sample_pairs(model, tok, judge, train_prompts, cfg, rng)
    val_pairs = sample_pairs(model, tok, judge, val_prompts, cfg, rng)

    write_jsonl(out_dir / "train_pairs.jsonl", train_pairs)
    write_jsonl(out_dir / "val_pairs.jsonl", val_pairs)
    write_jsonl(out_dir / "eval_prompts.jsonl", [{"prompt": p} for p in eval_prompts])

    stats = {"train": pair_stats(train_pairs), "val": pair_stats(val_pairs), "device": str(device)}
    with open(out_dir / "data_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
