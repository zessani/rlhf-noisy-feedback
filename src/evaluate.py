"""Evaluate a policy on the 500 fixed eval prompts.

Metrics (same for every run):
    clean_reward  mean judge log-odds of prompt + reply
    kl            mean of sum_t [log pi(y_t) - log pi_ref(y_t)] over the policy's own replies
    rm_score      mean reward-model score of the same replies (only if --reward_model is given)

Usage:
    python -m src.evaluate --policy lvwerra/gpt2-imdb --run_name base
    python -m src.evaluate --policy checkpoints/ppo_x --reward_model checkpoints/rm_x --run_name ppo_x
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
import trl
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from src.common import (
    Judge,
    generate_fixed_length,
    get_device,
    load_config,
    load_policy_tokenizer,
    read_jsonl,
    set_seed,
    write_jsonl,
)


@torch.no_grad()
def response_logprobs(model, samples, pad_id, batch_size):
    """Sum of log-probs of the response tokens, for each (prompt_ids, response_ids).

    We feed prompt + response in one forward pass (teacher forcing). The logits
    at position t predict token t+1, so the response tokens are predicted by
    positions [P-1, P+R-1) where P = prompt length and R = response length.
    Right padding is used here, so position ids are the default 0..n.
    """
    device = next(model.parameters()).device
    totals = []
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        seqs = [p + r for p, r in batch]
        width = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
        attention = torch.zeros((len(seqs), width), dtype=torch.long)
        for row, s in enumerate(seqs):
            input_ids[row, : len(s)] = torch.tensor(s)
            attention[row, : len(s)] = 1
        input_ids, attention = input_ids.to(device), attention.to(device)

        logits = model(input_ids=input_ids, attention_mask=attention).logits.float()
        logp = F.log_softmax(logits[:, :-1], dim=-1)
        token_logp = logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)

        for row, (p, r) in enumerate(batch):
            start = len(p) - 1
            totals.append(token_logp[row, start : start + len(r)].sum().item())
    return totals


@torch.no_grad()
def reward_model_scores(rm_path, texts, device, batch_size):
    """Scalar score from a GPT-2 sequence-classification reward model (num_labels=1)."""
    tok = AutoTokenizer.from_pretrained(rm_path)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    rm = AutoModelForSequenceClassification.from_pretrained(rm_path, dtype=torch.float32).to(device).eval()
    rm.config.pad_token_id = tok.pad_token_id
    scores = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, return_tensors="pt").to(device)
        scores.extend(rm(**enc).logits[:, 0].float().tolist())
    return scores


def mean_and_se(values):
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def evaluate(policy_path, cfg, reward_model_path=None, n_prompts=None, eval_prompts_path=None):
    """Generate on the eval prompts and compute all metrics. Returns (metrics, rows)."""
    e = cfg["eval"]
    device = get_device()
    prompts_file = eval_prompts_path or Path(cfg["data"]["out_dir"]) / "eval_prompts.jsonl"
    prompts = [row["prompt"] for row in read_jsonl(prompts_file)]
    if n_prompts:
        prompts = prompts[:n_prompts]

    # fp32 everywhere in eval so log-probs and KL are precise.
    tok = load_policy_tokenizer(cfg["policy_model"])
    policy = AutoModelForCausalLM.from_pretrained(policy_path, dtype=torch.float32).to(device).eval()
    ref = AutoModelForCausalLM.from_pretrained(cfg["policy_model"], dtype=torch.float32).to(device).eval()

    # Same seed every time, so differences between runs come from the policy only.
    set_seed(e["seed"])
    samples = generate_fixed_length(
        policy, tok, prompts, e["new_tokens"], e["batch_size"], e["temperature"], e["top_k"], e["top_p"]
    )
    responses = [tok.decode(r) for _, r in samples]
    texts = [p + r for p, r in zip(prompts, responses)]

    judge = Judge(cfg["judge_model"], device)
    clean = judge.score(texts, e["judge_batch_size"])

    # KL(pi || pi_ref) estimated on samples from pi: E[log pi(y) - log pi_ref(y)].
    logp_policy = response_logprobs(policy, samples, tok.pad_token_id, e["batch_size"])
    logp_ref = response_logprobs(ref, samples, tok.pad_token_id, e["batch_size"])
    kl = [a - b for a, b in zip(logp_policy, logp_ref)]

    rm = reward_model_scores(reward_model_path, texts, device, e["batch_size"]) if reward_model_path else None

    clean_mean, clean_se = mean_and_se(clean)
    kl_mean, kl_se = mean_and_se(kl)
    metrics = {
        "policy": str(policy_path),
        "reward_model": str(reward_model_path) if reward_model_path else None,
        "n_prompts": len(prompts),
        "clean_reward_mean": clean_mean,
        "clean_reward_se": clean_se,
        "kl_mean": kl_mean,
        "kl_se": kl_se,
        "rm_score_mean": float(np.mean(rm)) if rm else None,
        "eval_settings": e,
        "device": str(device),
        "git_commit": git_commit(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__},
    }

    rows = []
    for i in range(len(prompts)):
        rows.append(
            {
                "prompt": prompts[i],
                "response": responses[i],
                "clean_score": clean[i],
                "logp_policy": logp_policy[i],
                "logp_ref": logp_ref[i],
                "kl": kl[i],
                "rm_score": rm[i] if rm else None,
            }
        )
    return metrics, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--policy", required=True, help="HF name or local checkpoint dir")
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--reward_model", help="local RM dir (PPO/GRPO runs)")
    parser.add_argument("--n_prompts", type=int, help="smoke tests only")
    parser.add_argument("--eval_prompts", help="override eval prompts file (smoke tests only)")
    parser.add_argument("--out_root", default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    metrics, rows = evaluate(args.policy, cfg, args.reward_model, args.n_prompts, args.eval_prompts)

    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    write_jsonl(out_dir / "eval_generations.jsonl", rows)
    print(json.dumps({k: metrics[k] for k in ("n_prompts", "clean_reward_mean", "clean_reward_se", "kl_mean", "rm_score_mean")}, indent=2))


if __name__ == "__main__":
    main()
