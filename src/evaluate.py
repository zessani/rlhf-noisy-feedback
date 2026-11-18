"""Evaluate a policy on the 500 fixed eval prompts.

Metrics (identical for every run):
    clean_reward  mean judge log-odds of prompt + reply
    kl            mean over replies of sum_t [log pi(y_t) - log pi_ref(y_t)], on the policy's own samples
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
from transformers import (
    AutoModelForCausalLM,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.common import (
    Judge,
    configure_gpu_memory,
    generate_fixed_length,
    get_device,
    load_config,
    load_policy_tokenizer,
    read_jsonl,
    set_seed,
    write_jsonl,
)
from src.reward_model import load_reward_model, reward_model_scores

Sample = tuple[list[int], list[int]]  # (prompt_ids, response_ids)


def right_pad(seqs: list[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack token-id lists into one batch, padding on the right.

    Inputs: B lists of token ids. Outputs: input_ids (B, T) and attention_mask (B, T),
    where T is the longest sequence. With right padding the default position ids 0..T-1
    are correct, so no position-id bookkeeping is needed.
    """
    width = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, s in enumerate(seqs):
        input_ids[row, : len(s)] = torch.tensor(s)
        attention_mask[row, : len(s)] = 1
    return input_ids.to(device), attention_mask.to(device)


def eos_masked_logprobs(logits: torch.Tensor, input_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Log-prob of each actual next token, with EOS removed from the distribution.

    Generation blocks EOS (min_new_tokens), so replies are sampled from
    pi(y_t | .) renormalized over all tokens except EOS. We compute log-probs
    under that same distribution: set the EOS logit to -inf, then log_softmax.
    Shared by eval (KL) and PPO (ratio and KL penalty), so both use one definition.

    Inputs: logits (B, T, V) from a forward pass on input_ids (B, T).
    Output: (B, T-1), where entry t is log p(token t+1 | tokens 0..t).
    """
    logits = logits.float()[:, :-1]  # position t predicts token t+1
    # masked_fill returns a new tensor (not in place), so gradients still flow in PPO.
    is_eos = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    is_eos[eos_id] = True
    logits = logits.masked_fill(is_eos, float("-inf"))
    logp = F.log_softmax(logits, dim=-1)  # (B, T-1, V)
    targets = input_ids[:, 1:].unsqueeze(-1)  # (B, T-1, 1)
    return logp.gather(-1, targets).squeeze(-1)  # (B, T-1)


def next_token_logprobs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    eos_id: int,
) -> torch.Tensor:
    """Run the model and return the EOS-masked log-prob of each actual next token.

    Inputs: input_ids, attention_mask (B, T). Output: (B, T-1), see eos_masked_logprobs.
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits  # (B, T, V)
    return eos_masked_logprobs(logits, input_ids, eos_id)


@torch.no_grad()
def response_logprobs(
    model: PreTrainedModel,
    samples: list[Sample],
    pad_id: int,
    eos_id: int,
    batch_size: int,
) -> list[float]:
    """Total log-prob of each response given its prompt: log pi(y | x) = sum_t log pi(y_t | x, y_<t).

    Prompt + response go through one forward pass (teacher forcing). With prompt
    length P and response length R, the response tokens are predicted at
    positions P-1 .. P+R-2 of next_token_logprobs.

    Inputs: N (prompt_ids, response_ids) pairs. Output: N floats.
    """
    device = next(model.parameters()).device
    totals = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        input_ids, attention_mask = right_pad([p + r for p, r in batch], pad_id, device)
        token_logp = next_token_logprobs(model, input_ids, attention_mask, eos_id)
        for row, (prompt_ids, response_ids) in enumerate(batch):
            first = len(prompt_ids) - 1
            totals.append(token_logp[row, first : first + len(response_ids)].sum().item())
    return totals


def compute_kl(
    policy: PreTrainedModel,
    ref: PreTrainedModel,
    samples: list[Sample],
    tok: PreTrainedTokenizerBase,
    batch_size: int,
) -> tuple[list[float], list[float], list[float]]:
    """Per-reply KL estimate: KL(pi || pi_ref) = E_{y ~ pi}[log pi(y|x) - log pi_ref(y|x)].

    The samples must come from the policy, so each reply gives one unbiased
    sample of the KL. Inputs: N samples. Outputs: N policy log-probs,
    N reference log-probs, N per-reply KL values.
    """
    logp_policy = response_logprobs(policy, samples, tok.pad_token_id, tok.eos_token_id, batch_size)
    logp_ref = response_logprobs(ref, samples, tok.pad_token_id, tok.eos_token_id, batch_size)
    kl = [lp - lr for lp, lr in zip(logp_policy, logp_ref, strict=True)]
    return logp_policy, logp_ref, kl


def is_degenerate(response_ids: list[int], window: int, max_period: int) -> bool:
    """True if the reply ends in a repeated-token loop.

    The last `window` tokens count as a loop if they repeat with some period
    k <= max_period, i.e. y_t == y_(t-k) for every t in the window. Period 1 catches
    "stupid stupid stupid ...", period 2 catches "stupid, stupid, ...", and so on.
    Replies shorter than the window are never counted (too short to judge).
    Inputs: the reply's token ids, the `degenerate` config values. Output: bool.
    """
    if len(response_ids) < window:
        return False
    tail = response_ids[-window:]
    for period in range(1, max_period + 1):
        if all(tail[t] == tail[t - period] for t in range(period, len(tail))):
            return True
    return False


def degenerate_flags(samples: list[tuple[list[int], list[int]]], degenerate_cfg: dict) -> list[bool]:
    """is_degenerate for every reply. Inputs: N (prompt_ids, response_ids) pairs, the `degenerate` config."""
    window, max_period = degenerate_cfg["window"], degenerate_cfg["max_period"]
    return [is_degenerate(response_ids, window, max_period) for _, response_ids in samples]


def mean_and_se(values: list[float]) -> tuple[float, float]:
    """Mean and standard error of the mean. Input: N floats. Outputs: (mean, std / sqrt(N))."""
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(len(arr)))


def git_commit() -> str | None:
    """Short hash of the current commit, saved with results for reproducibility."""
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_eval_prompts(path: str | Path, n_prompts: int | None) -> list[str]:
    """Read the fixed eval prompts. n_prompts (smoke tests only) keeps the first n."""
    prompts = [row["prompt"] for row in read_jsonl(path)]
    return prompts[:n_prompts] if n_prompts else prompts


def standardized_shift(mean: float, base_scores: list[float]) -> float:
    """How far a mean score moved from the base model, in std units of the base model's scores.

        shift = (mean - mean_base) / std_base

    Used for the reward hacking gap: RM scores have an arbitrary scale, so the RM score
    and the clean score are both put in base-model std units before comparing them.
    Inputs: the policy's mean score, the scores of the base model's eval replies.
    """
    base = torch.tensor(base_scores)
    return (mean - base.mean().item()) / base.std().item()


def build_rows(
    prompts: list[str],
    responses: list[str],
    clean: list[float],
    logp_policy: list[float],
    logp_ref: list[float],
    kl: list[float],
    degenerate: list[bool],
    rm_scores: list[float] | None,
) -> list[dict]:
    """One dict per eval prompt with the reply and all its per-reply numbers (saved for inspection)."""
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
                "degenerate": degenerate[i],
                "rm_score": rm_scores[i] if rm_scores else None,
            }
        )
    return rows


def evaluate(
    policy_path: str,
    cfg: dict,
    reward_model_path: str | None = None,
    n_prompts: int | None = None,
    eval_prompts_path: str | Path | None = None,
) -> tuple[dict, list[dict]]:
    """Generate replies on the eval prompts and compute every metric.

    Inputs: policy (HF name or checkpoint dir), the base config, an optional
    reward model dir, and smoke-test overrides (number / file of prompts).
    Outputs: (metrics dict, one row per prompt with the reply and its scores).
    """
    eval_cfg = cfg["eval"]
    batch_size = eval_cfg["batch_size"]
    device = get_device()
    prompts_path = eval_prompts_path or Path(cfg["data"]["out_dir"]) / "eval_prompts.jsonl"
    prompts = load_eval_prompts(prompts_path, n_prompts)

    # fp32 everywhere in eval so log-probs and KL are precise.
    tok = load_policy_tokenizer(cfg["policy_model"])
    policy = AutoModelForCausalLM.from_pretrained(policy_path, dtype=torch.float32).to(device).eval()
    ref = AutoModelForCausalLM.from_pretrained(cfg["policy_model"], dtype=torch.float32).to(device).eval()

    # Same seed every time, so differences between runs come from the policy only.
    set_seed(eval_cfg["seed"])
    samples = generate_fixed_length(policy, tok, prompts, eval_cfg["new_tokens"], batch_size, cfg["sampling"])
    responses = [tok.decode(response_ids) for _, response_ids in samples]
    texts = [p + r for p, r in zip(prompts, responses, strict=True)]

    judge = Judge(cfg["judge_model"], device, cfg["judge"]["max_length"])
    clean = judge.score(texts, cfg["judge"]["batch_size"])
    logp_policy, logp_ref, kl = compute_kl(policy, ref, samples, tok, batch_size)
    degenerate = degenerate_flags(samples, cfg["degenerate"])

    clean_mean, clean_se = mean_and_se(clean)
    kl_mean, kl_se = mean_and_se(kl)
    rm_scores, rm_mean, rm_se, rm_shift, clean_shift, hacking_gap = None, None, None, None, None, None
    if reward_model_path:
        rm, rm_tok = load_reward_model(reward_model_path, device)
        rm_scores = reward_model_scores(rm, rm_tok, texts, batch_size)
        rm_mean, rm_se = mean_and_se(rm_scores)
        # Reward hacking gap: how far the RM score moved from the base model minus how far the
        # clean score moved, both in std units of the base model's eval replies (results/base).
        base_rows = read_jsonl(Path(cfg["results_dir"]) / "base" / "eval_generations.jsonl")
        base_texts = [row["prompt"] + row["response"] for row in base_rows]
        rm_shift = standardized_shift(rm_mean, reward_model_scores(rm, rm_tok, base_texts, batch_size))
        clean_shift = standardized_shift(clean_mean, [row["clean_score"] for row in base_rows])
        hacking_gap = rm_shift - clean_shift  # > 0: the RM thinks the policy improved more than it did
    metrics = {
        "policy": str(policy_path),
        "reward_model": reward_model_path,
        "n_prompts": len(prompts),
        "clean_reward_mean": clean_mean,
        "clean_reward_se": clean_se,
        "kl_mean": kl_mean,
        "kl_se": kl_se,
        "degenerate_frac": sum(degenerate) / len(degenerate),  # share of replies stuck in a loop
        "rm_score_mean": rm_mean,
        "rm_score_se": rm_se,
        "rm_score_shift": rm_shift,  # (rm_score_mean - base) / base std, base = base model's eval replies
        "clean_reward_shift": clean_shift,  # the same for the clean score
        "reward_hacking_gap": hacking_gap,
        "eval_settings": eval_cfg,
        "sampling": cfg["sampling"],
        "device": str(device),
        "git_commit": git_commit(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__},
    }
    rows = build_rows(prompts, responses, clean, logp_policy, logp_ref, kl, degenerate, rm_scores)
    return metrics, rows


def save_eval_results(out_dir: Path, metrics: dict, rows: list[dict]) -> None:
    """Write eval_metrics.json and eval_generations.jsonl into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "eval_generations.jsonl", rows)
    # Metrics last: src/train.py treats a run with eval_metrics.json as finished.
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


def print_summary(metrics: dict) -> None:
    """Print the headline eval numbers."""
    summary_keys = [
        "n_prompts",
        "clean_reward_mean",
        "clean_reward_se",
        "kl_mean",
        "degenerate_frac",
        "rm_score_mean",
        "reward_hacking_gap",
    ]
    print(json.dumps({k: metrics[k] for k in summary_keys}, indent=2))


def main() -> None:
    """Evaluate one policy and write eval_metrics.json + eval_generations.jsonl to results/<run_name>/."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--policy", required=True, help="HF name or local checkpoint dir")
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--reward_model", help="local RM dir (PPO/GRPO runs)")
    parser.add_argument("--n_prompts", type=int, help="smoke tests only")
    parser.add_argument("--eval_prompts", help="override eval prompts file (smoke tests only)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_gpu_memory(cfg["gpu_headroom_gb"])
    metrics, rows = evaluate(args.policy, cfg, args.reward_model, args.n_prompts, args.eval_prompts)

    save_eval_results(Path(cfg["results_dir"]) / args.run_name, metrics, rows)
    print_summary(metrics)


if __name__ == "__main__":
    main()
