import random
from dataclasses import dataclass
from pathlib import Path

import torch
import wandb
from torch import nn
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase

from src.common import Judge, generate_fixed_length, get_device, load_policy_tokenizer, set_seed
from src.evaluate import degenerate_flags, next_token_logprobs, right_pad
from src.ppo import (
    ADVANTAGE_EPS,
    Scorer,
    approx_kl_to_old,
    base_reward_stats,
    has_collapsed,
    load_scorer,
    peak_gpu_memory_gb,
    ppo_policy_loss,
    response_positions,
    standardize_scores,
)


@dataclass
class GroupRollout:
    input_ids: torch.Tensor  # (B, T) right-padded
    attention_mask: torch.Tensor  # (B, T)
    positions: torch.Tensor  # (B, R)
    logp_old: torch.Tensor  # (B, R)
    logp_ref: torch.Tensor  # (B, R)
    advantages: torch.Tensor  # (B, R) the reply's group advantage, repeated over its tokens
    reward_mean: float  # raw scorer score, before standardizing
    clean_reward_mean: float
    kl_mean: float  # nats per reply
    degenerate_frac: float


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """A_i = (R_i - mean R) / (std R + eps) over the G replies of one prompt; sample std (G - 1)."""
    mean = rewards.mean(dim=1, keepdim=True)  # (P, 1)
    std = rewards.std(dim=1, keepdim=True)  # (P, 1)
    return (rewards - mean) / (std + ADVANTAGE_EPS)


def k3_kl(logp_new: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """k3_t = pi_ref/pi_new - log(pi_ref/pi_new) - 1 (DeepSeekMath eq. 4), on pi_new samples."""
    log_ratio = logp_ref - logp_new
    # No clamp on exp(), as in DeepSeekMath: the ratio clip and max_approx_kl keep pi_new near pi_old.
    return torch.exp(log_ratio) - log_ratio - 1


def policy_logprobs(
    policy: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor,
    eos_id: int,
) -> torch.Tensor:
    return next_token_logprobs(policy, input_ids, attention_mask, eos_id).gather(1, positions)


@torch.no_grad()
def rollout_logprobs(
    policy: PreTrainedModel,
    ref: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor,
    eos_id: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    logp_old, logp_ref = [], []
    for start in range(0, input_ids.shape[0], chunk_size):
        rows = slice(start, start + chunk_size)
        logp_old.append(policy_logprobs(policy, input_ids[rows], attention_mask[rows], positions[rows], eos_id))
        logp_ref.append(policy_logprobs(ref, input_ids[rows], attention_mask[rows], positions[rows], eos_id))
    return torch.cat(logp_old), torch.cat(logp_ref)


@torch.no_grad()
def collect_group_rollout(
    policy: PreTrainedModel,
    ref: PreTrainedModel,
    scorer: Scorer,
    judge: Judge,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    reward_norm: tuple[float, float],
    grpo_cfg: dict,
    base_cfg: dict,
) -> GroupRollout:
    device = next(policy.parameters()).device
    group_size = grpo_cfg["group_size"]
    n_tokens = base_cfg["eval"]["new_tokens"]  # same as eval
    chunk_size = grpo_cfg["rollout_chunk_size"]
    repeated_prompts = [prompt for prompt in prompts for _ in range(group_size)]
    samples = generate_fixed_length(
        policy, tok, repeated_prompts, n_tokens=n_tokens, batch_size=chunk_size, sampling_cfg=base_cfg["sampling"]
    )

    input_ids, attention_mask = right_pad([p + r for p, r in samples], tok.pad_token_id, device)
    positions = response_positions([len(p) for p, _ in samples], n_tokens, device)
    logp_old, logp_ref = rollout_logprobs(
        policy, ref, input_ids, attention_mask, positions, tok.eos_token_id, chunk_size
    )

    replies = [tok.decode(response_ids) for _, response_ids in samples]
    texts = [prompt + reply for prompt, reply in zip(repeated_prompts, replies, strict=True)]
    scores = torch.tensor(scorer.score(texts, base_cfg["judge"]["batch_size"]), device=device)  # (B,)
    if scorer is judge:
        clean_scores = scores
    else:
        clean_scores = torch.tensor(judge.score(texts, base_cfg["judge"]["batch_size"]), device=device)

    norm_mean, norm_std = reward_norm
    rewards = standardize_scores(scores, norm_mean, norm_std).view(len(prompts), group_size)  # (P, G)
    advantages = group_advantages(rewards).view(-1, 1).expand(-1, n_tokens)
    return GroupRollout(
        input_ids=input_ids,
        attention_mask=attention_mask,
        positions=positions,
        logp_old=logp_old,
        logp_ref=logp_ref,
        advantages=advantages,
        reward_mean=scores.mean().item(),
        clean_reward_mean=clean_scores.mean().item(),
        kl_mean=(logp_old - logp_ref).sum(dim=1).mean().item(),
        degenerate_frac=sum(degenerate_flags(samples, base_cfg["degenerate"])) / len(samples),
    )


def grpo_update(
    policy: PreTrainedModel,
    optimizer: torch.optim.Optimizer,
    rollout: GroupRollout,
    grpo_cfg: dict,
    eos_id: int,
) -> dict[str, float]:
    batch_size = rollout.input_ids.shape[0]
    minibatch_size = grpo_cfg["minibatch_size"]
    max_approx_kl = grpo_cfg["max_approx_kl"]
    device = rollout.input_ids.device
    totals = {"policy_loss": 0.0, "kl_loss": 0.0, "clip_fraction": 0.0, "approx_kl": 0.0}
    n_updates = 0
    epochs_run = 0
    for _ in range(grpo_cfg["ppo_epochs"]):
        order = torch.randperm(batch_size).to(device)
        epoch_approx_kl = 0.0
        n_epoch_updates = 0
        for start in range(0, batch_size, minibatch_size):
            rows = order[start : start + minibatch_size]
            logp_new = policy_logprobs(
                policy, rollout.input_ids[rows], rollout.attention_mask[rows], rollout.positions[rows], eos_id
            )
            policy_loss, clip_fraction = ppo_policy_loss(
                logp_new, rollout.logp_old[rows], rollout.advantages[rows], grpo_cfg["clip_range"]
            )
            kl_loss = k3_kl(logp_new, rollout.logp_ref[rows]).mean()
            loss = policy_loss + grpo_cfg["kl_loss_coef"] * kl_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), grpo_cfg["max_grad_norm"])
            optimizer.step()

            approx_kl = approx_kl_to_old(logp_new.detach(), rollout.logp_old[rows]).item()
            totals["policy_loss"] += policy_loss.item()
            totals["kl_loss"] += kl_loss.item()
            totals["clip_fraction"] += clip_fraction.item()
            totals["approx_kl"] += approx_kl
            n_updates += 1
            epoch_approx_kl += approx_kl
            n_epoch_updates += 1
        epochs_run += 1
        if max_approx_kl is not None and epoch_approx_kl / n_epoch_updates > max_approx_kl:
            break
    stats = {name: total / n_updates for name, total in totals.items()}
    stats["epochs_run"] = epochs_run
    return stats


def save_policy(policy: PreTrainedModel, tok: PreTrainedTokenizerBase, out_dir: Path) -> None:
    policy.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))


def train_grpo(
    run_cfg: dict,
    base_cfg: dict,
    prompts: list[str],
    ckpt_dir: Path,
    run_name: str,
    smoke: bool,
) -> list[dict]:
    grpo_cfg = run_cfg["grpo"]
    total_steps = base_cfg["smoke"]["max_steps"] if smoke else grpo_cfg["total_steps"]
    report_to = base_cfg["smoke"]["report_to"] if smoke else base_cfg["report_to"]
    device = get_device()

    tok = load_policy_tokenizer(base_cfg["policy_model"])
    policy = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"], dtype=torch.float32).to(device).eval()
    ref = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"], dtype=torch.float32).to(device).eval()
    ref.requires_grad_(False)
    judge = Judge(base_cfg["judge_model"], device, base_cfg["judge"]["max_length"])
    scorer = load_scorer(run_cfg, base_cfg, judge, device, smoke)
    optimizer = torch.optim.Adam(policy.parameters(), lr=grpo_cfg["learning_rate"])
    if report_to == "wandb":
        wandb.init(project=base_cfg["wandb_project"], name=run_name, config=run_cfg)

    reward_norm = (0.0, 1.0)  # (mean, std); (0, 1) = raw scores
    if grpo_cfg["standardize_reward"]:
        set_seed(base_cfg["data"]["seed"])  # same base replies as the PPO runs
        reward_norm = base_reward_stats(ref, tok, scorer, prompts, grpo_cfg, base_cfg)
        set_seed(run_cfg["seed"])
        print(f"Scorer on base replies to the training prompts: mean {reward_norm[0]:.3f}, std {reward_norm[1]:.3f}")

    prompt_rng = random.Random(run_cfg["seed"])
    n_prompts = min(grpo_cfg["prompts_per_step"], len(prompts))
    log_history = []
    for step in range(1, total_steps + 1):
        batch_prompts = prompt_rng.sample(prompts, n_prompts)
        rollout = collect_group_rollout(policy, ref, scorer, judge, tok, batch_prompts, reward_norm, grpo_cfg, base_cfg)
        update_stats = grpo_update(policy, optimizer, rollout, grpo_cfg, tok.eos_token_id)

        peak_allocated_gb, peak_reserved_gb = peak_gpu_memory_gb(device)
        entry = {
            "step": step,
            "reward_mean": rollout.reward_mean,
            "clean_reward_mean": rollout.clean_reward_mean,
            "kl_mean": rollout.kl_mean,
            "degenerate_frac": rollout.degenerate_frac,
            **update_stats,
            "peak_gpu_allocated_gb": peak_allocated_gb,
            "peak_gpu_reserved_gb": peak_reserved_gb,
            "reward_norm_mean": reward_norm[0],
            "reward_norm_std": reward_norm[1],
        }
        log_history.append(entry)
        collapsed = has_collapsed(log_history, grpo_cfg["collapse_window"], grpo_cfg["max_degenerate_frac"])
        if collapsed:
            entry["stopped"] = "collapse"
        log_grpo_step(entry, total_steps, grpo_cfg["log_every"])
        if collapsed:
            print(f"Stopping at step {step}: replies are collapsing into loops (see degenerate_frac).")
            break
        if step % grpo_cfg["save_every"] == 0:
            save_policy(policy, tok, ckpt_dir / f"step_{step:04d}")

    save_policy(policy, tok, ckpt_dir)
    return log_history


def log_grpo_step(entry: dict[str, float], total_steps: int, log_every: int) -> None:
    step = entry["step"]
    if wandb.run is not None:
        wandb.log({f"train/{name}": value for name, value in entry.items()}, step=step)
    if step == 1 or step % log_every == 0 or step == total_steps:
        print(
            f"step {step:4d}  reward {entry['reward_mean']:6.3f}  clean {entry['clean_reward_mean']:6.3f}  "
            f"kl {entry['kl_mean']:6.2f}  degenerate {entry['degenerate_frac']:.3f}  "
            f"policy_loss {entry['policy_loss']:7.4f}  kl_loss {entry['kl_loss']:.4f}  "
            f"clip_frac {entry['clip_fraction']:.3f}  "
            f"approx_kl {entry['approx_kl']:.4f}  epochs {entry['epochs_run']}  "
            f"peak_mem {entry['peak_gpu_allocated_gb']:.2f} / {entry['peak_gpu_reserved_gb']:.2f} GB"
        )
