"""Our minimal GRPO (Shao et al. 2024, DeepSeekMath), built from the same pieces as src/ppo.py.

GRPO is PPO without a value head. Instead of learning V(s) to tell good replies from
bad ones, it samples a group of G replies per prompt and compares each reply with
its own group:

    1. Rollout:   P prompts, G replies each (P * G = 256 replies, as many as PPO).
    2. Reward:    R = standardized score (judge or reward model, standardized as in PPO).
                  No KL term here: the KL is a separate loss term (step 4).
    3. Advantage: A = (R - mean of the group's R) / (std of the group's R + eps),
                  the same number for every token of the reply.
    4. Update:    loss = PPO's clipped policy loss + kl_loss_coef * mean_t k3_t,
                  where k3 estimates the KL from the base model per token
                  (DeepSeekMath eq. 3-4). Same early stopping as PPO, no value loss.

Why the KL is a loss term and not in the reward (results/STATUS.md, decisions 39 and 42):
an earlier version put PPO's per-token KL penalty in R. Dividing by the group std then
rescaled the KL term too, and with a large coefficient the advantage chased the noisy
sampled log-ratio instead of the score. Clean reward fell and KL was not held down.

Differences from our PPO that come with the method (worth saying in the write-up):
    - Each step sees 32 different prompts (8 replies each); PPO sees 256 (1 reply each).
    - The KL to the base model is a loss term with its own coefficient (kl_loss_coef),
      not a penalty in the reward, so its value is not comparable to PPO's kl_coef.
    - The policy loss is a mean over all tokens, like our PPO (the paper averages per reply first).
"""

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
    """One batch of P prompts x G replies, with everything the GRPO update needs.

    B = P * G replies (each prompt's G replies are next to each other), T = longest
    prompt + reply, R = reply length.
    """

    input_ids: torch.Tensor  # (B, T) prompt + reply, right-padded
    attention_mask: torch.Tensor  # (B, T)
    positions: torch.Tensor  # (B, R) where each reply token is predicted
    logp_old: torch.Tensor  # (B, R) log pi_old(y_t | s_t), the policy that sampled the replies
    logp_ref: torch.Tensor  # (B, R) log pi_ref(y_t | s_t), the frozen base model (for the KL loss)
    advantages: torch.Tensor  # (B, R) group-normalized advantage of each reply, repeated over its tokens
    reward_mean: float  # mean raw scorer score, before standardizing (for logging)
    clean_reward_mean: float  # mean judge score (for logging)
    kl_mean: float  # mean KL from the base model, in nats per reply (for logging)
    degenerate_frac: float  # share of replies stuck in a repeated-token loop (for logging)


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """GRPO advantage: each reply's reward compared with the other replies to the same prompt.

        A_i = (R_i - mean_j R_j) / (std_j R_j + eps)      j over the G replies of one prompt

    A reply better than its group's average gets A > 0, a worse one A < 0. The std
    is the sample std (divides by G - 1).
    Input: rewards (P, G). Output: advantages (P, G).
    """
    mean = rewards.mean(dim=1, keepdim=True)  # (P, 1)
    std = rewards.std(dim=1, keepdim=True)  # (P, 1)
    return (rewards - mean) / (std + ADVANTAGE_EPS)


def k3_kl(logp_new: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Per-token estimate of KL(pi_new || pi_ref) on tokens sampled from pi_new (DeepSeekMath eq. 4).

        k3_t = pi_ref / pi_new - log(pi_ref / pi_new) - 1,   with log(pi_ref / pi_new) = logp_ref - logp_new

    It is never negative (x - log x - 1 >= 0), 0 when the two models agree, and its mean
    over the policy's own samples is the KL. Inputs: logp_new, logp_ref (any matching shape).
    Output: k3 per token, same shape.
    """
    log_ratio = logp_ref - logp_new
    # exp() is unbounded if pi_new drops a sampled token far below pi_ref; as in DeepSeekMath there is
    # no clamp, because the 0.2 ratio clip and the max_approx_kl early stop keep pi_new near pi_old.
    return torch.exp(log_ratio) - log_ratio - 1


def policy_logprobs(
    policy: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor,
    eos_id: int,
) -> torch.Tensor:
    """log pi(y_t | s_t) for every reply token, EOS-masked like eval (gradients flow if enabled).

    Inputs: input_ids, attention_mask (B, T); positions (B, R). Output: (B, R).
    """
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
    """Teacher-forced log-probs of the sampled replies under the policy and the base model, in chunks.

    Inputs: input_ids, attention_mask (B, T); positions (B, R). Outputs: logp_old, logp_ref, each (B, R).
    """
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
    """Sample G replies for each of P prompts and compute their group-normalized advantages.

    Inputs: the models, the scorer (judge or RM) and the judge (for logging), P prompts,
    the (mean, std) that standardizes the scorer, the `grpo` config section, the base config.
    Output: a GroupRollout with B = P * G replies.
    """
    device = next(policy.parameters()).device
    group_size = grpo_cfg["group_size"]
    n_tokens = base_cfg["eval"]["new_tokens"]  # same reply length and sampling as eval
    chunk_size = grpo_cfg["rollout_chunk_size"]
    repeated_prompts = [prompt for prompt in prompts for _ in range(group_size)]  # G copies, side by side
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
        clean_scores = scores  # the reward already is the clean score
    else:
        clean_scores = torch.tensor(judge.score(texts, base_cfg["judge"]["batch_size"]), device=device)

    # R = standardized score, one per reply (the KL is a separate loss term in grpo_update).
    norm_mean, norm_std = reward_norm
    rewards = standardize_scores(scores, norm_mean, norm_std).view(len(prompts), group_size)  # (P, G)
    advantages = group_advantages(rewards).view(-1, 1).expand(-1, n_tokens)  # (B, R): same value on every token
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
    """Several epochs of minibatch steps on PPO's clipped policy loss plus the KL loss (no value loss).

        loss = -L_clip + kl_loss_coef * mean_t k3_t      (DeepSeekMath eq. 3)

    Early stopping as in ppo_update: after each epoch, if the mean approx KL to pi_old
    over that epoch exceeds max_approx_kl, the remaining epochs are skipped.
    Inputs: the policy, optimizer, a GroupRollout, the `grpo` config section.
    Output: mean policy_loss, kl_loss (mean k3 per token), clip_fraction and approx_kl over
    all gradient steps, and the number of epochs run.
    """
    batch_size = rollout.input_ids.shape[0]
    minibatch_size = grpo_cfg["minibatch_size"]
    max_approx_kl = grpo_cfg["max_approx_kl"]
    device = rollout.input_ids.device
    totals = {"policy_loss": 0.0, "kl_loss": 0.0, "clip_fraction": 0.0, "approx_kl": 0.0}
    n_updates = 0
    epochs_run = 0
    for _ in range(grpo_cfg["ppo_epochs"]):
        order = torch.randperm(batch_size).to(device)  # reshuffle the replies every epoch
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
            kl_loss = k3_kl(logp_new, rollout.logp_ref[rows]).mean()  # KL from the base model, per token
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
            break  # the policy has moved far enough from pi_old for this rollout
    stats = {name: total / n_updates for name, total in totals.items()}
    stats["epochs_run"] = epochs_run
    return stats


def save_policy(policy: PreTrainedModel, tok: PreTrainedTokenizerBase, out_dir: Path) -> None:
    """Save the policy and tokenizer into out_dir."""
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
    """Train the policy with GRPO against the judge or a reward model and save it to ckpt_dir.

    Same setup as train_ppo: fp32, dropout off, the same scorer, reward standardization
    and collapse stop. No resume: a crashed GRPO run starts over.
    Inputs: configs, the training prompts, where to save, the smoke flag (few
    iterations, no W&B). Output: one log entry per GRPO iteration.
    """
    grpo_cfg = run_cfg["grpo"]
    total_steps = base_cfg["smoke"]["max_steps"] if smoke else grpo_cfg["total_steps"]
    report_to = base_cfg["smoke"]["report_to"] if smoke else base_cfg["report_to"]
    device = get_device()

    tok = load_policy_tokenizer(base_cfg["policy_model"])
    policy = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"], dtype=torch.float32).to(device).eval()
    ref = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"], dtype=torch.float32).to(device).eval()
    ref.requires_grad_(False)  # frozen pi_ref
    judge = Judge(base_cfg["judge_model"], device, base_cfg["judge"]["max_length"])
    scorer = load_scorer(run_cfg, base_cfg, judge, device, smoke)
    optimizer = torch.optim.Adam(policy.parameters(), lr=grpo_cfg["learning_rate"])
    if report_to == "wandb":
        wandb.init(project=base_cfg["wandb_project"], name=run_name, config=run_cfg)

    reward_norm = (0.0, 1.0)  # (mean, std) of the scorer on base replies; (0, 1) = raw scores
    if grpo_cfg["standardize_reward"]:
        set_seed(base_cfg["data"]["seed"])  # the same base replies as the PPO runs
        reward_norm = base_reward_stats(ref, tok, scorer, prompts, grpo_cfg, base_cfg)
        set_seed(run_cfg["seed"])  # back to this run's own random stream
        print(f"Scorer on base replies to the training prompts: mean {reward_norm[0]:.3f}, std {reward_norm[1]:.3f}")

    prompt_rng = random.Random(run_cfg["seed"])  # picks the prompts of each rollout batch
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
    """Send one iteration's numbers to W&B (if a run is open) and print a line every log_every steps."""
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
