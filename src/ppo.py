import random
from dataclasses import dataclass
from pathlib import Path

import torch
import wandb
from torch import nn
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase

from src.common import GB, Judge, generate_fixed_length, get_device, load_policy_tokenizer, set_seed
from src.evaluate import degenerate_flags, eos_masked_logprobs, next_token_logprobs, right_pad
from src.reward_model import RewardModel, rm_checkpoint_dir

Scorer = Judge | RewardModel  # anything with .score(texts, batch_size) -> list of floats

ADVANTAGE_EPS = 1e-8
TRAIN_STATE_FILE = "train_state.pt"
KL_ERROR_CLIP = 0.2  # Ziegler et al. 2019


@dataclass
class Rollout:
    input_ids: torch.Tensor  # (B, T) right-padded
    attention_mask: torch.Tensor  # (B, T)
    positions: torch.Tensor  # (B, R)
    logp_old: torch.Tensor  # (B, R)
    advantages: torch.Tensor  # (B, R) normalized
    returns: torch.Tensor  # (B, R) value targets
    reward_mean: float  # raw scorer score, before standardizing
    clean_reward_mean: float
    kl_mean: float  # nats per reply
    degenerate_frac: float


def make_value_head(hidden_size: int) -> nn.Linear:
    value_head = nn.Linear(hidden_size, 1)
    nn.init.zeros_(value_head.weight)
    nn.init.zeros_(value_head.bias)
    return value_head


def response_positions(prompt_lens: list[int], n_tokens: int, device: torch.device) -> torch.Tensor:
    first = torch.tensor(prompt_lens, device=device).unsqueeze(1) - 1  # (B, 1)
    return first + torch.arange(n_tokens, device=device).unsqueeze(0)  # (B, R)


def policy_logprobs_and_values(
    policy: PreTrainedModel,
    value_head: nn.Linear,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor,
    eos_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = policy(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    token_logp = eos_masked_logprobs(out.logits, input_ids, eos_id)  # (B, T-1)
    hidden = out.hidden_states[-1].float()  # (B, T, H)
    all_values = value_head(hidden).squeeze(-1)  # (B, T)
    return token_logp.gather(1, positions), all_values.gather(1, positions)


def standardize_scores(scores: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    return (scores - mean) / std


@torch.no_grad()
def base_reward_stats(
    ref: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    scorer: Scorer,
    prompts: list[str],
    rollout_cfg: dict,
    base_cfg: dict,
) -> tuple[float, float]:
    samples = generate_fixed_length(
        ref,
        tok,
        prompts,
        n_tokens=base_cfg["eval"]["new_tokens"],
        batch_size=rollout_cfg["rollout_chunk_size"],
        sampling_cfg=base_cfg["sampling"],
    )
    texts = [prompt + tok.decode(response_ids) for prompt, (_, response_ids) in zip(prompts, samples, strict=True)]
    scores = torch.tensor(scorer.score(texts, base_cfg["judge"]["batch_size"]))
    return scores.mean().item(), scores.std().item()


def compute_rewards(
    scores: torch.Tensor,
    logp_policy: torch.Tensor,
    logp_ref: torch.Tensor,
    kl_coef: float,
) -> torch.Tensor:
    """-kl_coef * (log pi - log pi_ref) per token, plus score at the last reply token t = R-1."""
    rewards = -kl_coef * (logp_policy - logp_ref)  # (B, R)
    rewards[:, -1] = rewards[:, -1] + scores
    return rewards


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """delta_t = r_t + gamma V(s_{t+1}) - V(s_t); A_t = delta_t + gamma lambda A_{t+1}; return_t = A_t + V(s_t).
    Episode ends after the last token, so V(s_R) = A_R = 0."""
    n_steps = rewards.shape[1]
    advantages = torch.zeros_like(rewards)
    next_value = torch.zeros_like(rewards[:, 0])  # V(s_R) = 0
    next_advantage = torch.zeros_like(rewards[:, 0])  # A_R = 0
    for t in reversed(range(n_steps)):
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        advantages[:, t] = delta + gamma * gae_lambda * next_advantage
        next_value = values[:, t]
        next_advantage = advantages[:, t]
    returns = advantages + values
    return advantages, returns


def normalize_advantages(advantages: torch.Tensor) -> torch.Tensor:
    return (advantages - advantages.mean()) / (advantages.std() + ADVANTAGE_EPS)


def ppo_policy_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    clip_range: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """-mean_t min(ratio_t A_t, clip(ratio_t, 1-eps, 1+eps) A_t), ratio_t = exp(logp_new - logp_old)."""
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages
    loss = -torch.min(unclipped, clipped).mean()
    # Diagnostic only.
    clip_fraction = ((ratio - 1).abs() > clip_range).float().mean()
    return loss, clip_fraction


def value_loss(values_new: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """L_V = 0.5 * mean_t (V(s_t) - return_t)^2"""
    return 0.5 * ((values_new - returns) ** 2).mean()


def score_rollout(
    policy: PreTrainedModel,
    value_head: nn.Linear,
    ref: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor,
    eos_id: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logp_old, values, logp_ref = [], [], []
    for start in range(0, input_ids.shape[0], chunk_size):
        rows = slice(start, start + chunk_size)
        logp_chunk, values_chunk = policy_logprobs_and_values(
            policy, value_head, input_ids[rows], attention_mask[rows], positions[rows], eos_id
        )
        ref_chunk = next_token_logprobs(ref, input_ids[rows], attention_mask[rows], eos_id).gather(1, positions[rows])
        logp_old.append(logp_chunk)
        values.append(values_chunk)
        logp_ref.append(ref_chunk)
    return torch.cat(logp_old), torch.cat(values), torch.cat(logp_ref)


def update_kl_coef(kl_coef: float, kl_mean: float, kl_target: float, n_replies: int, kl_horizon: float) -> float:
    error = min(max(kl_mean / kl_target - 1, -KL_ERROR_CLIP), KL_ERROR_CLIP)
    return kl_coef * (1 + error * n_replies / kl_horizon)


def approx_kl_to_old(logp_new: torch.Tensor, logp_old: torch.Tensor) -> torch.Tensor:
    log_ratio = logp_new - logp_old
    return ((torch.exp(log_ratio) - 1) - log_ratio).mean()


@torch.no_grad()
def collect_rollout(
    policy: PreTrainedModel,
    value_head: nn.Linear,
    ref: PreTrainedModel,
    scorer: Scorer,
    judge: Judge,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    kl_coef: float,
    reward_norm: tuple[float, float],
    ppo_cfg: dict,
    base_cfg: dict,
) -> Rollout:
    device = next(policy.parameters()).device
    n_tokens = base_cfg["eval"]["new_tokens"]  # same as eval
    chunk_size = ppo_cfg["rollout_chunk_size"]
    samples = generate_fixed_length(
        policy, tok, prompts, n_tokens=n_tokens, batch_size=chunk_size, sampling_cfg=base_cfg["sampling"]
    )

    input_ids, attention_mask = right_pad([p + r for p, r in samples], tok.pad_token_id, device)
    positions = response_positions([len(p) for p, _ in samples], n_tokens, device)
    logp_old, values, logp_ref = score_rollout(
        policy, value_head, ref, input_ids, attention_mask, positions, tok.eos_token_id, chunk_size
    )

    replies = [tok.decode(response_ids) for _, response_ids in samples]
    texts = [prompt + reply for prompt, reply in zip(prompts, replies, strict=True)]
    scores = torch.tensor(scorer.score(texts, base_cfg["judge"]["batch_size"]), device=device)  # (B,)
    if scorer is judge:
        clean_scores = scores
    else:
        clean_scores = torch.tensor(judge.score(texts, base_cfg["judge"]["batch_size"]), device=device)

    norm_mean, norm_std = reward_norm
    rewards = compute_rewards(standardize_scores(scores, norm_mean, norm_std), logp_old, logp_ref, kl_coef)
    advantages, returns = compute_gae(rewards, values, ppo_cfg["gamma"], ppo_cfg["gae_lambda"])
    return Rollout(
        input_ids=input_ids,
        attention_mask=attention_mask,
        positions=positions,
        logp_old=logp_old,
        advantages=normalize_advantages(advantages),
        returns=returns,
        reward_mean=scores.mean().item(),
        clean_reward_mean=clean_scores.mean().item(),
        kl_mean=(logp_old - logp_ref).sum(dim=1).mean().item(),
        degenerate_frac=sum(degenerate_flags(samples, base_cfg["degenerate"])) / len(samples),
    )


def ppo_update(
    policy: PreTrainedModel,
    value_head: nn.Linear,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    ppo_cfg: dict,
    eos_id: int,
) -> dict[str, float]:
    batch_size = rollout.input_ids.shape[0]
    minibatch_size = ppo_cfg["minibatch_size"]
    max_approx_kl = ppo_cfg["max_approx_kl"]
    device = rollout.input_ids.device
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "clip_fraction": 0.0, "approx_kl": 0.0}
    n_updates = 0
    epochs_run = 0
    for _ in range(ppo_cfg["ppo_epochs"]):
        order = torch.randperm(batch_size).to(device)
        epoch_approx_kl = 0.0
        n_epoch_updates = 0
        for start in range(0, batch_size, minibatch_size):
            rows = order[start : start + minibatch_size]
            input_ids, attention_mask = rollout.input_ids[rows], rollout.attention_mask[rows]
            logp_new, values_new = policy_logprobs_and_values(
                policy, value_head, input_ids, attention_mask, rollout.positions[rows], eos_id
            )
            policy_loss, clip_fraction = ppo_policy_loss(
                logp_new, rollout.logp_old[rows], rollout.advantages[rows], ppo_cfg["clip_range"]
            )
            v_loss = value_loss(values_new, rollout.returns[rows])
            loss = policy_loss + ppo_cfg["vf_coef"] * v_loss

            optimizer.zero_grad()
            loss.backward()
            # Clipped separately so a large value-head gradient cannot shrink the policy's step.
            nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg["max_grad_norm"])
            nn.utils.clip_grad_norm_(value_head.parameters(), ppo_cfg["max_grad_norm"])
            optimizer.step()

            approx_kl = approx_kl_to_old(logp_new.detach(), rollout.logp_old[rows]).item()
            totals["policy_loss"] += policy_loss.item()
            totals["value_loss"] += v_loss.item()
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


def make_optimizer(policy: PreTrainedModel, value_head: nn.Linear, ppo_cfg: dict) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        [
            {"params": policy.parameters(), "lr": ppo_cfg["learning_rate"]},
            {"params": value_head.parameters(), "lr": ppo_cfg["value_learning_rate"]},
        ]
    )


def save_checkpoint(
    policy: PreTrainedModel,
    value_head: nn.Linear,
    tok: PreTrainedTokenizerBase,
    out_dir: Path,
) -> None:
    policy.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    torch.save(value_head.state_dict(), out_dir / "value_head.pt")


def save_train_state(
    step_dir: Path,
    step: int,
    optimizer: torch.optim.Optimizer,
    kl_coef: float,
    reward_norm: tuple[float, float],
    log_history: list[dict],
    prompt_rng: random.Random,
    run_cfg: dict,
) -> None:
    state = {
        "step": step,
        "optimizer": optimizer.state_dict(),
        "kl_coef": kl_coef,
        "reward_norm": reward_norm,
        "log_history": log_history,
        "prompt_rng": prompt_rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "run_cfg": run_cfg,
    }
    # Write then rename, so a crash mid-write leaves no broken train state.
    tmp_path = step_dir / f"{TRAIN_STATE_FILE}.tmp"
    torch.save(state, tmp_path)
    tmp_path.replace(step_dir / TRAIN_STATE_FILE)
    for old_state in step_dir.parent.glob(f"step_*/{TRAIN_STATE_FILE}"):
        if old_state.parent != step_dir:
            old_state.unlink()


def load_scorer(run_cfg: dict, base_cfg: dict, judge: Judge, device: torch.device, smoke: bool) -> Scorer:
    if run_cfg["reward"] == "judge":
        return judge
    rm_dir = rm_checkpoint_dir(run_cfg, base_cfg, smoke)
    if not rm_dir.exists():
        raise FileNotFoundError(f"No reward model in {rm_dir}. Train it first with python -m src.reward_model.")
    return RewardModel(str(rm_dir), device)


def find_resume_checkpoint(ckpt_dir: Path) -> Path | None:
    states = sorted(ckpt_dir.glob(f"step_*/{TRAIN_STATE_FILE}"))
    return states[-1].parent if states else None


def load_train_state(
    step_dir: Path,
    value_head: nn.Linear,
    optimizer: torch.optim.Optimizer,
    prompt_rng: random.Random,
    run_cfg: dict,
) -> tuple[int, float, tuple[float, float], list[dict]]:
    state = torch.load(step_dir / TRAIN_STATE_FILE, map_location="cpu")
    if state["run_cfg"] != run_cfg:
        raise ValueError(f"Config changed since {step_dir} was saved. Rerun with --force to start over.")
    device = next(value_head.parameters()).device
    value_head.load_state_dict(torch.load(step_dir / "value_head.pt", map_location=device))
    optimizer.load_state_dict(state["optimizer"])
    prompt_rng.setstate(state["prompt_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"] + 1, state["kl_coef"], tuple(state["reward_norm"]), state["log_history"]


def peak_gpu_memory_gb(device: torch.device) -> tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    return torch.cuda.max_memory_allocated(device) / GB, torch.cuda.max_memory_reserved(device) / GB


def has_collapsed(log_history: list[dict], window: int, max_degenerate_frac: float | None) -> bool:
    if max_degenerate_frac is None or len(log_history) < window:
        return False
    recent = [entry["degenerate_frac"] for entry in log_history[-window:]]
    return sum(recent) / window > max_degenerate_frac


def log_step(entry: dict[str, float], total_steps: int, log_every: int) -> None:
    step = entry["step"]
    if wandb.run is not None:
        wandb.log({f"train/{name}": value for name, value in entry.items()}, step=step)
    if step == 1 or step % log_every == 0 or step == total_steps:
        print(
            f"step {step:4d}  reward {entry['reward_mean']:6.3f}  clean {entry['clean_reward_mean']:6.3f}  "
            f"kl {entry['kl_mean']:6.2f}  "
            f"kl_coef {entry['kl_coef']:.3f}  degenerate {entry['degenerate_frac']:.3f}  "
            f"policy_loss {entry['policy_loss']:7.4f}  value_loss {entry['value_loss']:7.4f}  "
            f"clip_frac {entry['clip_fraction']:.3f}  approx_kl {entry['approx_kl']:.4f}  "
            f"epochs {entry['epochs_run']}  "
            f"peak_mem {entry['peak_gpu_allocated_gb']:.2f} / {entry['peak_gpu_reserved_gb']:.2f} GB"
        )


def train_ppo(
    run_cfg: dict,
    base_cfg: dict,
    prompts: list[str],
    ckpt_dir: Path,
    run_name: str,
    smoke: bool,
    resume: bool,
) -> list[dict]:
    ppo_cfg = run_cfg["ppo"]
    total_steps = base_cfg["smoke"]["max_steps"] if smoke else ppo_cfg["total_steps"]
    report_to = base_cfg["smoke"]["report_to"] if smoke else base_cfg["report_to"]
    device = get_device()

    # fp32 and eval mode (dropout off): rollout and update must see the same distribution, so the ratio starts at 1.
    resume_dir = find_resume_checkpoint(ckpt_dir) if resume else None
    policy_path = resume_dir or base_cfg["policy_model"]
    tok = load_policy_tokenizer(base_cfg["policy_model"])
    policy = AutoModelForCausalLM.from_pretrained(policy_path, dtype=torch.float32).to(device).eval()
    ref = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"], dtype=torch.float32).to(device).eval()
    ref.requires_grad_(False)
    value_head = make_value_head(policy.config.hidden_size).to(device)
    judge = Judge(base_cfg["judge_model"], device, base_cfg["judge"]["max_length"])
    scorer = load_scorer(run_cfg, base_cfg, judge, device, smoke)
    optimizer = make_optimizer(policy, value_head, ppo_cfg)
    if report_to == "wandb":
        wandb.init(project=base_cfg["wandb_project"], name=run_name, config=run_cfg)

    prompt_rng = random.Random(run_cfg["seed"])
    batch_size = min(ppo_cfg["rollout_batch_size"], len(prompts))
    kl_coef = ppo_cfg["kl_coef"]
    reward_norm = (0.0, 1.0)  # (mean, std); (0, 1) = raw scores
    log_history = []
    first_step = 1
    if resume_dir is not None:
        first_step, kl_coef, reward_norm, log_history = load_train_state(
            resume_dir, value_head, optimizer, prompt_rng, run_cfg
        )
        print(f"Resuming from {resume_dir}: continuing at step {first_step}")
    elif ppo_cfg["standardize_reward"]:
        set_seed(base_cfg["data"]["seed"])  # same base replies for every run
        reward_norm = base_reward_stats(ref, tok, scorer, prompts, ppo_cfg, base_cfg)
        set_seed(run_cfg["seed"])
        print(f"Scorer on base replies to the training prompts: mean {reward_norm[0]:.3f}, std {reward_norm[1]:.3f}")
        if ppo_cfg.get("fixed_reward_std") is not None:
            reward_norm = (reward_norm[0], ppo_cfg["fixed_reward_std"])
    for step in range(first_step, total_steps + 1):
        batch_prompts = prompt_rng.sample(prompts, batch_size)
        rollout = collect_rollout(
            policy, value_head, ref, scorer, judge, tok, batch_prompts, kl_coef, reward_norm, ppo_cfg, base_cfg
        )
        update_stats = ppo_update(policy, value_head, optimizer, rollout, ppo_cfg, tok.eos_token_id)

        peak_allocated_gb, peak_reserved_gb = peak_gpu_memory_gb(device)
        entry = {
            "step": step,
            "reward_mean": rollout.reward_mean,
            "clean_reward_mean": rollout.clean_reward_mean,
            "kl_mean": rollout.kl_mean,
            "kl_coef": kl_coef,
            "degenerate_frac": rollout.degenerate_frac,
            **update_stats,
            "peak_gpu_allocated_gb": peak_allocated_gb,
            "peak_gpu_reserved_gb": peak_reserved_gb,
            "reward_norm_mean": reward_norm[0],
            "reward_norm_std": reward_norm[1],
        }
        log_history.append(entry)
        collapsed = has_collapsed(log_history, ppo_cfg["collapse_window"], ppo_cfg["max_degenerate_frac"])
        if collapsed:
            entry["stopped"] = "collapse"
        log_step(entry, total_steps, ppo_cfg["log_every"])
        if collapsed:
            print(f"Stopping at step {step}: replies are collapsing into loops (see degenerate_frac).")
            break

        if ppo_cfg["kl_target"] is not None:
            kl_coef = update_kl_coef(kl_coef, rollout.kl_mean, ppo_cfg["kl_target"], batch_size, ppo_cfg["kl_horizon"])
        if step % ppo_cfg["save_every"] == 0:
            step_dir = ckpt_dir / f"step_{step:04d}"
            save_checkpoint(policy, value_head, tok, step_dir)
            save_train_state(step_dir, step, optimizer, kl_coef, reward_norm, log_history, prompt_rng, run_cfg)

    save_checkpoint(policy, value_head, tok, ckpt_dir)
    return log_history
