"""Our minimal PPO for text generation (TRL 1.17.1 has no PPO).

Text generation as an RL problem, for a reply of R tokens:
    state  s_t = prompt + the first t reply tokens
    action a_t = reply token y_t, sampled from pi(. | s_t)       t = 0 .. R-1
    the episode ends after token R-1

One PPO iteration:
    1. Rollout: sample one reply per prompt from the current policy.
    2. Reward:  the scorer's score of prompt + reply (standardized, see below), paid
                at the last token, minus a KL penalty at every token for moving away
                from the base model. The scorer is the judge itself (reward: judge,
                the upper-bound run) or a reward model trained on the run's noisy
                pairs (reward: rm).
    3. GAE:     turn rewards and value estimates into one advantage per token.
    4. Update:  a few epochs of minibatch steps on clipped policy loss + value loss.

Standardized reward (standardize_reward): before training, the base model answers
every training prompt once, and the scorer's scores on those replies give a mean
and std. The reward is then (score - mean) / std, so 1 unit of reward = 1 std of
base-reply scores whatever the scorer (judge or reward model). That way kl_coef
means the same trade-off for both. Diagnostic only (configs/diagnostics/): a number in
fixed_reward_std replaces the scorer's own std, so every reward model is divided by the
same scale (the 0% RM's std). A noisier RM, whose scores bunch together, then gives a
weaker reward instead of being stretched back to unit std.

Two optional stabilizers, both off unless set in configs/ppo.yaml:
    - adaptive KL coefficient (kl_target): after each iteration, raise or lower
      kl_coef to hold the KL from the base model near a target.
    - early stopping (max_approx_kl): skip the remaining update epochs once the
      policy has moved too far from the one that sampled the rollout.

The policy and the value head share the GPT-2 trunk: the value head is one extra
linear layer that reads the same hidden states as the LM head.
"""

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

ADVANTAGE_EPS = 1e-8  # avoids dividing by zero when normalizing advantages
TRAIN_STATE_FILE = "train_state.pt"  # in the newest step_XXXX checkpoint: what a resumed run needs
KL_ERROR_CLIP = 0.2  # adaptive KL: the proportional error is clipped to [-0.2, 0.2] (Ziegler et al. 2019)


@dataclass
class Rollout:
    """One batch of sampled replies with everything the PPO update needs.

    B = replies in the batch, T = longest prompt + reply, R = reply length.
    """

    input_ids: torch.Tensor  # (B, T) prompt + reply, right-padded
    attention_mask: torch.Tensor  # (B, T)
    positions: torch.Tensor  # (B, R) where each reply token is predicted, see response_positions
    logp_old: torch.Tensor  # (B, R) log pi_old(y_t | s_t), the policy that sampled the replies
    advantages: torch.Tensor  # (B, R) normalized GAE advantages
    returns: torch.Tensor  # (B, R) value targets
    reward_mean: float  # mean raw scorer score of the batch, before standardizing (for logging)
    clean_reward_mean: float  # mean judge score of the batch (= reward_mean when the judge is the scorer)
    kl_mean: float  # mean KL from the base model, in nats per reply (for logging)
    degenerate_frac: float  # share of replies stuck in a repeated-token loop (for logging)


def make_value_head(hidden_size: int) -> nn.Linear:
    """The value head: one linear layer from a hidden state to a scalar V(s_t).

    It starts at zero, so the first value estimates are exactly 0 for every state.
    Input: the trunk's hidden size. Output: the layer.
    """
    value_head = nn.Linear(hidden_size, 1)
    nn.init.zeros_(value_head.weight)
    nn.init.zeros_(value_head.bias)
    return value_head


def response_positions(prompt_lens: list[int], n_tokens: int, device: torch.device) -> torch.Tensor:
    """Positions in the sequence where each reply token is predicted.

    With a prompt of P tokens, reply token t sits at index P + t, and it is
    predicted from the hidden state at index P - 1 + t (the last token of s_t).
    Inputs: B prompt lengths, reply length R. Output: (B, R) long tensor.
    """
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
    """One forward pass giving log pi(y_t | s_t) and V(s_t) for every reply token.

    Inputs: input_ids, attention_mask (B, T); positions (B, R).
    Outputs: logp (B, R) and values (B, R).
    """
    out = policy(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    token_logp = eos_masked_logprobs(out.logits, input_ids, eos_id)  # (B, T-1)
    hidden = out.hidden_states[-1].float()  # (B, T, H): the trunk's final hidden states
    all_values = value_head(hidden).squeeze(-1)  # (B, T)
    return token_logp.gather(1, positions), all_values.gather(1, positions)


def standardize_scores(scores: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """Express scores in std units of the base model's scores: (score - mean) / std.

    Inputs: scores (any shape), the mean and std of the scorer on base-model replies.
    Output: standardized scores, same shape.
    """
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
    """Mean and std of the scorer's scores on one base-model reply per training prompt.

    Replies use the rollout settings (eval reply length and sampling). The caller
    seeds the RNG beforehand. The scorer is the judge or a reward model.
    Inputs: the base model, tokenizer, scorer, N prompts, the `ppo` or `grpo` config
    section (for rollout_chunk_size), the base config. Output: (mean, std) over the N scores.
    """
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
    """Per-token rewards: a KL penalty at every token, plus the reply's score at the last one.

        r_t = -kl_coef * [log pi(y_t | s_t) - log pi_ref(y_t | s_t)]  +  score * 1[t = R-1]

    Summed over t, the bracket is the same KL estimate we report in eval, so the
    total reward of a reply is score - kl_coef * KL.
    Inputs: scores (B,) (standardized judge or RM scores), logp_policy and logp_ref (B, R).
    Output: rewards (B, R).
    """
    rewards = -kl_coef * (logp_policy - logp_ref)  # (B, R)
    rewards[:, -1] = rewards[:, -1] + scores
    return rewards


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation (Schulman et al. 2016), computed backwards in time.

        delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)          (TD error)
        A_t     = delta_t + gamma * lambda * A_{t+1}         (GAE)
        return_t = A_t + V(s_t)                              (target for the value head)

    After the last token the episode is over, so V(s_R) = 0 and A_R = 0.
    Inputs: rewards and values (B, R). Outputs: advantages and returns (B, R).
    """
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
    """Shift and scale advantages to mean 0, std 1 over the whole batch.

    This keeps the size of the policy gradient steady whatever the reward scale is.
    Input and output: (B, R).
    """
    return (advantages - advantages.mean()) / (advantages.std() + ADVANTAGE_EPS)


def ppo_policy_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    clip_range: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PPO clipped surrogate loss (Schulman et al. 2017, eq. 7), negated so we minimize it.

        ratio_t = pi_new(y_t | s_t) / pi_old(y_t | s_t) = exp(logp_new - logp_old)
        L_clip  = mean_t min( ratio_t * A_t,  clip(ratio_t, 1 - eps, 1 + eps) * A_t )

    Taking the min means the policy gets no extra credit for moving the ratio
    outside [1 - eps, 1 + eps] in the direction the advantage favors.
    Inputs: logp_new, logp_old, advantages (any matching shape). Outputs: the scalar
    loss -L_clip, and the fraction of tokens whose ratio is outside the clip range.
    """
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages
    loss = -torch.min(unclipped, clipped).mean()
    # Diagnostic only: how often |ratio - 1| > eps, i.e. how far the policy moved from pi_old.
    clip_fraction = ((ratio - 1).abs() > clip_range).float().mean()
    return loss, clip_fraction


def value_loss(values_new: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """Squared error between the value head and the GAE returns.

        L_V = 0.5 * mean_t (V(s_t) - return_t)^2

    Inputs: values_new and returns (any matching shape). Output: scalar loss.
    """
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
    """Teacher-forced pass over the sampled replies, chunk_size replies at a time.

    Chunking only limits memory (the logits of a whole large rollout do not fit on
    the GPU at once); each reply's numbers are the same as in one big pass.
    Inputs: input_ids, attention_mask (B, T); positions (B, R).
    Outputs: logp_old, values, logp_ref, each (B, R).
    """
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
    """Adaptive KL controller (Ziegler et al. 2019; same rule as TRL 0.11's AdaptiveKLController).

        error    = clip(KL / KL_target - 1, -0.2, 0.2)          (proportional error)
        kl_coef <- kl_coef * (1 + error * n_replies / horizon)

    KL above the target raises the penalty, KL below lowers it. The clip bounds
    the change: over `horizon` replies, kl_coef moves by at most a factor of ~e^0.2.
    Inputs: current coefficient, the rollout's mean KL (nats per reply), the target,
    replies in the rollout, the horizon (in replies). Output: the new coefficient.
    """
    error = min(max(kl_mean / kl_target - 1, -KL_ERROR_CLIP), KL_ERROR_CLIP)
    return kl_coef * (1 + error * n_replies / kl_horizon)


def approx_kl_to_old(logp_new: torch.Tensor, logp_old: torch.Tensor) -> torch.Tensor:
    """Estimate of KL(pi_old || pi_new) per token: how far the update has moved the policy.

    The k3 estimator (http://joschu.net/blog/kl-approx.html), for tokens sampled from pi_old:
        log_ratio = log pi_new(y_t | s_t) - log pi_old(y_t | s_t),   ratio = exp(log_ratio)
        k3        = (ratio - 1) - log_ratio                          (always >= 0)
    Inputs: logp_new, logp_old (any matching shape). Output: scalar mean over tokens.
    """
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
    """Sample one reply per prompt and compute its rewards, advantages and returns.

    No gradients here: everything in a rollout is a fixed target for the update.
    Inputs: the models, the scorer that gives the reward (judge or RM), the judge (to
    log the clean reward), B prompt strings, the current KL coefficient, the (mean, std)
    used to standardize the scorer's scores ((0, 1) = raw scores), the `ppo` config
    section, the base config. Output: a Rollout.
    """
    device = next(policy.parameters()).device
    n_tokens = base_cfg["eval"]["new_tokens"]  # same reply length and sampling as eval
    chunk_size = ppo_cfg["rollout_chunk_size"]  # generate and score this many replies at a time
    samples = generate_fixed_length(
        policy, tok, prompts, n_tokens=n_tokens, batch_size=chunk_size, sampling_cfg=base_cfg["sampling"]
    )

    # Score the sampled replies with teacher-forced passes, exactly like eval does.
    input_ids, attention_mask = right_pad([p + r for p, r in samples], tok.pad_token_id, device)
    positions = response_positions([len(p) for p, _ in samples], n_tokens, device)
    logp_old, values, logp_ref = score_rollout(
        policy, value_head, ref, input_ids, attention_mask, positions, tok.eos_token_id, chunk_size
    )

    # The scorer (and the judge) read prompt + reply as text, exactly like eval does.
    replies = [tok.decode(response_ids) for _, response_ids in samples]
    texts = [prompt + reply for prompt, reply in zip(prompts, replies, strict=True)]
    scores = torch.tensor(scorer.score(texts, base_cfg["judge"]["batch_size"]), device=device)  # (B,)
    if scorer is judge:
        clean_scores = scores  # the reward already is the clean score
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
    """Several epochs of minibatch gradient steps on one rollout batch.

        total loss = -L_clip + vf_coef * L_V

    Early stopping (if max_approx_kl is set, as in TRL 0.11 and Spinning Up): after
    each epoch, if the mean approx KL to pi_old over that epoch exceeds the limit,
    the remaining epochs are skipped.
    Inputs: the models, optimizer, a Rollout, the `ppo` config section.
    Output: mean policy_loss, value_loss, clip_fraction and approx_kl over all
    gradient steps, and the number of epochs run.
    """
    batch_size = rollout.input_ids.shape[0]
    minibatch_size = ppo_cfg["minibatch_size"]
    max_approx_kl = ppo_cfg["max_approx_kl"]
    device = rollout.input_ids.device
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "clip_fraction": 0.0, "approx_kl": 0.0}
    n_updates = 0
    epochs_run = 0
    for _ in range(ppo_cfg["ppo_epochs"]):
        order = torch.randperm(batch_size).to(device)  # reshuffle the replies every epoch
        epoch_approx_kl = 0.0
        n_epoch_updates = 0
        for start in range(0, batch_size, minibatch_size):
            rows = order[start : start + minibatch_size]
            # Re-score the same replies with the current weights (gradients on).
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
            # Clip the two parts separately, so a large value-head gradient cannot shrink the policy's step.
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
            break  # the policy has moved far enough from pi_old for this rollout
    stats = {name: total / n_updates for name, total in totals.items()}
    stats["epochs_run"] = epochs_run
    return stats


def make_optimizer(policy: PreTrainedModel, value_head: nn.Linear, ppo_cfg: dict) -> torch.optim.Optimizer:
    """Adam with two learning rates: a small one for GPT-2, a larger one for the new value head.

    Inputs: the models and the `ppo` config section. Output: the optimizer.
    """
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
    """Save the policy, tokenizer and value head (value_head.pt) into out_dir."""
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
    """Save everything besides the weights that resuming after `step` needs, into step_dir.

    That is the optimizer (Adam moments), the KL coefficient, the reward standardization
    (mean, std), the log so far, and the
    random-number states (which prompts come next, and the sampling of replies), so a
    resumed run continues as if it had never stopped. Adam's state is ~1 GB, so only the
    newest checkpoint keeps a train state: older ones are deleted here.
    """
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
    # Write to a temporary name, then rename: a crash mid-write cannot leave a broken train state behind.
    tmp_path = step_dir / f"{TRAIN_STATE_FILE}.tmp"
    torch.save(state, tmp_path)
    tmp_path.replace(step_dir / TRAIN_STATE_FILE)
    for old_state in step_dir.parent.glob(f"step_*/{TRAIN_STATE_FILE}"):
        if old_state.parent != step_dir:
            old_state.unlink()


def load_scorer(run_cfg: dict, base_cfg: dict, judge: Judge, device: torch.device, smoke: bool) -> Scorer:
    """The scorer that gives the reward: the judge itself (reward: judge), or the RM trained on
    this run's noisy pairs (reward: rm, from checkpoints/rm_<noise>_<rate>_s<seed>).
    """
    if run_cfg["reward"] == "judge":
        return judge
    rm_dir = rm_checkpoint_dir(run_cfg, base_cfg, smoke)
    if not rm_dir.exists():
        raise FileNotFoundError(f"No reward model in {rm_dir}. Train it first with python -m src.reward_model.")
    return RewardModel(str(rm_dir), device)


def find_resume_checkpoint(ckpt_dir: Path) -> Path | None:
    """The newest step_XXXX checkpoint in ckpt_dir that has a train state, or None if there is none."""
    states = sorted(ckpt_dir.glob(f"step_*/{TRAIN_STATE_FILE}"))  # zero-padded names sort by step
    return states[-1].parent if states else None


def load_train_state(
    step_dir: Path,
    value_head: nn.Linear,
    optimizer: torch.optim.Optimizer,
    prompt_rng: random.Random,
    run_cfg: dict,
) -> tuple[int, float, tuple[float, float], list[dict]]:
    """Restore a run saved by save_checkpoint + save_train_state (the policy weights are loaded by the caller).

    Refuses to resume if the run config changed since the checkpoint was written.
    Inputs: the checkpoint folder, the freshly built value head, optimizer and prompt RNG
    (restored in place), the current run config.
    Outputs: (the next step to run, the KL coefficient, the reward (mean, std), the log so far).
    """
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
    """Peak GPU memory so far in this run, in GB: (allocated by tensors, reserved by PyTorch's cache).

    Reserved is what counts against the cap set by configure_gpu_memory (and what
    spills to system RAM without it). Both are 0 when not on CUDA.
    """
    if device.type != "cuda":
        return 0.0, 0.0
    return torch.cuda.max_memory_allocated(device) / GB, torch.cuda.max_memory_reserved(device) / GB


def has_collapsed(log_history: list[dict], window: int, max_degenerate_frac: float | None) -> bool:
    """True if the replies are collapsing into loops: the mean share of degenerate
    rollout replies over the last `window` iterations is above max_degenerate_frac.

    Inputs: the log so far (one entry per iteration), the window, the limit (None = never).
    """
    if max_degenerate_frac is None or len(log_history) < window:
        return False
    recent = [entry["degenerate_frac"] for entry in log_history[-window:]]
    return sum(recent) / window > max_degenerate_frac


def log_step(entry: dict[str, float], total_steps: int, log_every: int) -> None:
    """Send one iteration's numbers to W&B (if a run is open) and print a line every log_every steps.

    Inputs: the log entry (step, reward_mean, kl_mean, kl_coef, degenerate_frac, losses, clip_fraction, ...).
    """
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
    """Train the policy with PPO against the judge or a reward model (run_cfg["reward"]) and save it to ckpt_dir.

    Training stops early if the replies collapse into loops (has_collapsed); the last
    log entry then has "stopped": "collapse".
    If resume is True and ckpt_dir has a checkpoint with a train state (from a run
    that crashed or was stopped), training continues from there.
    Inputs: configs, the training prompts, where to save, the smoke flag (few
    iterations, no W&B), the resume flag. Output: one log entry per PPO iteration.
    """
    ppo_cfg = run_cfg["ppo"]
    total_steps = base_cfg["smoke"]["max_steps"] if smoke else ppo_cfg["total_steps"]
    report_to = base_cfg["smoke"]["report_to"] if smoke else base_cfg["report_to"]
    device = get_device()

    # fp32 and eval mode (dropout off): the rollout and the update must see the same
    # distribution, otherwise the ratio would not start at exactly 1.
    resume_dir = find_resume_checkpoint(ckpt_dir) if resume else None
    policy_path = resume_dir or base_cfg["policy_model"]
    tok = load_policy_tokenizer(base_cfg["policy_model"])
    policy = AutoModelForCausalLM.from_pretrained(policy_path, dtype=torch.float32).to(device).eval()
    ref = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"], dtype=torch.float32).to(device).eval()
    ref.requires_grad_(False)  # frozen pi_ref
    value_head = make_value_head(policy.config.hidden_size).to(device)
    judge = Judge(base_cfg["judge_model"], device, base_cfg["judge"]["max_length"])
    scorer = load_scorer(run_cfg, base_cfg, judge, device, smoke)
    optimizer = make_optimizer(policy, value_head, ppo_cfg)
    if report_to == "wandb":
        wandb.init(project=base_cfg["wandb_project"], name=run_name, config=run_cfg)

    prompt_rng = random.Random(run_cfg["seed"])  # picks the prompts of each rollout batch
    batch_size = min(ppo_cfg["rollout_batch_size"], len(prompts))
    kl_coef = ppo_cfg["kl_coef"]  # fixed, unless kl_target turns on the adaptive controller
    reward_norm = (0.0, 1.0)  # (mean, std) of the scorer on base replies; (0, 1) = raw scores
    log_history = []
    first_step = 1
    if resume_dir is not None:
        first_step, kl_coef, reward_norm, log_history = load_train_state(
            resume_dir, value_head, optimizer, prompt_rng, run_cfg
        )
        print(f"Resuming from {resume_dir}: continuing at step {first_step}")
    elif ppo_cfg["standardize_reward"]:
        set_seed(base_cfg["data"]["seed"])  # the same base replies for every run, whatever its seed
        reward_norm = base_reward_stats(ref, tok, scorer, prompts, ppo_cfg, base_cfg)
        set_seed(run_cfg["seed"])  # back to this run's own random stream
        print(f"Scorer on base replies to the training prompts: mean {reward_norm[0]:.3f}, std {reward_norm[1]:.3f}")
        if ppo_cfg.get("fixed_reward_std") is not None:  # diagnostic configs only; the main configs omit it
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
            "kl_coef": kl_coef,  # the coefficient used for this rollout's rewards
            "degenerate_frac": rollout.degenerate_frac,
            **update_stats,
            "peak_gpu_allocated_gb": peak_allocated_gb,
            "peak_gpu_reserved_gb": peak_reserved_gb,  # must stay under the cap printed at start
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
