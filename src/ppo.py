"""Our minimal PPO for text generation (TRL 1.17.1 has no PPO).

Text generation as an RL problem, for a reply of R tokens:
    state  s_t = prompt + the first t reply tokens
    action a_t = reply token y_t, sampled from pi(. | s_t)       t = 0 .. R-1
    the episode ends after token R-1

One PPO iteration:
    1. Rollout: sample one reply per prompt from the current policy.
    2. Reward:  judge log-odds of prompt + reply, paid at the last token, minus a
                KL penalty at every token for moving away from the base model.
    3. GAE:     turn rewards and value estimates into one advantage per token.
    4. Update:  a few epochs of minibatch steps on clipped policy loss + value loss.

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

from src.common import Judge, generate_fixed_length, get_device, load_policy_tokenizer
from src.evaluate import eos_masked_logprobs, next_token_logprobs, right_pad

ADVANTAGE_EPS = 1e-8  # avoids dividing by zero when normalizing advantages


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
    reward_mean: float  # mean judge score of the batch (for logging)
    kl_mean: float  # mean KL from the base model, in nats per reply (for logging)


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


def compute_rewards(
    judge_scores: torch.Tensor,
    logp_policy: torch.Tensor,
    logp_ref: torch.Tensor,
    kl_coef: float,
) -> torch.Tensor:
    """Per-token rewards: a KL penalty at every token, plus the judge score at the last one.

        r_t = -kl_coef * [log pi(y_t | s_t) - log pi_ref(y_t | s_t)]  +  judge_score * 1[t = R-1]

    Summed over t, the bracket is the same KL estimate we report in eval, so the
    total reward of a reply is judge_score - kl_coef * KL.
    Inputs: judge_scores (B,), logp_policy and logp_ref (B, R). Output: rewards (B, R).
    """
    rewards = -kl_coef * (logp_policy - logp_ref)  # (B, R)
    rewards[:, -1] = rewards[:, -1] + judge_scores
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


@torch.no_grad()
def collect_rollout(
    policy: PreTrainedModel,
    value_head: nn.Linear,
    ref: PreTrainedModel,
    judge: Judge,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    ppo_cfg: dict,
    base_cfg: dict,
) -> Rollout:
    """Sample one reply per prompt and compute its rewards, advantages and returns.

    No gradients here: everything in a rollout is a fixed target for the update.
    Inputs: the models, B prompt strings, the `ppo` config section, the base config.
    Output: a Rollout.
    """
    device = next(policy.parameters()).device
    n_tokens = base_cfg["eval"]["new_tokens"]  # same reply length and sampling as eval
    samples = generate_fixed_length(
        policy, tok, prompts, n_tokens=n_tokens, batch_size=len(prompts), sampling_cfg=base_cfg["sampling"]
    )

    # Score the sampled replies with one teacher-forced pass, exactly like eval does.
    input_ids, attention_mask = right_pad([p + r for p, r in samples], tok.pad_token_id, device)
    positions = response_positions([len(p) for p, _ in samples], n_tokens, device)
    eos_id = tok.eos_token_id
    logp_old, values = policy_logprobs_and_values(policy, value_head, input_ids, attention_mask, positions, eos_id)
    logp_ref = next_token_logprobs(ref, input_ids, attention_mask, eos_id).gather(1, positions)  # (B, R)

    # The judge reads prompt + reply as text, exactly like eval does.
    replies = [tok.decode(response_ids) for _, response_ids in samples]
    texts = [prompt + reply for prompt, reply in zip(prompts, replies, strict=True)]
    scores = judge.score(texts, base_cfg["judge"]["batch_size"])
    judge_scores = torch.tensor(scores, device=device)  # (B,)

    rewards = compute_rewards(judge_scores, logp_old, logp_ref, ppo_cfg["kl_coef"])
    advantages, returns = compute_gae(rewards, values, ppo_cfg["gamma"], ppo_cfg["gae_lambda"])
    return Rollout(
        input_ids=input_ids,
        attention_mask=attention_mask,
        positions=positions,
        logp_old=logp_old,
        advantages=normalize_advantages(advantages),
        returns=returns,
        reward_mean=judge_scores.mean().item(),
        kl_mean=(logp_old - logp_ref).sum(dim=1).mean().item(),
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

    Inputs: the models, optimizer, a Rollout, the `ppo` config section.
    Output: mean policy_loss, value_loss and clip_fraction over all gradient steps.
    """
    batch_size = rollout.input_ids.shape[0]
    minibatch_size = ppo_cfg["minibatch_size"]
    device = rollout.input_ids.device
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "clip_fraction": 0.0}
    n_updates = 0
    for _ in range(ppo_cfg["ppo_epochs"]):
        order = torch.randperm(batch_size).to(device)  # reshuffle the replies every epoch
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

            totals["policy_loss"] += policy_loss.item()
            totals["value_loss"] += v_loss.item()
            totals["clip_fraction"] += clip_fraction.item()
            n_updates += 1
    return {name: total / n_updates for name, total in totals.items()}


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


def log_step(entry: dict[str, float], total_steps: int, log_every: int) -> None:
    """Send one iteration's numbers to W&B (if a run is open) and print a line every log_every steps.

    Inputs: the log entry (step, reward_mean, kl_mean, losses, clip_fraction).
    """
    step = entry["step"]
    if wandb.run is not None:
        wandb.log({f"train/{name}": value for name, value in entry.items()}, step=step)
    if step == 1 or step % log_every == 0 or step == total_steps:
        print(
            f"step {step:4d}  reward {entry['reward_mean']:6.3f}  kl {entry['kl_mean']:6.2f}  "
            f"policy_loss {entry['policy_loss']:7.4f}  value_loss {entry['value_loss']:7.4f}  "
            f"clip_frac {entry['clip_fraction']:.3f}"
        )


def train_ppo(
    run_cfg: dict,
    base_cfg: dict,
    prompts: list[str],
    ckpt_dir: Path,
    run_name: str,
    smoke: bool,
) -> list[dict]:
    """Train the policy with PPO against the judge and save it to ckpt_dir.

    Inputs: configs, the training prompts, where to save, and the smoke flag
    (few iterations, no W&B). Output: one log entry per PPO iteration.
    """
    if run_cfg["reward"] != "judge":
        raise NotImplementedError("Only reward: judge works so far; the reward model comes later.")
    ppo_cfg = run_cfg["ppo"]
    total_steps = base_cfg["smoke"]["max_steps"] if smoke else ppo_cfg["total_steps"]
    report_to = base_cfg["smoke"]["report_to"] if smoke else base_cfg["report_to"]
    device = get_device()

    # fp32 and eval mode (dropout off): the rollout and the update must see the same
    # distribution, otherwise the ratio would not start at exactly 1.
    tok = load_policy_tokenizer(base_cfg["policy_model"])
    policy = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"], dtype=torch.float32).to(device).eval()
    ref = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"], dtype=torch.float32).to(device).eval()
    ref.requires_grad_(False)  # frozen pi_ref
    value_head = make_value_head(policy.config.hidden_size).to(device)
    judge = Judge(base_cfg["judge_model"], device, base_cfg["judge"]["max_length"])
    optimizer = make_optimizer(policy, value_head, ppo_cfg)
    if report_to == "wandb":
        wandb.init(project=base_cfg["wandb_project"], name=run_name, config=run_cfg)

    prompt_rng = random.Random(run_cfg["seed"])  # picks the prompts of each rollout batch
    batch_size = min(ppo_cfg["rollout_batch_size"], len(prompts))
    log_history = []
    for step in range(1, total_steps + 1):
        batch_prompts = prompt_rng.sample(prompts, batch_size)
        rollout = collect_rollout(policy, value_head, ref, judge, tok, batch_prompts, ppo_cfg, base_cfg)
        update_stats = ppo_update(policy, value_head, optimizer, rollout, ppo_cfg, tok.eos_token_id)

        entry = {"step": step, "reward_mean": rollout.reward_mean, "kl_mean": rollout.kl_mean, **update_stats}
        log_history.append(entry)
        log_step(entry, total_steps, ppo_cfg["log_every"])

    policy.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    return log_history
