"""Unit tests for the GRPO pieces in src/grpo.py, on tiny inputs worked out by hand."""

import math

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from src.evaluate import right_pad
from src.grpo import GroupRollout, group_advantages, grpo_update, k3_kl, policy_logprobs
from src.ppo import make_value_head, policy_logprobs_and_values, response_positions

CPU = torch.device("cpu")


def test_group_advantages_hand_checked():
    # Group 1: rewards 1, 2, 3 -> mean 2, sample std 1 -> advantages -1, 0, 1.
    # Group 2: rewards 10, 10, 13 -> mean 11, sample std sqrt(3) -> (-1, -1, 2) / sqrt(3).
    rewards = torch.tensor([[1.0, 2.0, 3.0], [10.0, 10.0, 13.0]])
    s3 = 3**0.5
    expected = torch.tensor([[-1.0, 0.0, 1.0], [-1 / s3, -1 / s3, 2 / s3]])
    assert torch.allclose(group_advantages(rewards), expected, atol=1e-6)


def test_group_advantages_only_compare_within_a_group():
    # Adding a constant to one prompt's rewards (an easy prompt) must not change any advantage.
    rewards = torch.tensor([[1.0, 2.0, 4.0], [0.0, 5.0, 1.0]])
    shifted = rewards + torch.tensor([[100.0], [0.0]])
    assert torch.allclose(group_advantages(rewards), group_advantages(shifted), atol=1e-5)


def test_group_advantages_equal_rewards_give_zero():
    # Every reply equally good: nothing to learn from this prompt (no division by zero).
    assert torch.equal(group_advantages(torch.full((1, 4), 2.5)), torch.zeros(1, 4))


def test_k3_kl_hand_checked():
    # Same log-prob: 0. log(pi_ref / pi_new) = log 2: 2 - log 2 - 1 = 0.3069.
    # log(pi_ref / pi_new) = -log 2: 0.5 + log 2 - 1 = 0.1931.
    logp_new = torch.tensor([-1.0, -1.0, -1.0])
    logp_ref = torch.tensor([-1.0, -1.0 + math.log(2), -1.0 - math.log(2)])
    expected = torch.tensor([0.0, 1 - math.log(2), math.log(2) - 0.5])
    assert torch.allclose(k3_kl(logp_new, logp_ref), expected, atol=1e-6)


def test_k3_kl_mean_estimates_the_kl():
    # Sampling from pi_new, the mean of k3 is KL(pi_new || pi_ref). Two-outcome check with exact expectation.
    p_new = torch.tensor([0.8, 0.2])
    p_ref = torch.tensor([0.5, 0.5])
    exact_kl = (p_new * (p_new / p_ref).log()).sum()
    expected_k3 = (p_new * k3_kl(p_new.log(), p_ref.log())).sum()
    assert expected_k3.item() == pytest.approx(exact_kl.item(), abs=1e-6)


def tiny_policy(eos_id: int) -> GPT2LMHeadModel:
    """A tiny random GPT-2 on CPU, in eval mode like the real runs."""
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=20, n_positions=16, n_embd=8, n_layer=2, n_head=2, eos_token_id=eos_id)
    return GPT2LMHeadModel(config).eval()


def test_policy_logprobs_match_ppo():
    # GRPO's log-probs (no value head) must be exactly PPO's, so the two methods share one loss.
    eos_id = 0
    policy = tiny_policy(eos_id)
    samples = [([3, 4], [5, 6, 7]), ([1], [9, 8, 7])]
    input_ids, attention_mask = right_pad([p + r for p, r in samples], eos_id, CPU)
    positions = response_positions([len(p) for p, _ in samples], n_tokens=3, device=CPU)
    with torch.no_grad():
        grpo_logp = policy_logprobs(policy, input_ids, attention_mask, positions, eos_id)
        ppo_logp, _ = policy_logprobs_and_values(
            policy, make_value_head(8), input_ids, attention_mask, positions, eos_id
        )
    assert torch.allclose(grpo_logp, ppo_logp)


@pytest.mark.parametrize(("max_approx_kl", "expected_epochs"), [(None, 3), (0.0, 1)])
def test_grpo_update_raises_good_replies_and_stops_early(max_approx_kl, expected_epochs):
    eos_id = 0
    policy = tiny_policy(eos_id)
    samples = [([3, 4], [5, 6, 7]), ([1, 2], [9, 8, 7])]
    input_ids, attention_mask = right_pad([p + r for p, r in samples], eos_id, CPU)
    positions = response_positions([len(p) for p, _ in samples], n_tokens=3, device=CPU)
    with torch.no_grad():
        logp_old = policy_logprobs(policy, input_ids, attention_mask, positions, eos_id)
    advantages = torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])  # reply 0 good, reply 1 bad
    rollout = GroupRollout(
        input_ids=input_ids,
        attention_mask=attention_mask,
        positions=positions,
        logp_old=logp_old,
        logp_ref=logp_old,  # base model = current policy: the KL loss starts at 0
        advantages=advantages,
        reward_mean=0.0,
        clean_reward_mean=0.0,
        kl_mean=0.0,
        degenerate_frac=0.0,
    )
    cfg = {"minibatch_size": 1, "ppo_epochs": 3, "clip_range": 0.2, "max_grad_norm": 1.0, "kl_loss_coef": 0.1}
    cfg["max_approx_kl"] = max_approx_kl
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)

    stats = grpo_update(policy, optimizer, rollout, cfg, eos_id)

    assert stats["epochs_run"] == expected_epochs
    with torch.no_grad():
        logp_new = policy_logprobs(policy, input_ids, attention_mask, positions, eos_id)
    assert logp_new[0].sum() > logp_old[0].sum()  # the good reply became more likely
    assert logp_new[1].sum() < logp_old[1].sum()  # the bad reply less likely
