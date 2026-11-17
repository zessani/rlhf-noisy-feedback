"""Unit tests for the PPO math in src/ppo.py, on tiny inputs worked out by hand."""

import math

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from src.evaluate import response_logprobs, right_pad
from src.ppo import (
    compute_gae,
    compute_rewards,
    make_value_head,
    normalize_advantages,
    policy_logprobs_and_values,
    ppo_policy_loss,
    response_positions,
    value_loss,
)

CPU = torch.device("cpu")


def test_response_positions():
    # Prompt of 2 tokens: reply tokens sit at 2, 3, 4 and are predicted from 1, 2, 3.
    positions = response_positions([2, 4], n_tokens=3, device=CPU)
    assert positions.tolist() == [[1, 2, 3], [3, 4, 5]]


def test_compute_rewards_kl_penalty_everywhere_judge_score_at_end():
    judge_scores = torch.tensor([2.0])
    logp_policy = torch.tensor([[-1.0, -2.0, -3.0]])
    logp_ref = torch.tensor([[-1.5, -2.0, -2.0]])
    # log-ratio per token: 0.5, 0.0, -1.0  ->  penalty -0.1 * ratio: -0.05, 0.0, +0.1
    rewards = compute_rewards(judge_scores, logp_policy, logp_ref, kl_coef=0.1)
    assert rewards[0].tolist() == pytest.approx([-0.05, 0.0, 2.1])


def test_compute_gae_hand_checked():
    rewards = torch.tensor([[1.0, 0.0, 2.0]])
    values = torch.tensor([[0.5, 1.0, -1.0]])
    # gamma = 0.9, lambda = 0.5, so gamma * lambda = 0.45
    # t=2: delta = 2 + 0.9 * 0    - (-1) =  3.0    A = 3.0
    # t=1: delta = 0 + 0.9 * (-1) - 1    = -1.9    A = -1.9 + 0.45 * 3.0     = -0.55
    # t=0: delta = 1 + 0.9 * 1    - 0.5  =  1.4    A =  1.4 + 0.45 * (-0.55) =  1.1525
    advantages, returns = compute_gae(rewards, values, gamma=0.9, gae_lambda=0.5)
    assert advantages[0].tolist() == pytest.approx([1.1525, -0.55, 3.0])
    assert returns[0].tolist() == pytest.approx([1.6525, 0.45, 2.0])  # A + V


def test_compute_gae_lambda_one_is_monte_carlo():
    # With gamma = lambda = 1 the advantage is (sum of future rewards) - V(s_t).
    rewards = torch.tensor([[1.0, 0.0, 2.0]])
    values = torch.tensor([[0.5, 1.0, -1.0]])
    advantages, returns = compute_gae(rewards, values, gamma=1.0, gae_lambda=1.0)
    assert returns[0].tolist() == pytest.approx([3.0, 2.0, 2.0])
    assert advantages[0].tolist() == pytest.approx([2.5, 1.0, 3.0])


def test_compute_gae_lambda_zero_is_one_step_td():
    # With lambda = 0 the advantage is just the TD error delta_t.
    rewards = torch.tensor([[1.0, 0.0, 2.0]])
    values = torch.tensor([[0.5, 1.0, -1.0]])
    advantages, _ = compute_gae(rewards, values, gamma=0.9, gae_lambda=0.0)
    assert advantages[0].tolist() == pytest.approx([1.4, -1.9, 3.0])


def test_normalize_advantages():
    normalized = normalize_advantages(torch.tensor([[1.0, 2.0, 3.0]]))
    assert normalized[0].tolist() == pytest.approx([-1.0, 0.0, 1.0])


def test_ppo_policy_loss_hand_checked():
    # logp_old = 0, so ratio = exp(logp_new): 1.5, 0.5, 1.5, 0.5. eps = 0.2 clips to [0.8, 1.2].
    logp_new = torch.tensor([math.log(1.5), math.log(0.5), math.log(1.5), math.log(0.5)])
    logp_old = torch.zeros(4)
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0])
    # ratio 1.5, A = +1: min( 1.5,  1.2) =  1.2   (min picks the clipped term: no credit for overshooting)
    # ratio 0.5, A = +1: min( 0.5,  0.8) =  0.5   (min picks the unclipped term: the mistake counts fully)
    # ratio 1.5, A = -1: min(-1.5, -1.2) = -1.5   (min picks the unclipped term: the mistake counts fully)
    # ratio 0.5, A = -1: min(-0.5, -0.8) = -0.8   (min picks the clipped term)
    # L_clip = (1.2 + 0.5 - 1.5 - 0.8) / 4 = -0.15, and the loss is -L_clip.
    # clip_fraction counts ratios outside [0.8, 1.2], whichever term the min picked: all 4 here.
    loss, clip_fraction = ppo_policy_loss(logp_new, logp_old, advantages, clip_range=0.2)
    assert loss.item() == pytest.approx(0.15)
    assert clip_fraction.item() == pytest.approx(1.0)


def test_ppo_policy_loss_same_policy_is_plain_policy_gradient():
    # If pi_new = pi_old, every ratio is 1, so L_clip = mean(A) and nothing is clipped.
    logp = torch.tensor([-1.0, -2.0, -0.5])
    advantages = torch.tensor([1.0, -2.0, 4.0])
    loss, clip_fraction = ppo_policy_loss(logp, logp, advantages, clip_range=0.2)
    assert loss.item() == pytest.approx(-1.0)
    assert clip_fraction.item() == 0.0


def test_ppo_policy_loss_no_gradient_once_clipped():
    # Ratio 1.5 with a positive advantage is already past the clip: pushing further gains nothing.
    logp_new = torch.tensor([math.log(1.5), math.log(1.1)], requires_grad=True)
    loss, _ = ppo_policy_loss(logp_new, torch.zeros(2), torch.tensor([1.0, 1.0]), clip_range=0.2)
    loss.backward()
    assert logp_new.grad[0].item() == 0.0
    assert logp_new.grad[1].item() == pytest.approx(-0.55)  # d/dlogp of -(ratio * A) / 2 = -1.1 / 2


def test_value_loss():
    values = torch.tensor([[1.0, 2.0]])
    returns = torch.tensor([[0.0, 4.0]])
    # 0.5 * mean(1^2, 2^2) = 0.5 * 2.5
    assert value_loss(values, returns).item() == pytest.approx(1.25)


def test_value_head_starts_at_zero():
    value_head = make_value_head(hidden_size=8)
    assert value_head(torch.randn(3, 5, 8)).abs().max().item() == 0.0


def test_policy_logprobs_match_eval_logprobs_for_different_prompt_lengths():
    # Indexing check on a tiny random GPT-2 (CPU): the per-token log-probs PPO gathers must
    # sum to the same reply log-prob that eval's response_logprobs computes, for every prompt length.
    torch.manual_seed(0)
    eos_id = 19
    config = GPT2Config(vocab_size=20, n_positions=16, n_embd=8, n_layer=2, n_head=2, eos_token_id=eos_id)
    model = GPT2LMHeadModel(config).eval()
    value_head = make_value_head(hidden_size=8)
    samples = [([3, 4], [5, 6, 7]), ([1, 2, 3, 4, 5], [9, 8, 7])]  # (prompt_ids, response_ids)

    input_ids, attention_mask = right_pad([p + r for p, r in samples], eos_id, CPU)
    positions = response_positions([len(p) for p, _ in samples], n_tokens=3, device=CPU)
    with torch.no_grad():
        logp, values = policy_logprobs_and_values(model, value_head, input_ids, attention_mask, positions, eos_id)
    expected = response_logprobs(model, samples, pad_id=eos_id, eos_id=eos_id, batch_size=2)

    assert logp.shape == values.shape == (2, 3)
    assert logp.sum(dim=1).tolist() == pytest.approx(expected, abs=1e-5)
