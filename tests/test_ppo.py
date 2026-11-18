"""Unit tests for the PPO math in src/ppo.py, on tiny inputs worked out by hand."""

import math
import random

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from src.evaluate import response_logprobs, right_pad
from src.ppo import (
    TRAIN_STATE_FILE,
    Rollout,
    approx_kl_to_old,
    base_reward_stats,
    compute_gae,
    compute_rewards,
    find_resume_checkpoint,
    has_collapsed,
    load_scorer,
    load_train_state,
    make_optimizer,
    make_value_head,
    normalize_advantages,
    policy_logprobs_and_values,
    ppo_policy_loss,
    ppo_update,
    response_positions,
    save_train_state,
    score_rollout,
    standardize_scores,
    update_kl_coef,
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


def test_update_kl_coef_hand_checked():
    # KL 7.5 vs target 6: error = 7.5 / 6 - 1 = 0.25, clipped to 0.2; 64 replies, horizon 256:
    # kl_coef * (1 + 0.2 * 64 / 256) = 0.1 * 1.05
    assert update_kl_coef(0.1, kl_mean=7.5, kl_target=6.0, n_replies=64, kl_horizon=256) == pytest.approx(0.105)
    # KL 4.5 vs target 6: error = -0.25 -> clipped to -0.2: 0.1 * (1 - 0.05)
    assert update_kl_coef(0.1, kl_mean=4.5, kl_target=6.0, n_replies=64, kl_horizon=256) == pytest.approx(0.095)
    # KL 6.6 vs target 6: error = 0.1 (inside the clip): 0.1 * (1 + 0.1 * 0.25)
    assert update_kl_coef(0.1, kl_mean=6.6, kl_target=6.0, n_replies=64, kl_horizon=256) == pytest.approx(0.1025)


def test_approx_kl_to_old_hand_checked():
    logp_old = torch.tensor([[0.0, 0.0]])
    assert approx_kl_to_old(logp_old, logp_old).item() == 0.0  # same policy: no movement
    # log_ratio = [log 2, -log 2]: k3 = (2 - 1 - log 2) and (0.5 - 1 + log 2); mean of the two
    logp_new = torch.tensor([[math.log(2), -math.log(2)]])
    expected = ((2 - 1 - math.log(2)) + (0.5 - 1 + math.log(2))) / 2
    assert approx_kl_to_old(logp_new, logp_old).item() == pytest.approx(expected)


def test_score_rollout_chunks_match_one_pass():
    # Chunking is for memory only: chunk_size 1 must give the same numbers as one pass over all rows.
    torch.manual_seed(0)
    eos_id = 19
    config = GPT2Config(vocab_size=20, n_positions=16, n_embd=8, n_layer=2, n_head=2, eos_token_id=eos_id)
    policy = GPT2LMHeadModel(config).eval()
    ref = GPT2LMHeadModel(config).eval()
    value_head = make_value_head(hidden_size=8)
    torch.nn.init.normal_(value_head.weight)  # non-zero, so the values are actually compared
    samples = [([3, 4], [5, 6, 7]), ([1, 2, 3, 4, 5], [9, 8, 7]), ([2], [1, 1, 1])]

    input_ids, attention_mask = right_pad([p + r for p, r in samples], eos_id, CPU)
    positions = response_positions([len(p) for p, _ in samples], n_tokens=3, device=CPU)
    with torch.no_grad():
        one_pass = score_rollout(policy, value_head, ref, input_ids, attention_mask, positions, eos_id, chunk_size=3)
        chunked = score_rollout(policy, value_head, ref, input_ids, attention_mask, positions, eos_id, chunk_size=1)
    for full, parts in zip(one_pass, chunked, strict=True):
        assert full.shape == (3, 3)
        assert torch.allclose(full, parts, atol=1e-5)


def make_tiny_rollout(policy, value_head, eos_id):
    """A two-reply rollout on a tiny GPT-2, with logp_old from the current weights and fixed advantages."""
    samples = [([3, 4], [5, 6, 7]), ([1, 2], [9, 8, 7])]
    input_ids, attention_mask = right_pad([p + r for p, r in samples], eos_id, CPU)
    positions = response_positions([len(p) for p, _ in samples], n_tokens=3, device=CPU)
    with torch.no_grad():
        logp_old, _ = policy_logprobs_and_values(policy, value_head, input_ids, attention_mask, positions, eos_id)
    advantages = torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    return Rollout(input_ids, attention_mask, positions, logp_old, advantages, torch.zeros(2, 3), 0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(("max_approx_kl", "expected_epochs"), [(None, 3), (0.0, 1)])
def test_ppo_update_early_stopping(max_approx_kl, expected_epochs):
    # Minibatches of 1 reply: the first step moves the policy, so the second minibatch of
    # epoch 1 already has approx KL > 0. A limit of 0 must stop after that epoch; None runs all 3.
    torch.manual_seed(0)
    eos_id = 19
    config = GPT2Config(vocab_size=20, n_positions=16, n_embd=8, n_layer=2, n_head=2, eos_token_id=eos_id)
    policy = GPT2LMHeadModel(config).eval()
    value_head = make_value_head(hidden_size=8)
    ppo_cfg = {
        "ppo_epochs": 3,
        "minibatch_size": 1,
        "clip_range": 0.2,
        "vf_coef": 0.1,
        "max_grad_norm": 1.0,
        "learning_rate": 1e-2,
        "value_learning_rate": 1e-2,
        "max_approx_kl": max_approx_kl,
    }
    optimizer = make_optimizer(policy, value_head, ppo_cfg)
    rollout = make_tiny_rollout(policy, value_head, eos_id)
    stats = ppo_update(policy, value_head, optimizer, rollout, ppo_cfg, eos_id)
    assert stats["epochs_run"] == expected_epochs
    assert stats["approx_kl"] > 0


def test_train_state_round_trip_and_newest_checkpoint(tmp_path):
    # Save after step 10 and step 20; resuming must pick step 20, continue at step 21, and
    # restore the optimizer, KL coefficient, reward standardization, log and prompt RNG exactly.
    # Only step 20 keeps a train state.
    torch.manual_seed(0)
    value_head = make_value_head(hidden_size=4)
    cfg = {"learning_rate": 1e-3, "value_learning_rate": 1e-3}
    optimizer = torch.optim.Adam(value_head.parameters(), lr=1e-3)
    value_head(torch.randn(2, 4)).sum().backward()
    optimizer.step()  # gives Adam some state to save
    prompt_rng = random.Random(0)
    run_cfg = {"seed": 0, "ppo": cfg}
    for step in (10, 20):
        step_dir = tmp_path / f"step_{step:04d}"
        step_dir.mkdir()
        torch.save(value_head.state_dict(), step_dir / "value_head.pt")
        save_train_state(step_dir, step, optimizer, 0.25, (0.4, 3.2), [{"step": step}], prompt_rng, run_cfg)
    expected_next_prompts = random.Random()
    expected_next_prompts.setstate(prompt_rng.getstate())

    resume_dir = find_resume_checkpoint(tmp_path)
    assert resume_dir == tmp_path / "step_0020"
    assert not (tmp_path / "step_0010" / TRAIN_STATE_FILE).exists()  # older train states are deleted

    new_head = make_value_head(hidden_size=4)
    new_optimizer = torch.optim.Adam(new_head.parameters(), lr=1e-3)
    new_rng = random.Random(123)
    next_step, kl_coef, reward_norm, log = load_train_state(resume_dir, new_head, new_optimizer, new_rng, run_cfg)
    assert (next_step, kl_coef, reward_norm, log) == (21, 0.25, (0.4, 3.2), [{"step": 20}])
    assert torch.equal(new_head.weight, value_head.weight)
    assert new_optimizer.state_dict()["state"][0]["step"] == optimizer.state_dict()["state"][0]["step"]
    assert new_rng.random() == expected_next_prompts.random()


def test_load_train_state_refuses_changed_config(tmp_path):
    value_head = make_value_head(hidden_size=4)
    optimizer = torch.optim.Adam(value_head.parameters())
    step_dir = tmp_path / "step_0010"
    step_dir.mkdir()
    torch.save(value_head.state_dict(), step_dir / "value_head.pt")
    save_train_state(step_dir, 10, optimizer, 0.1, (0.0, 1.0), [], random.Random(0), {"seed": 0})
    with pytest.raises(ValueError):
        load_train_state(step_dir, value_head, optimizer, random.Random(0), {"seed": 1})


def test_find_resume_checkpoint_none_when_empty(tmp_path):
    assert find_resume_checkpoint(tmp_path) is None


def test_standardize_scores_hand_checked():
    # mean 1, std 2: score 5 is two stds above the base mean, score 1 is at the mean.
    scores = torch.tensor([5.0, 1.0, -3.0])
    assert torch.allclose(standardize_scores(scores, mean=1.0, std=2.0), torch.tensor([2.0, 0.0, -2.0]))


class FakeTokenizer:
    """Decodes a reply of token ids to its letters: token 0 = "a", 1 = "b", ..."""

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + i) for i in ids)


class FakeScorer:
    """Scores a text by its length, so the expected scores are easy to work out."""

    def score(self, texts: list[str], batch_size: int) -> list[float]:
        return [float(len(text)) for text in texts]


def test_base_reward_stats_scores_prompt_plus_reply(monkeypatch):
    # The two base replies are "a" and "abc"; with prompts "xy" and "x" the texts are "xya" and "xabc",
    # so the scores are 3 and 4: mean 3.5, sample std sqrt(0.5).
    samples = [([9], [0]), ([9], [0, 1, 2])]
    monkeypatch.setattr("src.ppo.generate_fixed_length", lambda *args, **kwargs: samples)
    ppo_cfg = {"rollout_chunk_size": 2}
    base_cfg = {"eval": {"new_tokens": 3}, "sampling": {}, "judge": {"batch_size": 2}}
    mean, std = base_reward_stats(None, FakeTokenizer(), FakeScorer(), ["xy", "x"], ppo_cfg, base_cfg)
    assert mean == pytest.approx(3.5)
    assert std == pytest.approx(math.sqrt(0.5))
    # Standardized with these stats, the same scores have mean 0 and std 1.
    standardized = standardize_scores(torch.tensor([3.0, 4.0]), mean, std)
    assert standardized.mean().item() == pytest.approx(0.0)
    assert standardized.std().item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("degenerate_fracs", "window", "expected"),
    [
        ([0.5, 0.5], 3, False),  # fewer entries than the window: never
        ([0.0, 0.3, 0.3], 2, True),  # last 2: mean 0.3 > 0.2
        ([0.5, 0.3, 0.1], 2, False),  # last 2: mean 0.2, not above 0.2 (the old 0.5 is outside the window)
    ],
)
def test_has_collapsed(degenerate_fracs, window, expected):
    history = [{"degenerate_frac": frac} for frac in degenerate_fracs]
    assert has_collapsed(history, window=window, max_degenerate_frac=0.2) == expected


def test_has_collapsed_off_when_limit_is_none():
    history = [{"degenerate_frac": 1.0}] * 5
    assert not has_collapsed(history, window=2, max_degenerate_frac=None)


def test_load_scorer_judge_is_the_judge_itself():
    judge = object()  # stands in for the Judge: load_scorer must hand back this very object
    assert load_scorer({"reward": "judge"}, {}, judge, CPU, smoke=False) is judge


def test_load_scorer_rm_needs_a_trained_reward_model(tmp_path):
    run_cfg = {"reward": "rm", "noise_type": "random", "noise_rate": 0.1, "seed": 0}
    with pytest.raises(FileNotFoundError):
        load_scorer(run_cfg, {"checkpoints_dir": str(tmp_path)}, object(), CPU, smoke=False)
