"""Unit tests for src/reward_model.py: the Bradley-Terry loss by hand, and the RM's tokenization on a tiny GPT-2."""

import math
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2ForSequenceClassification

from src.reward_model import (
    RewardModel,
    bradley_terry_loss,
    load_rm_tokenizer,
    pair_texts,
    pairwise_accuracy,
    reward_model_scores,
    rm_checkpoint_dir,
    score_texts,
)

TOKENIZER = "lvwerra/gpt2-imdb"  # the policy's tokenizer (from the local Hugging Face cache)


def test_bradley_terry_loss_hand_checked():
    # Margins 0 and log(3): -log sigmoid(0) = log 2, -log sigmoid(log 3) = -log(3/4) = log(4/3).
    chosen = torch.tensor([1.0, math.log(3)])
    rejected = torch.tensor([1.0, 0.0])
    expected = (math.log(2) + math.log(4 / 3)) / 2
    assert bradley_terry_loss(chosen, rejected).item() == pytest.approx(expected)


def test_bradley_terry_loss_gradient_pushes_chosen_up():
    chosen = torch.tensor([0.0], requires_grad=True)
    rejected = torch.tensor([0.0], requires_grad=True)
    bradley_terry_loss(chosen, rejected).backward()
    # d loss / d r_chosen = -sigmoid(-(r_c - r_r)) = -0.5 at margin 0; the rejected gradient is the opposite.
    assert chosen.grad.item() == pytest.approx(-0.5)
    assert rejected.grad.item() == pytest.approx(0.5)


def test_pair_texts_follow_the_label():
    pairs = [
        {"prompt": "P1", "response_a": " a1", "response_b": " b1", "chosen": "a"},
        {"prompt": "P2", "response_a": " a2", "response_b": " b2", "chosen": "b"},
    ]
    chosen, rejected = pair_texts(pairs)
    assert chosen == ["P1 a1", "P2 b2"]
    assert rejected == ["P1 b1", "P2 a2"]


@pytest.fixture(scope="module")
def tiny_rm():
    """A tiny random GPT-2 classifier with the real GPT-2 vocabulary, set up like init_reward_model."""
    tok = load_rm_tokenizer(TOKENIZER)
    torch.manual_seed(0)
    config = GPT2Config(n_positions=64, n_embd=8, n_layer=2, n_head=2, num_labels=1, pad_token_id=tok.pad_token_id)
    return GPT2ForSequenceClassification(config).eval(), tok


def test_tokenizer_pads_right_and_adds_no_eos(tiny_rm):
    _, tok = tiny_rm
    assert tok.padding_side == "right"
    assert tok.eos_token_id not in tok("A great movie")["input_ids"]


def test_padding_does_not_change_the_score(tiny_rm):
    # The score is read at the last real token, so padding a short text next to a long one must not change it.
    rm, tok = tiny_rm
    short, long = "Great", "This movie was long and very boring"
    with torch.no_grad():
        alone = score_texts(rm, tok, [short])
        batched = score_texts(rm, tok, [short, long])
    assert batched[0].item() == pytest.approx(alone[0].item(), abs=1e-5)


def test_pairwise_accuracy_counts_wins(tiny_rm):
    # Score the four texts directly, then check the accuracy agrees with comparing those scores.
    rm, tok = tiny_rm
    pairs = [
        {"prompt": "Good", "response_a": " film", "response_b": " plot", "chosen": "a"},
        {"prompt": "Bad", "response_a": " acting", "response_b": " ending", "chosen": "b"},
    ]
    chosen, rejected = pair_texts(pairs)
    chosen_scores = reward_model_scores(rm, tok, chosen, batch_size=2)
    rejected_scores = reward_model_scores(rm, tok, rejected, batch_size=2)
    expected = sum(c > r for c, r in zip(chosen_scores, rejected_scores, strict=True)) / 2
    assert pairwise_accuracy(rm, tok, pairs, batch_size=1) == expected


def test_reward_model_round_trip_scores_the_same(tiny_rm, tmp_path):
    # Saved and loaded through RewardModel (what PPO and eval use), the RM gives the same scores.
    rm, tok = tiny_rm
    rm.save_pretrained(str(tmp_path))
    tok.save_pretrained(str(tmp_path))
    texts = ["Great", "This movie was long and very boring"]
    loaded = RewardModel(str(tmp_path), torch.device("cpu"))
    assert loaded.score(texts, batch_size=2) == pytest.approx(reward_model_scores(rm, tok, texts, batch_size=2))


def test_rm_checkpoint_dir_matches_the_run_noise():
    run_cfg = {"noise_type": "random", "noise_rate": 0.1, "seed": 2}
    base_cfg = {"checkpoints_dir": "checkpoints"}
    assert rm_checkpoint_dir(run_cfg, base_cfg, smoke=False) == Path("checkpoints/rm_random_0.1_s2")
    assert rm_checkpoint_dir(run_cfg, base_cfg, smoke=True) == Path("checkpoints/smoke_rm_random_0.1_s2")
