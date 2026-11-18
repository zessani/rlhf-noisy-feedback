"""Unit tests for src/noise.py on small hand-made pairs."""

import math
import random

import pytest

from src.noise import apply_noise, find_temperature, longer_reply_rejected, mean_flip_probability


def make_pairs(n: int, seed: int = 0) -> list[dict]:
    """n fake pairs with random judge scores and lengths; the higher score is chosen, like data/."""
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        score_a, score_b = rng.uniform(-5, 5), rng.uniform(-5, 5)
        pairs.append(
            {
                "prompt": "p",
                "response_a": "a",
                "response_b": "b",
                "len_a": rng.randint(20, 60),
                "len_b": rng.randint(20, 60),
                "score_a": score_a,
                "score_b": score_b,
                "chosen": "a" if score_a > score_b else "b",
            }
        )
    return pairs


def n_changed(clean: list[dict], noisy: list[dict]) -> int:
    """How many labels differ between the clean and the noisy pairs."""
    return sum(c["chosen"] != n["chosen"] for c, n in zip(clean, noisy, strict=True))


def test_none_changes_nothing():
    pairs = make_pairs(50)
    noisy, stats = apply_noise(pairs, "none", 0.0, seed=0)
    assert n_changed(pairs, noisy) == 0
    assert stats["measured_flip_rate"] == 0.0
    assert not any(pair["flipped"] for pair in noisy)


def test_random_flips_exact_count_and_marks_them():
    pairs = make_pairs(200)
    noisy, stats = apply_noise(pairs, "random", 0.1, seed=0)
    assert n_changed(pairs, noisy) == 20
    assert stats["measured_flip_rate"] == 0.1
    # The "flipped" field marks exactly the changed pairs.
    for clean, pair in zip(pairs, noisy, strict=True):
        assert pair["flipped"] == (clean["chosen"] != pair["chosen"])


def test_random_does_not_change_the_input_pairs():
    pairs = make_pairs(50)
    labels_before = [pair["chosen"] for pair in pairs]
    apply_noise(pairs, "random", 0.4, seed=0)
    assert [pair["chosen"] for pair in pairs] == labels_before
    assert "flipped" not in pairs[0]


def test_random_seed_decides_which_pairs_flip():
    pairs = make_pairs(200)
    same_a, _ = apply_noise(pairs, "random", 0.2, seed=1)
    same_b, _ = apply_noise(pairs, "random", 0.2, seed=1)
    other, _ = apply_noise(pairs, "random", 0.2, seed=2)
    assert [p["flipped"] for p in same_a] == [p["flipped"] for p in same_b]
    assert [p["flipped"] for p in same_a] != [p["flipped"] for p in other]


def test_find_temperature_hand_checked():
    # Gaps 0 and 2: mean P(flip) = (0.5 + sigmoid(-2 / T)) / 2 = 0.3  =>  sigmoid(-2 / T) = 0.1
    # => -2 / T = log(0.1 / 0.9)  =>  T = 2 / log(9) = 0.9102...
    temperature = find_temperature([0.0, 2.0], 0.3)
    assert temperature == pytest.approx(2 / math.log(9), rel=1e-6)
    assert mean_flip_probability([0.0, 2.0], temperature) == pytest.approx(0.3)


def test_find_temperature_small_rate_does_not_overflow():
    # A 1% rate needs a tiny T, so -gap / T is far below -709 for the large gaps (exp would overflow).
    gaps = [abs(p["score_a"] - p["score_b"]) for p in make_pairs(500)]
    temperature = find_temperature(gaps, 0.01)
    assert mean_flip_probability(gaps, temperature) == pytest.approx(0.01)


def test_find_temperature_rejects_rates_it_cannot_reach():
    with pytest.raises(ValueError):
        find_temperature([1.0, 2.0], 0.5)


def test_hard_pair_hits_the_rate_and_flips_close_pairs_more():
    pairs = make_pairs(5000)
    noisy, stats = apply_noise(pairs, "hard_pair", 0.3, seed=0)
    assert stats["measured_flip_rate"] == pytest.approx(0.3, abs=0.02)  # 3 standard errors at N = 5000
    gaps = [abs(p["score_a"] - p["score_b"]) for p in pairs]
    flipped_gaps = [gap for gap, p in zip(gaps, noisy, strict=True) if p["flipped"]]
    kept_gaps = [gap for gap, p in zip(gaps, noisy, strict=True) if not p["flipped"]]
    assert sum(flipped_gaps) / len(flipped_gaps) < sum(kept_gaps) / len(kept_gaps)


def test_longer_reply_rejected():
    assert longer_reply_rejected({"len_a": 30, "len_b": 20, "chosen": "b"})
    assert not longer_reply_rejected({"len_a": 30, "len_b": 20, "chosen": "a"})
    assert not longer_reply_rejected({"len_a": 25, "len_b": 25, "chosen": "a"})


def test_length_bias_only_makes_the_longer_reply_win():
    pairs = make_pairs(400)
    noisy, stats = apply_noise(pairs, "length_bias", 0.3, seed=0)
    assert n_changed(pairs, noisy) == 120
    assert stats["measured_flip_rate"] == 0.3
    for clean, pair in zip(pairs, noisy, strict=True):
        if pair["flipped"]:
            assert longer_reply_rejected(clean)
            assert not longer_reply_rejected(pair)  # the longer reply is now chosen
    # f = rate / q, with q = share of pairs whose longer reply was rejected.
    q = sum(longer_reply_rejected(p) for p in pairs) / len(pairs)
    assert stats["length_fraction"] == pytest.approx(0.3 / q)


def test_length_bias_rejects_rates_above_what_it_can_flip():
    pairs = make_pairs(100)
    with pytest.raises(ValueError):
        apply_noise(pairs, "length_bias", 0.9, seed=0)


def test_unknown_noise_type():
    with pytest.raises(ValueError):
        apply_noise(make_pairs(10), "typo", 0.1, seed=0)
