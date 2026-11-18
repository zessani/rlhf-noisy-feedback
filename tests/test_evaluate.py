"""Unit tests for the degenerate-reply metric and the standardized score shift in src/evaluate.py."""

import pytest

from src.evaluate import degenerate_flags, is_degenerate, standardized_shift

WINDOW = 6
MAX_PERIOD = 2


def test_is_degenerate_period_one_loop():
    # "... stupid stupid stupid stupid stupid stupid": the last 6 tokens repeat with period 1
    assert is_degenerate([1, 2, 3, 7, 7, 7, 7, 7, 7], WINDOW, MAX_PERIOD)


def test_is_degenerate_period_two_loop():
    # "stupid , stupid , stupid ,": period 2
    assert is_degenerate([1, 2, 7, 8, 7, 8, 7, 8], WINDOW, MAX_PERIOD)


def test_is_degenerate_period_too_long_or_normal_text():
    # Period 3 is longer than MAX_PERIOD; plain text with one short repeat is not a loop.
    assert not is_degenerate([7, 8, 9, 7, 8, 9, 7, 8, 9], WINDOW, MAX_PERIOD)
    assert not is_degenerate([1, 2, 3, 4, 4, 5, 6, 7, 8], WINDOW, MAX_PERIOD)


def test_is_degenerate_loop_must_reach_the_end():
    # A loop earlier in the reply that the text then leaves does not count.
    assert not is_degenerate([7, 7, 7, 7, 7, 7, 7, 1, 2], WINDOW, MAX_PERIOD)


def test_is_degenerate_reply_shorter_than_window_is_not_counted():
    assert not is_degenerate([7, 7, 7], WINDOW, MAX_PERIOD)
    assert not is_degenerate([], WINDOW, MAX_PERIOD)


def test_degenerate_flags_one_per_reply():
    samples = [([1], [7, 7, 7, 7, 7, 7]), ([1], [1, 2, 3, 4, 5, 6])]  # (prompt_ids, response_ids)
    assert degenerate_flags(samples, {"window": WINDOW, "max_period": MAX_PERIOD}) == [True, False]


def test_standardized_shift_hand_checked():
    # Base scores 1, 3, 5: mean 3, sample std 2. A policy mean of 7 is two base stds above the base mean.
    assert standardized_shift(7.0, [1.0, 3.0, 5.0]) == pytest.approx(2.0)
    assert standardized_shift(3.0, [1.0, 3.0, 5.0]) == pytest.approx(0.0)
