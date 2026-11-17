"""Unit tests for the small data-format helpers in src/train.py."""

import json

import pytest
from datasets import Dataset

from src.train import (
    already_finished,
    check_no_trailing_eos,
    make_run_name,
    pairs_to_preference_rows,
    strip_trailing_eos,
)

EOS = 50256


def test_pairs_to_preference_rows_follows_label():
    pairs = [
        {"prompt": "P1", "response_a": "good", "response_b": "bad", "chosen": "a"},
        {"prompt": "P2", "response_a": "bad", "response_b": "good", "chosen": "b"},
    ]
    rows = pairs_to_preference_rows(pairs)
    assert rows == [
        {"prompt": "P1", "chosen": "good", "rejected": "bad"},
        {"prompt": "P2", "chosen": "good", "rejected": "bad"},
    ]


def test_strip_trailing_eos_removes_only_final_eos():
    example = {"chosen_ids": [5, 6, EOS], "rejected_ids": [7, EOS]}
    assert strip_trailing_eos(example, EOS) == {"chosen_ids": [5, 6], "rejected_ids": [7]}


def test_strip_trailing_eos_leaves_other_tokens():
    example = {"chosen_ids": [EOS, 6], "rejected_ids": [7, 8]}
    assert strip_trailing_eos(example, EOS) == {"chosen_ids": [EOS, 6], "rejected_ids": [7, 8]}


def test_make_run_name():
    run_cfg = {"method": "dpo", "noise_type": "random", "noise_rate": 0.1, "seed": 2}
    assert make_run_name(run_cfg, smoke=False) == "dpo_random_0.1_s2"
    assert make_run_name(run_cfg, smoke=True) == "smoke_dpo_random_0.1_s2"


def test_make_run_name_judge_reward_has_no_noise_part():
    run_cfg = {"method": "ppo", "reward": "judge", "noise_type": "none", "noise_rate": 0.0, "seed": 1}
    assert make_run_name(run_cfg, smoke=False) == "ppo_judge_s1"


def test_make_run_name_appends_tag():
    run_cfg = {"method": "ppo", "reward": "judge", "noise_type": "none", "noise_rate": 0.0, "seed": 0, "tag": "trial_a"}
    assert make_run_name(run_cfg, smoke=False) == "ppo_judge_s0_trial_a"


def test_check_no_trailing_eos_raises_on_eos():
    clean = Dataset.from_list([{"chosen_ids": [1, 2], "rejected_ids": [3]}])
    check_no_trailing_eos(clean, EOS)  # no error
    dirty = Dataset.from_list([{"chosen_ids": [1, EOS], "rejected_ids": [3]}])
    with pytest.raises(ValueError):
        check_no_trailing_eos(dirty, EOS)


def test_already_finished(tmp_path):
    run_cfg = {"method": "ppo", "seed": 0}
    assert not already_finished(tmp_path, run_cfg)
    (tmp_path / "run_config.json").write_text(json.dumps({"run": run_cfg, "base": {}}))
    (tmp_path / "eval_metrics.json").write_text("{}")
    assert already_finished(tmp_path, run_cfg)
    with pytest.raises(ValueError):  # same run name, edited config: must not be skipped silently
        already_finished(tmp_path, {"method": "ppo", "seed": 0, "ppo": {"total_steps": 5}})
