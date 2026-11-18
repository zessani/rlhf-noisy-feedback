"""Checks on the run configs: PPO and GRPO must differ only in the advantage and where the KL goes.

The KL coefficient is not shared: PPO puts the KL in the reward (kl_coef), GRPO uses a
separate KL loss term (kl_loss_coef), so the two numbers mean different things.
"""

from src.common import load_config

# total_steps is not shared: GRPO's step count is set by its own kl_loss_coef sweep (configs/grpo_sweep/).
SHARED_KEYS = [
    "rollout_chunk_size",
    "ppo_epochs",
    "minibatch_size",
    "learning_rate",
    "clip_range",
    "standardize_reward",
    "max_approx_kl",
    "max_grad_norm",
    "collapse_window",
    "max_degenerate_frac",
]


def test_grpo_shares_every_setting_with_ppo():
    ppo = load_config("configs/ppo.yaml")["ppo"]
    grpo = load_config("configs/grpo.yaml")["grpo"]
    for key in SHARED_KEYS:
        assert grpo[key] == ppo[key], key


def test_grpo_samples_as_many_replies_per_step_as_ppo():
    ppo = load_config("configs/ppo.yaml")["ppo"]
    grpo = load_config("configs/grpo.yaml")["grpo"]
    assert grpo["prompts_per_step"] * grpo["group_size"] == ppo["rollout_batch_size"]
