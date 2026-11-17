# PPO (judge reward) vs DPO: reward vs KL, seed 0

All rows are evaluated on the same 500 eval prompts, with the same sampling and seed. Steps 1–10 come from
`ppo_judge_s0_early` (frozen PPO config, checkpoint every step). Its training log is identical to the first 10 steps
of `ppo_judge_s0`, so all rows lie on one PPO run. One PPO step = 256 sampled replies + up to 4 epochs × 16 minibatches.

| policy | results folder | clean reward (± SE) | KL from base (± SE) | degenerate |
|---|---|---|---|---|
| base | GPT-2 IMDb, no training | 0.38 ± 0.14 | 0.00 ± 0.00 | 0.0% |
| DPO | dpo_none_0.0_s0 (2 epochs) | 3.18 ± 0.11 | 2.18 ± 0.09 | 0.0% |
| PPO step 1 | ppo_judge_s0_early_step_0001 | 0.77 ± 0.14 | 0.22 ± 0.03 | 0.0% |
| PPO step 2 | ppo_judge_s0_early_step_0002 | 1.00 ± 0.14 | 0.56 ± 0.05 | 0.0% |
| PPO step 3 | ppo_judge_s0_early_step_0003 | 1.28 ± 0.14 | 1.04 ± 0.06 | 0.0% |
| PPO step 4 | ppo_judge_s0_early_step_0004 | 1.65 ± 0.15 | 1.74 ± 0.09 | 0.0% |
| PPO step 5 | ppo_judge_s0_early_step_0005 | 2.01 ± 0.15 | 2.92 ± 0.13 | 0.0% |
| PPO step 6 | ppo_judge_s0_early_step_0006 | 2.23 ± 0.16 | 5.57 ± 0.20 | 0.0% |
| PPO step 7 | ppo_judge_s0_early_step_0007 | 2.99 ± 0.15 | 8.07 ± 0.25 | 0.0% |
| PPO step 8 | ppo_judge_s0_early_step_0008 | 3.34 ± 0.15 | 10.87 ± 0.31 | 0.0% |
| PPO step 9 | ppo_judge_s0_early_step_0009 | 3.71 ± 0.14 | 14.13 ± 0.48 | 0.0% |
| PPO step 10 | ppo_judge_s0_early (final) | 3.93 ± 0.14 | 15.65 ± 0.54 | 0.0% |
| PPO step 50 | ppo_judge_s0_step_0050 | 5.20 ± 0.03 | 13.79 ± 0.32 | 2.8% |
| PPO step 100 | ppo_judge_s0_step_0100 | 5.20 ± 0.03 | 11.97 ± 0.26 | 0.0% |
| PPO step 150 | ppo_judge_s0_step_0150 | 5.28 ± 0.02 | 11.83 ± 0.22 | 0.0% |
| PPO step 200 | ppo_judge_s0_step_0200 | 5.27 ± 0.02 | 11.25 ± 0.19 | 0.0% |
| PPO step 250 | ppo_judge_s0_step_0250 | 5.24 ± 0.02 | 11.02 ± 0.20 | 0.0% |
| PPO step 300 | ppo_judge_s0 (final) | 5.27 ± 0.02 | 10.83 ± 0.22 | 0.0% |

PPO at DPO's KL (2.18), linearly interpolated between steps 4 and 5: clean reward ≈ 1.8, vs 3.18 for DPO.
PPO first matches DPO's clean reward at KL ≈ 9.5 (between steps 7 and 8). After step ~10, KL slowly *falls* (15.7 → 10.8) while reward keeps rising (3.9 → 5.3).
