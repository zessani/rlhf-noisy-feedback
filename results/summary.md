| run | prompts | clean reward (mean ± SE) | KL from base (mean ± SE) | degenerate replies |
|---|---|---|---|---|
| base | 500 | 0.384 ± 0.142 | 0.00 ± 0.00 | 0.0% |
| dpo_none_0.0_s0 | 500 | 3.184 ± 0.106 | 2.18 ± 0.09 | 0.0% |
| dpo_none_0.0_s1 | 500 | 3.316 ± 0.103 | 2.29 ± 0.09 | 0.0% |
| dpo_none_0.0_s2 | 500 | 3.234 ± 0.105 | 2.30 ± 0.09 | 0.0% |
| ppo_judge_s0 | 500 | 5.266 ± 0.021 | 10.83 ± 0.22 | 0.0% |
| ppo_judge_s0_early | 500 | 3.928 ± 0.135 | 15.65 ± 0.54 | 0.0% |
| ppo_judge_s0_early_step_0001 | 500 | 0.767 ± 0.142 | 0.22 ± 0.03 | 0.0% |
| ppo_judge_s0_early_step_0002 | 500 | 1.005 ± 0.144 | 0.56 ± 0.05 | 0.0% |
| ppo_judge_s0_early_step_0003 | 500 | 1.283 ± 0.144 | 1.04 ± 0.06 | 0.0% |
| ppo_judge_s0_early_step_0004 | 500 | 1.650 ± 0.150 | 1.74 ± 0.09 | 0.0% |
| ppo_judge_s0_early_step_0005 | 500 | 2.009 ± 0.154 | 2.92 ± 0.13 | 0.0% |
| ppo_judge_s0_early_step_0006 | 500 | 2.228 ± 0.160 | 5.57 ± 0.20 | 0.0% |
| ppo_judge_s0_early_step_0007 | 500 | 2.985 ± 0.152 | 8.07 ± 0.25 | 0.0% |
| ppo_judge_s0_early_step_0008 | 500 | 3.341 ± 0.150 | 10.87 ± 0.31 | 0.0% |
| ppo_judge_s0_early_step_0009 | 500 | 3.706 ± 0.142 | 14.13 ± 0.48 | 0.0% |
| ppo_judge_s0_step_0050 | 500 | 5.198 ± 0.027 | 13.79 ± 0.32 | 2.8% |
| ppo_judge_s0_step_0100 | 500 | 5.203 ± 0.030 | 11.97 ± 0.26 | 0.0% |
| ppo_judge_s0_step_0150 | 500 | 5.277 ± 0.018 | 11.83 ± 0.22 | 0.0% |
| ppo_judge_s0_step_0200 | 500 | 5.269 ± 0.024 | 11.25 ± 0.19 | 0.0% |
| ppo_judge_s0_step_0250 | 500 | 5.243 ± 0.023 | 11.02 ± 0.20 | 0.0% |
| ppo_judge_s0_trial_0 | 500 | 4.427 ± 0.117 | 14.19 ± 0.33 | 7.8% |
| ppo_judge_s0_trial_a | 500 | 4.457 ± 0.013 | 27.11 ± 0.40 | 76.4% |
| ppo_judge_s0_trial_b | 500 | 5.226 ± 0.028 | 12.58 ± 0.22 | 2.6% |
| ppo_judge_s0_trial_c | 500 | 5.203 ± 0.030 | 11.97 ± 0.26 | 0.0% |
| ppo_judge_s1 | 500 | 5.303 ± 0.017 | 10.82 ± 0.18 | 0.0% |
| ppo_judge_s1_early | 500 | 3.735 ± 0.143 | 14.32 ± 0.44 | 0.0% |
| ppo_judge_s1_early_step_0001 | 500 | 0.697 ± 0.145 | 0.24 ± 0.03 | 0.0% |
| ppo_judge_s1_early_step_0002 | 500 | 1.050 ± 0.143 | 0.52 ± 0.05 | 0.0% |
| ppo_judge_s1_early_step_0003 | 500 | 1.313 ± 0.142 | 0.98 ± 0.07 | 0.0% |
| ppo_judge_s1_early_step_0004 | 500 | 1.719 ± 0.142 | 1.87 ± 0.10 | 0.0% |
| ppo_judge_s1_early_step_0005 | 500 | 1.981 ± 0.147 | 2.98 ± 0.12 | 0.0% |
| ppo_judge_s1_early_step_0006 | 500 | 2.485 ± 0.149 | 5.12 ± 0.17 | 0.0% |
| ppo_judge_s1_early_step_0007 | 500 | 2.775 ± 0.156 | 7.43 ± 0.20 | 0.0% |
| ppo_judge_s1_early_step_0008 | 500 | 3.164 ± 0.151 | 9.76 ± 0.27 | 0.2% |
| ppo_judge_s1_early_step_0009 | 500 | 3.304 ± 0.154 | 11.83 ± 0.32 | 0.2% |
| ppo_judge_s1_step_0050 | 500 | 5.166 ± 0.034 | 12.52 ± 0.20 | 1.6% |
| ppo_judge_s1_step_0100 | 500 | 5.272 ± 0.019 | 11.41 ± 0.18 | 0.0% |
| ppo_judge_s1_step_0150 | 500 | 5.263 ± 0.017 | 11.17 ± 0.18 | 0.2% |
| ppo_judge_s1_step_0200 | 500 | 5.230 ± 0.021 | 10.65 ± 0.18 | 0.0% |
| ppo_judge_s1_step_0250 | 500 | 5.294 ± 0.015 | 10.86 ± 0.17 | 0.0% |
| ppo_judge_s2 | 500 | 5.279 ± 0.019 | 11.02 ± 0.19 | 0.0% |
| ppo_judge_s2_early | 500 | 3.962 ± 0.136 | 15.08 ± 0.52 | 0.0% |
| ppo_judge_s2_early_step_0001 | 500 | 0.803 ± 0.143 | 0.17 ± 0.03 | 0.0% |
| ppo_judge_s2_early_step_0002 | 500 | 1.111 ± 0.143 | 0.50 ± 0.05 | 0.0% |
| ppo_judge_s2_early_step_0003 | 500 | 1.373 ± 0.150 | 0.99 ± 0.06 | 0.0% |
| ppo_judge_s2_early_step_0004 | 500 | 1.770 ± 0.146 | 1.62 ± 0.09 | 0.0% |
| ppo_judge_s2_early_step_0005 | 500 | 1.714 ± 0.155 | 2.95 ± 0.13 | 0.0% |
| ppo_judge_s2_early_step_0006 | 500 | 2.475 ± 0.158 | 5.84 ± 0.20 | 0.0% |
| ppo_judge_s2_early_step_0007 | 500 | 2.928 ± 0.156 | 8.61 ± 0.24 | 0.0% |
| ppo_judge_s2_early_step_0008 | 500 | 3.449 ± 0.146 | 11.02 ± 0.29 | 0.0% |
| ppo_judge_s2_early_step_0009 | 500 | 3.870 ± 0.134 | 13.17 ± 0.36 | 0.0% |
| ppo_judge_s2_step_0050 | 500 | 5.131 ± 0.046 | 13.09 ± 0.23 | 1.6% |
| ppo_judge_s2_step_0100 | 500 | 5.197 ± 0.026 | 11.40 ± 0.19 | 1.6% |
| ppo_judge_s2_step_0150 | 500 | 5.267 ± 0.023 | 11.24 ± 0.17 | 0.0% |
| ppo_judge_s2_step_0200 | 500 | 5.283 ± 0.016 | 11.15 ± 0.21 | 0.2% |
| ppo_judge_s2_step_0250 | 500 | 5.294 ± 0.019 | 11.00 ± 0.18 | 0.0% |

Training curve, ppo_judge_s0 (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.386 | 0.00 | 0.0% |
| 50 | 5.202 | 11.67 | 1.2% |
| 100 | 5.145 | 11.68 | 0.4% |
| 150 | 5.306 | 10.87 | 0.0% |
| 200 | 5.212 | 10.22 | 0.0% |
| 250 | 5.241 | 10.53 | 0.0% |
| 300 | 5.307 | 10.91 | 0.0% |

Training curve, ppo_judge_s0_early (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.386 | 0.00 | 0.0% |
| 10 | 3.417 | 14.90 | 0.0% |

Training curve, ppo_judge_s0_trial_0 (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.366 | 0.00 | 0.0% |
| 50 | 4.099 | 25.60 | 4.7% |
| 100 | 4.585 | 12.94 | 6.2% |

Training curve, ppo_judge_s0_trial_a (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.366 | 0.00 | 0.0% |
| 50 | 1.129 | 32.58 | 50.0% |
| 100 | 4.430 | 30.55 | 68.8% |

Training curve, ppo_judge_s0_trial_b (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.386 | 0.00 | 0.0% |
| 50 | 5.158 | 12.46 | 3.1% |
| 100 | 5.284 | 12.43 | 2.3% |

Training curve, ppo_judge_s0_trial_c (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.386 | 0.00 | 0.0% |
| 50 | 5.202 | 11.67 | 1.2% |
| 100 | 5.145 | 11.68 | 0.4% |

Training curve, ppo_judge_s1 (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.164 | 0.00 | 0.0% |
| 50 | 5.065 | 12.57 | 2.3% |
| 100 | 5.296 | 11.65 | 0.4% |
| 150 | 5.266 | 11.80 | 0.0% |
| 200 | 5.260 | 10.48 | 0.0% |
| 250 | 5.261 | 11.03 | 0.8% |
| 300 | 5.231 | 10.82 | 0.0% |

Training curve, ppo_judge_s1_early (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.164 | 0.00 | 0.0% |
| 10 | 3.569 | 11.89 | 0.0% |

Training curve, ppo_judge_s2 (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.275 | 0.00 | 0.0% |
| 50 | 4.985 | 12.96 | 2.3% |
| 100 | 5.170 | 11.38 | 2.3% |
| 150 | 5.191 | 10.85 | 0.0% |
| 200 | 5.279 | 10.97 | 0.0% |
| 250 | 5.251 | 11.06 | 0.0% |
| 300 | 5.283 | 10.77 | 0.0% |

Training curve, ppo_judge_s2_early (one rollout batch per step):

| step | judge reward | KL from base | degenerate replies |
|---|---|---|---|
| 1 | 0.275 | 0.00 | 0.0% |
| 10 | 3.465 | 14.55 | 0.0% |
