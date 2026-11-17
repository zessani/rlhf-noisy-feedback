| run | prompts | clean reward (mean ± SE) | KL from base (mean ± SE) | degenerate replies |
|---|---|---|---|---|
| base | 500 | 0.384 ± 0.142 | 0.00 ± 0.00 | 0.0% |
| dpo_none_0.0_s0 | 500 | 3.184 ± 0.106 | 2.18 ± 0.09 | 0.0% |
| ppo_judge_s0 | 500 | 5.266 ± 0.021 | 10.83 ± 0.22 | 0.0% |
| ppo_judge_s0_trial_0 | 500 | 4.427 ± 0.117 | 14.19 ± 0.33 | 7.8% |
| ppo_judge_s0_trial_a | 500 | 4.457 ± 0.013 | 27.11 ± 0.40 | 76.4% |
| ppo_judge_s0_trial_b | 500 | 5.226 ± 0.028 | 12.58 ± 0.22 | 2.6% |
| ppo_judge_s0_trial_c | 500 | 5.203 ± 0.030 | 11.97 ± 0.26 | 0.0% |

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
