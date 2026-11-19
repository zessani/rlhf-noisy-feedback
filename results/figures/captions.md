# Figure captions

- **fig1_noise_frozen.png**: With DPO and PPO settings frozen at their 0%-noise values, PPO's clean reward holds up much better under random label noise than DPO's, but varies much more across seeds (mean ± std over seeds 0-4 where finished: 5 seeds at 0/30/40%, 3 at 10/20%; faint dots are single seeds).
- **fig2_noise_matched_kl.png**: When DPO's learning rate is raised per noise level so its KL stays near 3.1 (chosen on seed-0 KL only), DPO is as robust as PPO or more and much steadier across seeds (seeds 0-2; dashed: DPO with the frozen settings).
- **fig3_ppo_vs_rm_accuracy.png**: PPO's clean reward tracks its reward model's accuracy on clean validation pairs (r = 0.90 over 24 runs outside length_bias, 0.76 over all 27); the length_bias RMs are inaccurate, yet PPO still scores 3.24-3.44 with them, presumably because every reply has the same length.
- **fig4_reward_vs_kl_zero_noise.png**: At 0% noise GRPO's kl_loss_coef sweep (0.05, 0.15, 0.4, 1.0) brackets its KL target of 3.3, but the two runs on either side reach a clean reward of only 1.45 (1.0, KL 1.8) and 2.73 (0.4, KL 6.2), against 3.18-4.08 for DPO and PPO against the same reward model at KL 2.2-4.7 (seed-0 sweeps; GRPO lines run through steps 50, 100 and 150).
- **fig5_fixed_scale_ablation.png**: With one fixed scale for every reward model instead of per-RM standardization, PPO's KL shrinks under noise and its clean reward falls below DPO's, which suggests most of PPO's robustness comes from the rescaling (seed 0 only; error bars are standard errors over the 500 eval prompts).

Written by `python -m analysis.plots`. All results are provisional (results/STATUS.md).
