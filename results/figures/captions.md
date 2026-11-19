# Figure captions

- **fig1_noise_frozen.png**: With DPO and PPO settings frozen at their 0%-noise values, PPO's clean reward holds up much better under random label noise than DPO's, but varies much more across seeds (mean ± std over seeds 0-4 where finished; faint dots are single seeds).
- **fig2_noise_matched_kl.png**: When DPO's learning rate is raised per noise level so its KL stays near 3.1 (chosen on seed-0 KL only), DPO is as robust as PPO or more and much steadier across seeds (seeds 0-2; dashed: DPO with the frozen settings).
- **fig3_ppo_vs_rm_accuracy.png**: PPO's clean reward tracks its reward model's accuracy on clean validation pairs (r = 0.90 over 24 runs outside length_bias, 0.76 over all 27); length_bias RMs are inaccurate yet harmless because every reply has the same length.
- **fig4_reward_vs_kl_zero_noise.png**: At 0% noise GRPO overshoots its KL target of 3.3 at every kl_loss_coef tried and earns less clean reward per nat of KL than DPO or PPO against the same reward model (seed-0 sweeps; GRPO lines run through steps 50, 100 and 150).
- **fig5_fixed_scale_ablation.png**: Without per-RM standardization (one fixed scale for every reward model) PPO's KL shrinks under noise like DPO's and its clean reward falls below DPO's, so most of PPO's robustness comes from the rescaling (seed 0; error bars are standard errors over the 500 eval prompts).

Written by `python -m analysis.plots`. All results are provisional (results/STATUS.md).
