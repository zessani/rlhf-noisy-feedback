# Lab PC status and decision log

Updated by Claude on the lab PC while Zayyan was away (2026-11-17). Newest status first, then the
decisions with their reasons. All numbers are from the lab PC (RTX 5060, CUDA).

## Current status

- Done: generation check (errors ~1e-4 nats), 32 unit tests, base eval, DPO 0% noise seed 0,
  PPO trials 0 (baseline) and A (adaptive KL).
- Running: PPO trial B (256 replies per rollout, fixed KL coefficient).
- Next: trial C (early stopping), then the per-prompt baseline only if C still collapses.
- Not run, on purpose: the 300-step PPO config (`configs/ppo.yaml`), until the collapse is fixed.

## Results so far (eval on the 500 fixed prompts)

| run | clean reward | KL from base | degenerate replies | train time |
|---|---|---|---|---|
| base | 0.38 ± 0.14 | 0.00 | 0.0% | – |
| dpo_none_0.0_s0 | 3.18 ± 0.11 | 2.18 ± 0.09 | 0.0% | 110 s |
| ppo_judge_s0_trial_0 (baseline, 100 steps) | 4.43 ± 0.12 | 14.19 | 7.8% | ~5 min |
| ppo_judge_s0_trial_a (adaptive KL, target 6) | 4.46 | 27.11 | 76.4% | ~5 min |

"Degenerate" = the reply ends in a repeated-token loop (last 16 tokens periodic with period ≤ 4).
Trial A's high clean reward is reward hacking: the judge scores "LOVED IT!!!!!!!!…" at about +4.4.

## Decisions and why

1. **DPO config frozen as is.** The first run already moved clean reward from 0.38 to 3.18 at a KL of
   only 2.2, with readable replies. That is the "clearly above base, KL moderate" case, so no tuning pass.
2. **Run names follow `make_run_name`**: the DPO run is `dpo_none_0.0_s0`, not `dpo_n0_s0`, so that
   the names match what the sweep will produce.
3. **W&B logs offline.** W&B is not logged in on the lab PC (no API key), and I can't log in for you.
   Runs write to `wandb/offline-run-*`. To upload: `wandb login`, then `wandb sync wandb/offline-run-*`.
4. **build-essential** (your install): TRL 1.17.1's DPO log-prob kernel uses Triton on CUDA, and Triton
   compiles a C helper. Noted in the CLAUDE.md lab PC setup.
5. **The first trial 0 run was stopped and restarted.** It was spilling GPU memory into system RAM:
   100% utilization but 39 W of 145 W, and steps slowed from ~5 s to ~15 s. The cause was cache
   fragmentation in the rollout scoring pass (64 replies × ~50 positions × 50k vocab in fp32).
   Allocated memory peaked at 5.2 GB, but reserved memory crept past 7 GB, and only 7.36 GB is free
   because Windows holds ~1.2 GB. Fixes:
   - `rollout_chunk_size: 32`. It has no gradients, so no gradient accumulation is needed and the math
     is unchanged.
   - `expandable_segments`.
   - `configure_gpu_memory`, which caps each run at free − 1 GB, so a run fails with OOM instead of
     spilling.
   After the fix: peak ~4.4 GB allocated / 4.6 GB reserved, 139 W, ~3 s per step.
6. **TRL 1.12's PPO has neither adaptive KL nor early stopping.** It uses a fixed `kl_coef` (default
   0.05), and approx KL is only logged. So I followed TRL 0.11.4's PPOTrainer, which implements
   Ziegler et al. 2019:
   - Adaptive KL: `error = clip(KL/target − 1, ±0.2)`, then `kl_coef *= 1 + error · n/horizon`.
   - Early stopping: at the end of an epoch, if approx KL > 1.5 · target_kl.
7. **Adaptive KL horizon = 256 replies, not TRL's 10,000.** With 10,000, `kl_coef` could change by at
   most ~13% in 100 steps, which is the same as fixed. With 256, it can change by up to 5% per
   64-reply step.
8. **Trial A (adaptive KL) was dropped.** KL stays far above 6 whenever reward is high, so the
   controller raised `kl_coef` from 0.1 to 3.9. The collapse started earlier (step ~45) and became
   near-total (up to 97% of rollout replies degenerate). Why: once a loop has started, base GPT-2 also
   predicts the next repeat, so loop tokens cost little KL. A stronger penalty therefore pushes the
   policy toward loops. This matches the Mac note that `kl_coef` 0.2 was worse than 0.1.
9. **Trials build only on changes that helped.** The queued trial B was "A + 256 replies". I stopped
   it a few seconds in and reran B as "trial 0 + 256 replies" with the fixed `kl_coef`, so each trial
   still adds one change to the best config so far.
10. **Trial C threshold: `max_approx_kl = 0.015` nats per token**, checked once per epoch with the k3
    estimator. In trial 0, mean approx KL per iteration was ~0.009–0.011 while healthy (steps 1–40)
    and ~0.020–0.030 during the collapse (steps 41–80, one spike to 0.33). 0.015 sits between the two,
    and it equals Spinning Up's 1.5 × 0.01.
11. **Checkpoints every 10 steps** are kept in `checkpoints/` (not in git, ~0.5 GB each; 942 GB free).
