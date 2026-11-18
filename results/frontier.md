# Reward vs KL frontier: PPO (judge reward) and DPO, seed 0, 0% noise

**Provisional until Zayyan reviews it.**

Every row is an eval on the 500 fixed prompts. Each run has a single seed, so "±" is the standard
error over prompts, not over seeds. Plot: `results/frontier.png`
(`python -m scripts.plot_frontier`).

- **PPO.** Judge reward, standardized: (score − 0.366) / 3.248, where 0.366 and 3.248 are the
  judge's mean and std on one base reply per training prompt. Each run is 150 steps, evaluated
  at steps 50, 100 and 150.
- **DPO.** Clean labels, 2 epochs. Only β changes between runs; lr 5e-6 and the epochs stay fixed.

![frontier](frontier.png)

| method | setting | step | clean reward | KL from base | degenerate |
|---|---|---|---|---|---|
| PPO | kl_coef 0.04 | 50 | 4.91 ± 0.07 | 11.79 ± 0.19 | 0.0% |
| PPO | kl_coef 0.04 | 100 | 5.10 ± 0.04 | 10.45 ± 0.18 | 1.8% |
| PPO | kl_coef 0.04 | 150 | 5.11 ± 0.03 | 10.97 ± 0.32 | 0.0% |
| PPO | kl_coef 0.07 | 50 | 4.75 ± 0.07 | 8.64 ± 0.16 | 0.0% |
| PPO | kl_coef 0.07 | 100 | 4.79 ± 0.07 | 8.87 ± 0.19 | 0.0% |
| PPO | kl_coef 0.07 | 150 | 4.88 ± 0.04 | 7.76 ± 0.17 | 0.8% |
| PPO | kl_coef 0.11 | 50 | 4.10 ± 0.10 | 6.02 ± 0.14 | 0.0% |
| PPO | kl_coef 0.11 | 100 | 4.45 ± 0.08 | 6.27 ± 0.16 | 0.0% |
| PPO | kl_coef 0.11 | 150 | 4.55 ± 0.07 | 6.10 ± 0.15 | 0.0% |
| PPO | kl_coef 0.18 | 50 | 3.67 ± 0.11 | 4.35 ± 0.12 | 0.0% |
| PPO | kl_coef 0.18 | 100 | 3.88 ± 0.10 | 4.67 ± 0.14 | 0.0% |
| PPO | kl_coef 0.18 | 150 | 4.02 ± 0.09 | 4.83 ± 0.14 | 0.0% |
| PPO | kl_coef 0.3 | 50 | 2.92 ± 0.12 | 2.77 ± 0.10 | 0.0% |
| PPO | kl_coef 0.3 | 100 | 3.28 ± 0.11 | 3.30 ± 0.12 | 0.0% |
| PPO | kl_coef 0.3 | 150 | 3.25 ± 0.11 | 3.25 ± 0.11 | 0.0% |
| DPO | beta 0.1 | end | 3.18 ± 0.11 | 2.18 ± 0.09 | 0.0% |
| DPO | beta 0.05 | end | 3.46 ± 0.10 | 2.61 ± 0.10 | 0.0% |
| DPO | beta 0.03 | end | 3.50 ± 0.10 | 2.78 ± 0.10 | 0.0% |
| DPO | beta 0.02 | end | 3.53 ± 0.10 | 2.83 ± 0.10 | 0.0% |
| DPO | beta 0.01 | end | 3.60 ± 0.10 | 3.00 ± 0.11 | 0.0% |

## Did PPO's reward flatten by step 100?

"Still rising" means the training reward, averaged over 20 iterations (5,120 replies), went up by
more than 0.05 between steps 91–110 and steps 131–150. The eval change from step 100 to 150 is
shown next to it as a check.

| kl_coef | training reward, steps 91–110 → 131–150 | eval reward, step 100 → 150 | verdict |
|---|---|---|---|
| 0.04 | 5.08 → 5.11 (+0.03) | 5.10 → 5.11 | flattened |
| 0.07 | 4.81 → 4.90 (+0.09) | 4.79 → 4.88 | still rising, slowly |
| 0.11 | 4.44 → 4.56 (+0.12) | 4.45 → 4.55 | still rising, slowly |
| 0.18 | 3.99 → 4.09 (+0.10) | 3.88 → 4.02 | still rising, slowly |
| 0.3 | 3.31 → 3.33 (+0.02) | 3.28 → 3.25 | flattened |

No run collapsed. The most loops at any training step was 2.7%, for kl_coef 0.04. The collapse stop
(20% over 10 iterations) never fired.

## Operating point (by the matched-KL rule)

1. **The KL target.** DPO cannot reach 4 nats with lr and epochs fixed. Lowering β from 0.1 to 0.005
   moves its KL only from 2.18 to 3.08, and the curve flattens below 3.1. So the target is the
   highest KL DPO reaches cleanly: **3.08 nats (β 0.005, 0% degenerate)**.
2. **PPO.** The kl_coef whose final KL is closest to 3.08 is **0.3**, at **KL 3.25** (0.18 lands at
   4.83). Its reward had flattened by step 100, so the rule gives **100 steps**. At step 100, KL is
   3.30 and clean reward is 3.28 ± 0.11.
3. **Chosen:** `kl_coef 0.3`, 100 steps, standardized reward (`configs/ppo.yaml`, and copied to
   `configs/grpo.yaml`), and `β 0.005` (`configs/dpo.yaml`).
4. **Final KLs:**
   - DPO 3.08 ± 0.11.
   - PPO 3.30 ± 0.12 at step 100, which is the setting used from here on. It was 3.25 ± 0.11 at
     step 150.

## What stands out

- **At matched KL, DPO is ahead.**
  - DPO: 3.58 ± 0.10 at KL 3.08.
  - PPO: 3.28 ± 0.11 at KL 3.30.
  - The gap is about 0.3, roughly two standard errors. It is a single seed.
  - This matches the raw-reward PPO table from this afternoon (`results/ppo_vs_dpo_kl.md`): DPO uses
    its KL budget more efficiently at low KL.
- **PPO goes much further.** Clean reward reaches 5.1 at KL 11, and it stays loop-free with the
  standardized reward.
- **DPO's KL is capped by its training budget, not by β.** Below β ≈ 0.01 the reward and the KL stop
  changing: 2 epochs at lr 5e-6 cap how far DPO moves. Going further would need more epochs or a
  higher lr, which the plan keeps fixed.
- **Standardizing the reward was harmless.** A standardized kl_coef of 0.03 corresponds to the old
  raw 0.1. Both runs end near KL 11 with reward 5.1–5.3.
