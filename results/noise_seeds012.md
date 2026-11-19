# Label noise over seeds 0 to 4 (where available): DPO vs PPO (vs the reward model)

Main protocol: the same settings as `results/noise_seed0.md`, frozen at 0% noise:
- **DPO:** β 0.005.
- **PPO:** kl_coef 0.3, 100 steps, with the RM score standardized.

Seeds:
- Random 0%, 30% and 40% have 5 seeds (0 to 4). The other settings have 3 seeds (0 to 2). The `n`
  column shows it.
- Each seed changes which labels are flipped, the RM training, and the policy training. The data, the
  pairs and the eval prompts are the same for every run.

How to read the table:
- "±" is the **std across the seeds that finished** (`n`), not the standard error over prompts.
- "Drop vs 0%" is computed per seed (that seed's 0% run minus its noisy run), then averaged.
- "Degenerate" is the **worst seed**.
- GRPO is not in this table (see the GRPO section below).

Table and plot: `python -m scripts.summarize_noise --seeds 0 1 2 3 4`. In the plot, faint dots are the
individual seeds, and error bars are the std across seeds.

![clean reward vs random noise, seeds 0-4](noise_seeds01234.png)

| noise | flip rate | RM val acc | method | n | clean reward | drop vs 0% | KL | degenerate (max) | hacking gap |
|---|---|---|---|---|---|---|---|---|---|
| none 0.0 | 0.000 | 0.837 | DPO | 5 | 3.61 ± 0.04 | 0.00 ± 0.00 | 3.15 | 0.0% | – |
| none 0.0 | 0.000 | 0.837 | PPO | 5 | 3.75 ± 0.25 | 0.00 ± 0.00 | 4.14 | 0.0% | 0.40 |
| random 0.1 | 0.100 | 0.811 | DPO | 3 | 3.18 ± 0.11 | 0.44 ± 0.15 | 2.19 | 0.0% | – |
| random 0.1 | 0.100 | 0.811 | PPO | 3 | 3.52 ± 0.19 | 0.07 ± 0.08 | 3.89 | 0.0% | 0.36 |
| random 0.2 | 0.200 | 0.771 | DPO | 3 | 2.67 ± 0.06 | 0.95 ± 0.03 | 1.45 | 0.0% | – |
| random 0.2 | 0.200 | 0.771 | PPO | 3 | 3.66 ± 0.10 | -0.07 ± 0.06 | 4.19 | 0.0% | 0.47 |
| random 0.3 | 0.300 | 0.695 | DPO | 5 | 1.89 ± 0.11 | 1.72 ± 0.10 | 0.69 | 0.0% | – |
| random 0.3 | 0.300 | 0.695 | PPO | 5 | 3.12 ± 0.55 | 0.63 ± 0.56 | 4.17 | 0.2% | 0.41 |
| random 0.4 | 0.400 | 0.592 | DPO | 5 | 1.17 ± 0.15 | 2.44 ± 0.12 | 0.27 | 0.2% | – |
| random 0.4 | 0.400 | 0.592 | PPO | 5 | 1.97 ± 0.64 | 1.79 ± 0.69 | 6.21 | 27.6% | 1.52 |
| hard_pair 0.3 | 0.297 | 0.761 | DPO | 3 | 2.63 ± 0.07 | 0.99 ± 0.08 | 1.39 | 0.0% | – |
| hard_pair 0.3 | 0.297 | 0.761 | PPO | 3 | 3.42 ± 0.30 | 0.17 ± 0.19 | 4.07 | 0.0% | 0.30 |
| length_bias 0.3 | 0.300 | 0.594 | DPO | 3 | 1.38 ± 0.11 | 2.24 ± 0.15 | 0.35 | 0.0% | – |
| length_bias 0.3 | 0.300 | 0.594 | PPO | 3 | 3.33 ± 0.10 | 0.26 ± 0.02 | 4.28 | 0.0% | 0.56 |

Base model: 0.38 ± 0.14 (standard error over prompts).

Notes on the table:
- **One PPO run collapsed:** 40% random, seed 4. The collapse rule stopped it at step 47 (KL 17, 28%
  looping replies). It is kept in the mean. That is why this row has a high KL (6.21), a high degenerate
  rate (27.6%) and a high hacking gap (1.52).
- **The 0% KL match is only approximate.** PPO's KL at 0% is higher than DPO's: 4.14 vs 3.15 over 5 seeds.

## Overall reading (provisional)

- **Under the frozen settings, PPO looks more robust.** At 40% random it loses 1.79 ± 0.69, DPO 2.44 ±
  0.12. At 30% random: PPO 0.63 ± 0.56, DPO 1.72 ± 0.10.
- **Both ablations say this is mainly about how far each method moves under noise.**
  - Fixed-scale PPO (seed 0): its KL shrinks like DPO's, and its clean reward falls below frozen DPO's.
  - DPO at matched KL: it loses at most 0.19 up to 30% random.
- **At matched KL, DPO is as robust as PPO or more, and steadier across seeds.** The exception is
  `length_bias`: DPO 2.95, PPO 3.33.
- This is provisional. The matched-KL learning rates were picked on seed 0 only.

## What changed from seed 0 alone

1. **At 0% noise the two methods are close:** DPO 3.61 ± 0.04, PPO 3.75 ± 0.25 (5 seeds). PPO is
   slightly ahead, but at a higher KL (4.14 vs 3.15) and with a larger spread. Seed 0 had DPO slightly
   ahead.
2. **Under the frozen settings, PPO is still more robust on average, for every noise setting.** But it is much less predictable
   at high random noise.
   - From 0% to 20% random, PPO doesn't drop at all (−0.07 ± 0.06), while DPO loses 0.95 ± 0.03.
   - At 30% and 40% random, some PPO seeds go badly:
     - Seed 2 at 30% scores 2.24 (seeds 0 and 1: 3.52, 3.51).
     - Seed 2 at 40% scores 0.96 (seeds 0 and 1: 2.51, 2.49).
     - Seeds 3 and 4 (clean reward at 0% / 30% / 40%): PPO s3 4.08 / 3.42 / 1.78; PPO s4 3.92 / 2.94 /
       2.10 (s4 at 40% is the collapsed run).
     - DPO s3 3.55 / 1.87 / 1.03; DPO s4 3.61 / 1.73 / 1.03.

     So PPO's std across seeds is 0.55 at 30% and 0.64 at 40%, against 0.11 and 0.15 for DPO.
   - At 30% random, PPO's mean drop is 0.63 ± 0.56 and DPO's is 1.72 ± 0.10. At 40%, PPO's mean drop
     (1.79 ± 0.69) overlaps DPO's (2.44 ± 0.12) within one std. "PPO is more robust" holds clearly up to
     30% noise and only on average at 40%.
   - DPO degrades smoothly and almost linearly: about 0.6 per 10 points of noise (2.44 at 40%), the same
     for every seed.
3. **Patterned noise: PPO is robust in every seed** (3 seeds).
   - `hard_pair`: PPO loses 0.17 ± 0.19, DPO 0.99 ± 0.08.
   - `length_bias`: PPO loses 0.26 ± 0.02, DPO 2.24 ± 0.15.
4. **PPO is only as good as its reward model.**
   - RM val accuracy for seeds 3 and 4 (0% / 30% / 40%): s3 0.840 / 0.704 / 0.582; s4 0.850 / 0.690 /
     0.570. At 40%, seed 2's RM (0.542) is still the weakest of the five seeds.
   - The seed-2 RMs are the weakest at every random noise level among seeds 0 to 2 (clean val accuracy
     0.786 / 0.718 / 0.644 / 0.542 at 10/20/30/40%).
   - The seed-2 RM at 40% agrees more with its noisy training labels (60.4%) than with the clean ones
     (58.1%): it memorized the noise. Against it, PPO barely moves. KL is 2.2, and the RM score shifts
     only 0.36 base-std, against 1.0–1.2 for seeds 0 and 1.
   - The next two correlations are computed on the 3-seed runs only (seeds 0 to 2), not on seeds 3 and 4.
   - Across the 18 PPO runs outside `length_bias`, the correlation between RM val accuracy and PPO
     clean reward is 0.87.
   - The `length_bias` RMs have low val accuracy (0.58–0.62), yet PPO does well with them. Their
     errors come from preferring the longer reply, and that can't matter when every reply is exactly
     40 tokens. Including them, the correlation is 0.68.
5. **The caveats from `noise_seed0.md` still hold, now in all seeds:**
   - DPO's KL falls with noise, to 0.27 at 40% random. It mostly moves less.
   - PPO's standardization rescales the shrinking RM, so PPO keeps pushing at full strength.
   - `length_bias` can't be exploited at a fixed reply length.
   - The reward hacking gap is positive everywhere (0.30–0.56, and 1.52 at 40% random, where the
     collapsed run is included). It is largest for `length_bias` (0.56) among the non-collapsed settings.

## Second protocol: DPO at matched KL (provisional)

The main protocol freezes DPO's settings at 0% noise. Under noise, DPO's KL falls (0.27 at 40% random),
so it moves less than PPO. This second protocol gives DPO the same step size instead. It sits beside
the main protocol and does not replace it.

Rule:
- Per noise setting, take the DPO learning rate whose **seed-0 KL is closest to 3.1**.
- The choice uses KL only, never clean reward.
- Then run seeds 0 to 2 at that learning rate. β 0.005 and 2 epochs are unchanged.
- The rule is in code: `scripts/summarize_noise.py`, `choose_matched_lr`.

Chosen learning rates (seed-0 KL in brackets): random 10%: 6.0e-6 (3.10); 20%: 7.0e-6 (2.82);
30%: 1.1e-5 (3.25); 40%: 1.8e-5 (2.85); `hard_pair`: 8.0e-6 (3.39); `length_bias`: 2.8e-5 (3.22).
Frozen lr at 0%: 5e-6. For `length_bias`, the first grid reached only KL 1.96 at 2e-5, so 2.4e-5, 2.8e-5
and 3.2e-5 were added before the choice.

Table (3-seed means, KL in brackets is min–max over seeds, `n` = seeds):

| noise | DPO frozen: clean / KL | DPO lr (picked on seed-0 KL) | DPO matched KL: clean / KL | PPO: clean / KL |
|---|---|---|---|---|
| none 0.0 | 3.62 ± 0.04 / 3.17 (3.08-3.24), n=3 | 5e-06 (frozen) | 3.62 ± 0.04 / 3.17 (3.08-3.24), n=3 | 3.59 ± 0.12 / 3.93 (3.73-4.03), n=3 |
| random 0.1 | 3.18 ± 0.11 / 2.19 (2.08-2.32), n=3 | 6.0e-6 | 3.56 ± 0.04 / 3.10 (2.87-3.32), n=3 | 3.52 ± 0.19 / 3.89 (3.53-4.23), n=3 |
| random 0.2 | 2.67 ± 0.06 / 1.45 (1.45-1.47), n=3 | 7.0e-6 | 3.43 ± 0.02 / 2.86 (2.67-3.10), n=3 | 3.66 ± 0.10 / 4.19 (4.14-4.29), n=3 |
| random 0.3 | 1.95 ± 0.08 / 0.75 (0.70-0.82), n=3 | 1.1e-5 | 3.51 ± 0.02 / 3.39 (3.25-3.56), n=3 | 3.09 ± 0.74 / 4.03 (2.71-4.70), n=3 |
| random 0.4 | 1.26 ± 0.11 / 0.31 (0.22-0.37), n=3 | 1.8e-5 | 3.01 ± 0.22 / 4.01 (2.85-5.21), n=3 | 1.98 ± 0.89 / 3.50 (2.22-4.33), n=3 |
| hard_pair 0.3 | 2.63 ± 0.07 / 1.39 (1.33-1.43), n=3 | 8.0e-6 | 3.66 ± 0.04 / 3.43 (3.22-3.67), n=3 | 3.42 ± 0.30 / 4.07 (3.64-4.39), n=3 |
| length_bias 0.3 | 1.38 ± 0.11 / 0.35 (0.30-0.39), n=3 | 2.8e-5 | 2.95 ± 0.09 / 3.25 (3.22-3.29), n=3 | 3.33 ± 0.10 / 4.28 (3.87-4.85), n=3 |

Reading:
- **DPO loses at most 0.19 from 0% (3.62) up to 30% random** (matched clean 3.56 / 3.43 / 3.51), and
  none on `hard_pair` (3.66).
- **At 40% random DPO loses 0.61** (3.01) and on `length_bias` 0.67 (2.95).
- **Seed spread is small:** std at most 0.22.
- **Against PPO (3 seeds):** DPO is ahead at 30% random (3.51 vs 3.09), 40% (3.01 vs 1.98) and
  `hard_pair` (3.66 vs 3.42). PPO is ahead at 20% (3.66 vs 3.43) and on `length_bias` (3.33 vs 2.95).
  At 10% they tie (3.56 vs 3.52).
- `length_bias` is where PPO stays ahead. Its length-biased RM's preference is constant at a fixed reply
  length, so it acts as a weaker sentiment signal.

## PPO without per-RM standardization (fixed scale, seed 0)

Every RM score is divided by the 0% RM's std (2.529, seed 0) instead of its own. Run at 20% and 40%
random, seed 0. The 0% run would be identical to the main one, so it was not repeated.

| noise | PPO standardized: clean / KL | PPO fixed scale: clean / KL | DPO frozen: clean / KL |
|---|---|---|---|
| 20% | 3.62 / 4.29 | 1.76 / 1.70 | 2.62 / 1.45 |
| 40% | 2.51 / 3.95 | 0.66 / 1.21 | 1.13 / 0.22 |

Reading:
- Without per-RM standardization, PPO's KL shrinks with noise like DPO's (4.29 to 1.70 at 20%, 3.95 to
  1.21 at 40%).
- Its clean reward falls below frozen DPO's (1.76 vs 2.62 at 20%, 0.66 vs 1.13 at 40%).
- **Most of PPO's robustness in the main protocol comes from the rescaling.**
- One seed only.

## GRPO: reported at 0% noise only (provisional)

GRPO puts the KL in a separate k3 loss term (`kl_loss_coef`), not in the reward. A sweep at 0% noise,
seed 0, 150 steps, was run first. The gate for noise runs was: final KL within 1 nat of 3.3, clean
reward at least 3.0, no collapse, and KL no longer rising. It failed, and Zayyan decided (2026-11-19)
to add one more sweep point (1.0) and then report GRPO at 0% only, with no noise runs.

| kl_loss_coef | final KL | clean reward | KL rise over the last 20 steps |
|---|---|---|---|
| 0.05 | 41.48 | 5.04 | 2.96 |
| 0.15 | 26.24 | 4.11 | 1.31 |
| 0.4 | 6.23 | 2.73 | 0.23 |
| 1.0 | 1.82 | 1.45 | 0.12 |

See `figures/fig4_reward_vs_kl_zero_noise.png`.

- **The sweep brackets the target, so KL 3.3 is reachable.** It needs a `kl_loss_coef` between 0.4
  (KL 6.2) and 1.0 (KL 1.8).
- **The reward there is too low.** The two runs on either side score 1.45 and 2.73, and the 0.4 run at
  step 50 (KL 4.13) scores 2.30. DPO and PPO against the same RM score 3.18–4.08 at KL 2.2–4.7. A run
  at KL 3.3 would land near 2, below the 3.0 gate. That is interpolated, not run.
- **No GRPO noise runs were made.** GRPO is not in the noise tables or figures 1–3.

Why GRPO could not hold the KL target with good reward (likely explanation, not tested separately):
- **KL control is all-or-nothing.** A weak KL loss (0.05, 0.15) never stops the drift: KL is still
  rising at step 150 (26 and 41 nats). A KL loss strong enough to stop it (1.0) also stops learning.
  KL levels off at 1.8, and the clean reward stays at 1.45.
- **The reward signal never weakens.** GRPO divides each group's 8 rewards by their own std, so the
  advantages always have size about 1. That holds even when the replies in a group differ very little.
  - The KL loss is small next to them. At 0.4 and step 150 it adds 0.4 × 0.14 ≈ 0.06 per token.
  - The balance between the two terms then hinges on the coefficient, which makes the KL very
    sensitive to it (6.2 at 0.4, 1.8 at 1.0).
  - In PPO the KL penalty is part of the reward, in the same units as the score. Once more KL no
    longer buys more score, the advantage of moving further goes to zero, and the KL levels off
    (3.2–3.8 between steps 50 and 100).
- **GRPO spends KL less efficiently.** There is no value head, so every token of a reply gets the same
  advantage, and tokens that don't affect the score drift too. At KL 6.5 GRPO's mean RM score in
  training is 5.6. PPO reaches 6.2 at KL 3.6.

## Why β is 0.005 (and kl_coef 0.3)

The rule is matched KL at 0% noise (decision 25, accepted by Zayyan on 2026-11-18):
- With DPO's lr (5e-6) and epochs (2) fixed, a lower β lets DPO move further, but only up to a point.
  KL rises from 2.18 at β 0.1 to 3.00 at β 0.01 and 3.08 at β 0.005, and then levels off
  (`results/frontier.md`).
- DPO can't reach the original 4-nat target. So the target became the highest KL DPO reaches cleanly:
  3.08, at β 0.005.
- PPO's kl_coef 0.3 (standardized reward, 100 steps) lands closest to it: 3.30 with the judge as reward,
  3.73 against the 0% RM.

## Limitations

- **`length_bias` cannot be exploited at a fixed 40-token reply length, by either method.**
  - Every PPO rollout and every eval reply is exactly 40 tokens, so neither policy can win by writing
    longer replies.
  - For PPO, the length-biased RM's preference for long replies is constant across rollouts. Only its
    weaker sentiment signal matters (63% agreement with the clean labels on its own training pairs).
  - DPO trains on the pairs themselves, whose replies have 20–60 tokens. The flipped pairs still teach
    it to prefer the longer, lower-sentiment reply, but it can't show that preference as length at
    eval. For DPO, `length_bias` acts as a structured label flip, not as an exploitable bias.
  - Character length doesn't move either. Seed-0 mean reply length: base 176, PPO 0% 182, PPO
    `length_bias` 184, DPO `length_bias` 179.
  - Testing a real length bias would need variable-length generation (EOS allowed, a length cap). That
    changes the eval protocol.
- **Rescaling (checked, one seed).** PPO divides the RM score by its std on base replies, which undoes
  the RM's shrinking scale under noise. The fixed-scale ablation (seed 0, 20% and 40% random) shows
  most of PPO's robustness comes from this. It has one seed and two noise levels.
- **KL matching (checked, provisional).** The matched-KL protocol gives DPO a step size like PPO's.
  - The learning rate was picked on seed 0 only, so DPO's KL varies across seeds (for example 40%:
    2.85–5.21).
  - PPO's KL is about 0.9 nats above DPO's even at matched settings.
  - So "matched" is approximate, and part of any gap may be a leftover KL difference.
- **GRPO (0% only).** A 4-point `kl_loss_coef` sweep plus the earlier KL-in-reward runs, all seed 0.
  There are no noise runs, so GRPO is not compared under noise.
- **Seeds.** Random 0%, 30% and 40% have 5 seeds. All other settings, the matched-KL protocol and
  the fixed-scale ablation have 3 seeds or fewer. PPO's spread at 30–40% random is still large (std
  0.55 and 0.64), and the 40% mean includes one collapsed run.
- **Scope.** There is one task (IMDb sentiment) and one policy size (GPT-2 small, 124M). The judge is
  both the labeler and the clean metric, so "clean reward" measures agreement with that one classifier.

Nothing is queued.
