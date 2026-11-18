# Label noise over seeds 0, 1 and 2: DPO vs PPO (vs the reward model)

These are the same settings as `results/noise_seed0.md`:
- **DPO:** β 0.005.
- **PPO:** kl_coef 0.3, 100 steps, with the RM score standardized.

Each seed changes which labels are flipped, the RM training, and the policy training. The data, the
pairs and the eval prompts are the same for every run.

How to read the table:
- "±" is the **std across the 3 seeds**, not the standard error over prompts.
- "Drop vs 0%" is computed per seed (that seed's 0% run minus its noisy run), then averaged.
- "Degenerate" is the worst of the 3 seeds.
- No run collapsed or stopped early.
- GRPO has only the seed-0, 0% run, so it is not in this table (see `noise_seed0.md`).

Table and plot: `python -m scripts.summarize_noise --seeds 0 1 2`. In the plot, faint dots are the
individual seeds, and error bars are the std across seeds.

![clean reward vs random noise, 3 seeds](noise_seeds012.png)

| noise | flip rate | RM val acc | method | clean reward | drop vs 0% | KL | degenerate (max) | hacking gap |
|---|---|---|---|---|---|---|---|---|
| none 0.0 | 0.000 | 0.832 | DPO | 3.62 ± 0.04 | 0.00 ± 0.00 | 3.17 | 0.0% | – |
| none 0.0 | 0.000 | 0.832 | PPO | 3.59 ± 0.12 | 0.00 ± 0.00 | 3.93 | 0.0% | 0.30 |
| random 0.1 | 0.100 | 0.811 | DPO | 3.18 ± 0.11 | 0.44 ± 0.15 | 2.19 | 0.0% | – |
| random 0.1 | 0.100 | 0.811 | PPO | 3.52 ± 0.19 | 0.07 ± 0.08 | 3.89 | 0.0% | 0.36 |
| random 0.2 | 0.200 | 0.771 | DPO | 2.67 ± 0.06 | 0.95 ± 0.03 | 1.45 | 0.0% | – |
| random 0.2 | 0.200 | 0.771 | PPO | 3.66 ± 0.10 | -0.07 ± 0.06 | 4.19 | 0.0% | 0.47 |
| random 0.3 | 0.300 | 0.693 | DPO | 1.95 ± 0.08 | 1.67 ± 0.03 | 0.75 | 0.0% | – |
| random 0.3 | 0.300 | 0.693 | PPO | 3.09 ± 0.74 | 0.50 ± 0.73 | 4.03 | 0.0% | 0.38 |
| random 0.4 | 0.400 | 0.602 | DPO | 1.26 ± 0.11 | 2.36 ± 0.09 | 0.31 | 0.2% | – |
| random 0.4 | 0.400 | 0.602 | PPO | 1.98 ± 0.89 | 1.61 ± 0.89 | 3.50 | 0.0% | 0.36 |
| hard_pair 0.3 | 0.297 | 0.761 | DPO | 2.63 ± 0.07 | 0.99 ± 0.08 | 1.39 | 0.0% | – |
| hard_pair 0.3 | 0.297 | 0.761 | PPO | 3.42 ± 0.30 | 0.17 ± 0.19 | 4.07 | 0.0% | 0.30 |
| length_bias 0.3 | 0.300 | 0.594 | DPO | 1.38 ± 0.11 | 2.24 ± 0.15 | 0.35 | 0.0% | – |
| length_bias 0.3 | 0.300 | 0.594 | PPO | 3.33 ± 0.10 | 0.26 ± 0.02 | 4.28 | 0.0% | 0.56 |

Base model: 0.38 ± 0.14 (standard error over prompts).

## What changed from seed 0 alone

1. **At 0% noise the two methods tie:** DPO 3.62 ± 0.04, PPO 3.59 ± 0.12, at KL 3.2 and 3.9.
   Seed 0 had DPO slightly ahead; over three seeds the gap is gone.
2. **PPO is still more robust on average, for every noise setting.** But it is much less predictable
   at high random noise.
   - From 0% to 20% random, PPO doesn't drop at all (−0.07 ± 0.06), while DPO loses 0.95 ± 0.03.
   - At 30% and 40% random, one seed out of three goes badly for PPO:
     - Seed 2 at 30% scores 2.24 (seeds 0 and 1: 3.52, 3.51).
     - Seed 2 at 40% scores 0.96 (seeds 0 and 1: 2.51, 2.49).

     So PPO's std across seeds is 0.74–0.89 there, against ~0.1 for DPO.
   - At 40%, PPO's mean drop (1.61 ± 0.89) overlaps DPO's (2.36 ± 0.09) within one std. "PPO is more
     robust" holds clearly up to 30% noise and only on average at 40%.
   - DPO degrades smoothly and almost linearly: about 0.6 per 10 points of noise, the same for every seed.
3. **Patterned noise: PPO is robust in every seed.**
   - `hard_pair`: PPO loses 0.17 ± 0.19, DPO 0.99 ± 0.08.
   - `length_bias`: PPO loses 0.26 ± 0.02, DPO 2.24 ± 0.15.
4. **PPO is only as good as its reward model.**
   - The seed-2 RMs are the weakest at every random noise level (clean val accuracy 0.786 / 0.718 /
     0.644 / 0.542 at 10/20/30/40%).
   - The seed-2 RM at 40% agrees more with its noisy training labels (60.4%) than with the clean ones
     (58.1%): it memorized the noise. Against it, PPO barely moves. KL is 2.2, and the RM score shifts
     only 0.36 base-std, against 1.0–1.2 for seeds 0 and 1.
   - Across the 18 PPO runs outside `length_bias`, the correlation between RM val accuracy and PPO
     clean reward is 0.87.
   - The `length_bias` RMs have low val accuracy (0.58–0.62), yet PPO does well with them. Their
     errors come from preferring the longer reply, and that can't matter when every reply is exactly
     40 tokens. Including them, the correlation is 0.68.
5. **The caveats from `noise_seed0.md` still hold, now in all seeds:**
   - DPO's KL falls with noise, to 0.31 at 40% random. It mostly moves less.
   - PPO's standardization rescales the shrinking RM, so PPO keeps pushing at full strength.
   - `length_bias` can't be exploited at a fixed reply length.
   - The reward hacking gap is positive everywhere (0.30–0.56). It is largest for `length_bias` (0.56).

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
- **Rescaling.** PPO divides the RM score by its std on base replies, which undoes the RM's shrinking
  scale under noise. DPO has nothing like that. A diagnostic without standardization is queued.
- **KL is matched only at 0% noise.**
  - Under noise, DPO's KL falls (0.31 at 40% random) while PPO's stays near 4. DPO's drop mixes
    "learned less" with "learned the wrong thing".
  - A diagnostic that raises DPO's learning rate until its KL is back near 3.1 is queued.
- **GRPO** has a single run, at 0% noise and seed 0, at 2.4× PPO's KL. A kl_coef sweep is queued.
- **Seeds.** There are three seeds; PPO's spread at 30–40% random is large (one bad seed). Seeds 3 and 4
  at 30% and 40% are queued.
- **Scope.** There is one task (IMDb sentiment) and one policy size (GPT-2 small, 124M). The judge is
  both the labeler and the clean metric, so "clean reward" measures agreement with that one classifier.

## Queued checks (2026-11-18, results will be added here)

- **Seeds 3 and 4 at 30% and 40% random:** RMs, PPO and DPO, because PPO's mean there rests on one bad
  seed in three.
- **PPO without reward standardization at 0%, 20% and 40% random, seed 0.** The raw-score kl_coef is
  calibrated at 0% to match the standardized run's KL (3.73), then kept fixed.
- **DPO matched-KL diagnostic at 30% and 40% random, 3 seeds.** It raises the learning rate until the
  KL is back near 3.1. It is a diagnostic only: the main protocol keeps the settings frozen at 0%.
- **GRPO kl_coef sweep at 0% noise, seed 0**, to find the setting whose final KL is near 3.3.
