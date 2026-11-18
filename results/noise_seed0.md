# Label noise, seed 0: DPO vs PPO (vs the reward model), plus GRPO at 0%

**Provisional until Zayyan reviews it.** One seed. "±" is the standard error over the 500 eval prompts,
not over seeds. Seeds 1 and 2 are running (see STATUS.md).

Settings (decision 25, matched KL at 0% noise):
- **DPO:** β 0.005, lr 5e-6, 2 epochs, trained on the noisy pairs.
- **PPO:** trained against the RM of the same noise setting, with the RM score standardized on base replies.
  kl_coef 0.3, 100 steps.
- **GRPO:** 0% only, same RM and settings as PPO, 32 prompts × 8 replies.

The base model scores 0.38 ± 0.14. Table: `python -m scripts.summarize_noise`.

![clean reward vs random noise](noise_seed0.png)

| noise | flip rate | RM val acc | method | clean reward | drop vs 0% | KL | degenerate | hacking gap |
|---|---|---|---|---|---|---|---|---|
| none 0.0 | 0.000 | 0.820 | DPO | 3.58 ± 0.10 | 0.00 | 3.08 | 0.0% | – |
| none 0.0 | 0.000 | 0.820 | PPO | 3.47 ± 0.11 | 0.00 | 3.73 | 0.0% | 0.22 |
| none 0.0 | 0.000 | 0.820 | GRPO | 3.50 ± 0.11 | 0.00 | 9.12 | 0.0% | 0.26 |
| random 0.1 | 0.100 | 0.820 | DPO | 3.29 ± 0.10 | 0.29 | 2.17 | 0.0% | – |
| random 0.1 | 0.100 | 0.820 | PPO | 3.31 ± 0.12 | 0.16 | 3.53 | 0.0% | 0.26 |
| random 0.2 | 0.200 | 0.784 | DPO | 2.62 ± 0.12 | 0.96 | 1.45 | 0.0% | – |
| random 0.2 | 0.200 | 0.784 | PPO | 3.62 ± 0.11 | -0.14 | 4.29 | 0.0% | 0.47 |
| random 0.3 | 0.300 | 0.712 | DPO | 1.88 ± 0.13 | 1.70 | 0.74 | 0.0% | – |
| random 0.3 | 0.300 | 0.712 | PPO | 3.52 ± 0.12 | -0.04 | 4.70 | 0.0% | 0.52 |
| random 0.4 | 0.400 | 0.628 | DPO | 1.13 ± 0.14 | 2.45 | 0.22 | 0.2% | – |
| random 0.4 | 0.400 | 0.628 | PPO | 2.51 ± 0.13 | 0.97 | 3.95 | 0.0% | 0.33 |
| hard_pair 0.3 | 0.294 | 0.754 | DPO | 2.60 ± 0.12 | 0.98 | 1.43 | 0.0% | – |
| hard_pair 0.3 | 0.294 | 0.754 | PPO | 3.08 ± 0.12 | 0.39 | 3.64 | 0.0% | 0.17 |
| length_bias 0.3 | 0.300 | 0.620 | DPO | 1.50 ± 0.14 | 2.08 | 0.39 | 0.0% | – |
| length_bias 0.3 | 0.300 | 0.620 | PPO | 3.24 ± 0.12 | 0.23 | 3.87 | 0.0% | 0.51 |

Column notes:
- "RM val acc" is the reward model's accuracy on the 500 clean validation pairs.
- The hacking gap is (RM score shift) − (clean score shift). Each shift is measured in base-reply standard deviations.
- No run collapsed or stopped early. Degenerate replies are 0% everywhere, except 0.2% (1 reply) for DPO at 40%.

## What the numbers say (seed 0)

1. **PPO-vs-RM holds up far better than DPO, for every kind of noise.**
   - At 30% random noise, PPO loses nothing (−0.04), while DPO loses 1.70 of its 3.20 gain over base.
   - At 40%, PPO loses 0.97 and DPO loses 2.45.
   - With the two patterned noises at a ~30% flip rate:
     - `hard_pair`: PPO loses 0.39, DPO 0.98.
     - `length_bias`: PPO loses 0.23, DPO 2.08.
2. **PPO's clean reward at 20% and 30% (3.62, 3.52) is above its 0% run (3.47).** That is within noise.
   The difference is about 1 standard error of a difference of two means (√2 × 0.11 ≈ 0.16). Seeds 1–2
   will tell. Read it as "flat up to 30%", not "noise helps".
3. **Patterned vs random at the same ~30% flip rate:**
   - For DPO, `length_bias` (1.50) is worse than random 0.3 (1.88), and `hard_pair` (2.60) is milder.
   - For PPO, both patterned settings are somewhat worse than random 0.3 (3.08 and 3.24 vs 3.52).
   - `hard_pair` is mild for DPO because its flips sit on pairs the judge found close, which carry
     little signal anyway. It still hurts PPO. My guess (not tested): the RM loses resolution on close
     calls, which is where PPO's replies are compared.

## Caveats that change how to read the table

- **The runs are not at matched KL once there is noise.**
  - DPO's KL falls from 3.08 at 0% noise to 0.22 at 40%: conflicting labels cancel, so the policy barely moves.
  - PPO's KL stays at 3.5–4.7.
  - So much of DPO's drop is "moved less", not "moved the wrong way" (decision 30). Even at 40%,
    DPO's clean reward (1.13) is still above base.
- **Our reward standardization is a big part of why PPO is robust.**
  - The RM's std on base replies shrinks as noise grows:

    | noise | none | random 0.1 | random 0.2 | random 0.3 | random 0.4 | hard_pair | length_bias |
    |---|---|---|---|---|---|---|---|
    | RM std | 2.53 | 1.56 | 1.00 | 0.64 | 0.40 | 0.81 | 0.75 |

    A noisier RM is less confident, so its scores bunch together.
  - PPO divides by that std, so it pushes with the same strength at every noise level, and kl_coef keeps
    its meaning. Without this, the 40% RM would act like a kl_coef about 6× larger, and PPO would also
    "move less".
  - DPO has no such rescaling: its implicit reward is tied to the labels and β.
  - So the comparison is "PPO with a rescaled RM" vs "DPO with fixed β", which is what we chose to test.
    It should be stated in the report.
- **Why a noisy RM still works:**
  - Random flips partly average out when the RM is trained. At 30% noise, the RM agrees more with the clean
    labels (71.8%) than with the noisy labels it was trained on (64.9%) (decision 29).
  - After rescaling, PPO follows the direction of the RM's ranking, and that direction survives noise
    better than its accuracy suggests.
- **`length_bias` is a weaker test for PPO than it looks.**
  - Rollouts and eval are always exactly 40 tokens, so the RM's "longer is better" preference cannot be exploited.
  - We checked text length within those 40 tokens: mean reply length is 176 characters for base, 182 for PPO
    at 0%, and 184 for PPO under `length_bias`. Not exploited either.
  - What hurts PPO here is only the weaker sentiment signal in that RM (63% clean agreement).
  - With variable-length generation, this setting would likely be much worse for PPO.
- **The reward hacking gap is positive everywhere (0.17 to 0.52).** The RM always overstates progress:
  - It is largest for random 0.3 (0.52) and `length_bias` (0.51).
  - It is smallest for `hard_pair` (0.17).
  - It drops at 40% random (0.33), because both shifts are smaller there.
- **GRPO (0% only):** clean reward 3.50 at KL 9.12, versus PPO's 3.47 at 3.73. Not at matched KL (decision 32).
