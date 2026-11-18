# Robustness of LLM alignment to noisy human feedback

CS 496 (RL) final project, Zayyan Essani. Solo.

## The question
Human preference labels are noisy. Which alignment method holds up best: PPO, GRPO, or DPO?
Does the answer change when the noise is realistic (patterned) instead of random?

## Setup (locked, do not change without asking)
- Policy: `lvwerra/gpt2-imdb` (GPT-2 small, 124M).
- Judge / gold scorer: `lvwerra/distilbert-imdb`. Labels: 0 = NEGATIVE, 1 = POSITIVE.
  - **Judge score = log-odds = logit[POSITIVE] − logit[NEGATIVE].** Used for pair labels, hard_pair gaps, and eval. Never probabilities.
  - The judge scores the full text: prompt + response.
- Data: `stanfordnlp/imdb`. `<br />` tags replaced with spaces. Prompt = first k words of a review, k uniform in [2, 8].
- Splits (all prompt sets are disjoint, all built once with data seed 0):
  - Train: 5,000 prompts from the train split (pairs used by DPO / RM; prompts used by PPO / GRPO).
  - RM validation: 500 more prompts from the train split, with **clean** labels, to measure RM accuracy.
  - Eval: 500 fixed prompts from the test split. Never train on them.
- Preference pairs: 2 completions per prompt from the base policy. Each completion has its own length, uniform in [20, 60] tokens (EOS suppressed, so length is exact). The judge picks the higher-scoring one as "chosen".
- Pairs are generated **once** and saved in `data/` (committed). Every run uses the same pairs. Seeds vary the noise and training only.
- Methods:
  - PPO: train a reward model on the (noisy) pairs, then PPO against it.
    - **Our own minimal PPO** (TRL 1.17.1 has no PPO): rollouts, value head, GAE, clipped policy loss, per-token KL penalty in the reward. Lives in `src/ppo.py`.
    - Validate it first with the judge as the reward (the upper-bound run). Only then plug in the RM.
    - Design (in `src/ppo.py`): value head = one linear layer on the shared GPT-2 trunk; reward = judge log-odds at the last token − `kl_coef` × per-token log-ratio to the frozen base model; rollouts use the eval reply length and sampling settings.
    - PPO runs in **fp32 with dropout off** (model in eval mode), not bf16: the ratio and the KL penalty are differences of log-probs, and the rollout and the update must see the same distribution. GPT-2 small fits in 8 GB at fp32.
    - `reward: judge` in `configs/ppo.yaml` selects the upper-bound run; it is named `ppo_judge_s<seed>` (no noise part, since it uses no labels).
    - Hyperparameters in `configs/ppo.yaml` are initial guesses: tune once on the lab PC, then freeze.
    - **Known issue (Mac, 60-step trials, seed 0, 2026-11-14): not stable past ~35 steps.** Reward reaches ~4.7 by step 20–30 at KL ~11–14, then on strongly negative prompts replies collapse into one repeated word ("stupid stupid…"), and KL jumps past 20. A loop is nearly free in KL (base GPT-2 also continues a repeated word) while the judge is at its floor (~−5) anyway, and the value head under-predicts those states, so loop tokens get positive advantages. `kl_coef` 0.2 made it worse. Fix or stop early before the 300-step run.
  - GRPO: same reward model, TRL `GRPOTrainer`.
    - Later idea (not now): once PPO works, implement GRPO in the same loop for a fairer comparison.
  - DPO: TRL `DPOTrainer` on the (noisy) pairs. Also a from-scratch DPO loss, checked against TRL.
    - TRL 1.17.1 always appends EOS to chosen/rejected (no option to disable). Our replies are cut mid-text and eval blocks EOS, so `src/train.py` strips that trailing EOS from the tokenized dataset after building the trainer (verified: 0 EOS tokens in completion masks of real batches). Keep `precompute_ref_log_probs=False`, since that would run before the strip. The from-scratch DPO must match this (no EOS).
    - Hyperparameters in `configs/dpo.yaml` are initial guesses: tune once at 0% noise on the lab PC, then freeze for every noise setting.
  - Upper bound: PPO with the judge itself as the reward (no RM).
- Reward model: GPT-2-small sequence classifier (`num_labels=1`) **initialized from `gpt2`, never from the judge**. Same tokenizer as the policy.

## Noise (preference labels only, never eval)
- `random`: flip a fraction p of labels, p in {0, 0.1, 0.2, 0.3, 0.4}.
- `hard_pair`: flip with probability `sigmoid(-gap / T)` where gap = |score_a − score_b| (a Bradley–Terry-style noisy labeler). T found by bisection so the mean flip rate is 0.3.
- `length_bias`: on a fraction f of pairs the labeler prefers the longer reply. f is calibrated so the **measured** flip rate is 0.3.
- Every run logs its measured flip rate.

Total: 7 noise settings × 3 methods × 3 seeds = 63 runs (+ 21 reward models, shared by PPO and GRPO).

## Evaluation (identical for every run)
- 500 eval prompts, eval seed fixed, batch size fixed, fp32 models.
- Generation: exactly 40 new tokens (`min_new_tokens = max_new_tokens = 40`), `do_sample=True`, `temperature=1.0`, `top_k=0`, `top_p=1.0`. Plain sampling is required so the KL estimate is valid. `top_k=0` must be explicit (gpt2-imdb has no generation config, so the HF default top_k=50 would apply). Pair generation uses the same sampling settings (`sampling:` in `configs/base.yaml`).
- Metrics on every run:
  - Clean reward: mean judge log-odds on the eval replies.
  - KL from base: mean over replies of Σ_t [log π(y_t | ·) − log π_ref(y_t | ·)], computed on the policy's own samples.
    - **EOS mask:** generation blocks EOS, so both policy and reference log-probs are computed with the EOS logit set to −inf (the distribution we actually sample from). Same mask in PPO's per-token KL.
    - `scripts/check_generation.py` verifies our log-probs match `generate()` exactly (error < 1e-2 nats; observed ~1e-4). Rerun it on every new machine.
    - Reference value (lab PC, full 500 eval prompts): KL(`gpt2` ‖ `gpt2-imdb`) = **15.3** (15.27 ± 0.51 nats). The ~18–19 from the Mac smoke test was a 16-prompt estimate; use 15.3.
  - RM score on the same replies (PPO / GRPO).
    - When building the RM: make `load_reward_model` in `src/evaluate.py` tokenize exactly like RM training did (padding side, whether EOS is appended).
    - Reward hacking gap (approved in principle, finalize when building the RM): RM scores have an arbitrary scale, so standardize RM score using the base model's eval replies, then compare how far RM score and clean score each moved from base.
  - Robustness = drop in clean reward relative to the same method's 0% noise run; also plot reward vs KL.
- Training curves to W&B project `rlhf-noisy-feedback`. Configs + final metrics as JSON in `results/<run_name>/`, plus the eval generations.

## Run order
0% noise first → random noise (PPO, DPO) → GRPO → patterned noise. Seed 0 for everything before seeds 1 and 2.

Build order this week (goal for Nov 16: DPO results + judge-reward PPO working):
1. DPO with TRL at 0% noise.
2. Custom PPO with the judge as reward.
3. Reward model, then PPO against it.

## Hardware
- Dev: MacBook Air M5, MPS. Only code + tiny smoke tests.
- Main runs: lab PC, RTX 5060 (8 GB), WSL2 Ubuntu 26.04, PyTorch 2.15.0+cu132. bf16 for training, small batches + grad accumulation, tmux. Never two GPU jobs at once.
  - **Keep ≥ 1 GB of GPU memory free on every run.** Windows holds ~1.2 GB, so only ~7.3 GB is usable. Under WSL2 a run that outgrows the GPU does not crash: the driver pages GPU memory to system RAM and training slows several-fold (sign: 100% util but ~40 W of 145 W). `configure_gpu_memory` (called by `src/train.py` and `src/evaluate.py`) turns on expandable segments and caps PyTorch's memory at (free at start) − `gpu_headroom_gb`, so it fails with OOM instead (or refuses to start if less than that is free). If a run hits the cap, lower the batch / chunk size (with grad accumulation where it carries gradients) rather than the headroom.
  - Measured (2026-11-17): PPO at fp32 peaks at 4.3 GB allocated / 4.6 GB reserved with `rollout_chunk_size: 32`, minibatch 16. Chunk 64 without expandable segments crept past 7 GB reserved and spilled.
- Pairs and eval numbers that go in the report come from the lab PC (sampling differs between MPS and CUDA).

## Environment
- Python 3.13, plain venv in `.venv/`, `requirements.txt` pinned.
  - Mac: Homebrew `python3.13 -m venv .venv`.
  - Lab PC (very new Ubuntu): `sudo apt update && sudo apt install -y build-essential` first (Triton, used by TRL's DPO log-prob kernel on CUDA, needs a C compiler), then `uv python install 3.13` and make the venv with that interpreter.
- torch 2.15.0 is installed separately per machine (not in requirements.txt):
  - Mac: `pip install torch==2.15.0`
  - Lab PC: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`
    (cu128 stops at torch 2.11.0; cu132 is the CUDA index with 2.15.0. Lab PC driver supports CUDA 13.3.)
- Then `pip install -r requirements-dev.txt` (runtime deps + pinned dev tools: pytest, ruff).

## Commands
- Tests: `python -m pytest -q`
- Lint + format: `ruff check --fix . && ruff format .`
- Build data (lab PC): `python -m src.data`
- Train + eval one run: `python -m src.train --method dpo [--seed 1] [--noise_type random --noise_rate 0.1]`
- PPO with the judge as reward: `python -m src.train --method ppo` (smoke: add `--smoke`)
- Lab PC, full judge-reward PPO run + eval + summary + commit + push to `lab-pc`: `bash scripts/run_ppo.sh [seed]`
- Lab PC, any list of runs, one at a time, committing + pushing `results/` after each finished one (in tmux): `bash scripts/run_queue.sh "python -m src.train ..." "python -m src.train ..."`
- Evaluate saved checkpoints (reward-vs-KL curves): `bash scripts/eval_checkpoints.sh checkpoints/<run>/step_XXXX ...` → `results/<run>_step_XXXX/`. Run it through `run_queue.sh` so the results get pushed.
  - `src/train.py` skips runs that already have `results/<run>/eval_metrics.json` (errors if their config differs), and a PPO run resumes from its newest `checkpoints/<run>/step_XXXX` (with `train_state.pt`). `--force` deletes the run's checkpoints and starts over.
- Summary table of all runs (writes `results/summary.md`): `python -m scripts.summarize_results`
- Mac smoke test: `python -m src.train --method dpo --smoke` (uses `data_smoke/`, which comes from `python -m src.data --n_train 64 --n_val 16 --n_eval 16 --out_dir data_smoke`)
- Eval only: `python -m src.evaluate --policy <dir or HF name> --run_name <name>`
- KL validity check (every new machine): `python -m scripts.check_generation`
- Git: work on the `mac` branch (not `main`) when on the Mac, and on the `lab-pc` branch when on the lab PC. Commit + push at milestones (after smoke tests pass and the subagent review is applied).
  - Merging into `main`: always fast-forward only (`git merge --ff-only`), never a merge commit or a force-push.
    - The lab PC pushes to `lab-pc` after rebasing on the latest `main`. After each finished batch of runs it may also fast-forward `main` to `lab-pc` and push `main`, but only if that is a fast-forward (`git merge-base --is-ancestor origin/main lab-pc`). If not, leave `main` for the Mac.
    - The Mac fast-forwards `main` to `lab-pc` (or `mac`), pushes, then fast-forwards `mac` to `main`.

## Code layout
```
configs/base.yaml   # fixed settings shared by every run (models, data sizes, eval generation)
configs/            # one YAML per run type; method, noise_type, noise_rate, seed
src/common.py       # config, seeding, device, jsonl IO, judge, batched generation
src/data.py         # load IMDb, make prompts, sample pairs, judge labels
src/noise.py        # apply_noise(pairs, noise_type, rate, seed)
src/reward_model.py # train RM on (noisy) pairs
src/ppo.py          # our minimal PPO (rollouts, value head, GAE, clipped loss, KL penalty)
src/train.py        # --method {ppo,grpo,dpo}
src/dpo_scratch.py  # own DPO loss (Zayyan writes it; Claude guides + reviews)
src/evaluate.py     # clean reward, KL, RM score on the 500 fixed prompts
tests/              # unit tests for the key math on tiny hand-checked inputs
scripts/check_generation.py  # verifies sampling vs log-prob consistency (KL validity)
scripts/run_ppo.sh  # lab PC: judge-reward PPO train + eval, then commit + push results
scripts/summarize_results.py  # table of clean reward and KL per run -> results/summary.md
scripts/sweep.sh    # loops over methods × noise × seeds
results/            # metrics JSON per run
analysis/plots.py   # the 3 final graphs
```
Run modules from the repo root: `python -m src.data`, `python -m src.evaluate`.

## Priorities (cut from the bottom if late)
1. Must: PPO + DPO, random noise, clean reward + KL.
2. Should: GRPO, hard_pair + length_bias, reward hacking gap, DPO from scratch.
3. Nice: Qwen3-0.6B check (DPO + GRPO, LoRA); toxicity as a second task.

## Code style (applies to all code, including what's already written)
- Simple over clever. No dense one-liners, no unnecessary abstractions or class hierarchies.
- Small functions that each do one thing, with clear names (`compute_gae`, not `proc`).
- Short docstring on every function: what it does, inputs, outputs (with tensor shapes).
- Comment the math: link each line of PPO, GAE, and the DPO loss to its equation.
- Type hints on function signatures.
- No magic numbers: settings come from `configs/`.
- No dead code, commented-out code, or unused imports.
- Format with ruff before every commit: `ruff check --fix . && ruff format .` (config in `pyproject.toml`).
- Small unit tests for the key math (GAE, PPO loss, DPO loss) on tiny hand-checked inputs, in `tests/`.
- Before committing new code, have a subagent review it for readability and simplicity.

## Rules for Claude
- TRL's API changes often. Check the installed TRL version and its source/docs before writing trainer code. Do not rely on memory.
  - Installed: TRL 1.17.1. It has `DPOTrainer`, `GRPOTrainer`, `RewardTrainer`. **It has no PPO** (`trl.experimental.ppo` was removed after 1.12.0), hence our own `src/ppo.py`.
  - TRL 1.12.0 fallback (tested 2026-11-10 in a throwaway venv, never in the main setup): `trl.experimental.ppo.PPOTrainer` runs with transformers 5.22.2 + torch 2.15.0 on a 4-step smoke test. Limits: its reward model must take the policy's token ids (so no judge-as-reward), it is marked unstable, and using it would mean pinning TRL 1.12.0 for everything. Backup only.
- Smoke-test with tiny settings on the Mac before any full run.
- Do not change eval prompts, generation settings, or the judge between runs.
- Keep code simple and commented. Zayyan needs to explain every part in interviews.
- `dpo_scratch.py`: guide and review, do not write it.
- Ask before adding dependencies or changing the setup above.
- Subagents: fine for independent pieces, research, review. Never two GPU jobs at once.
- Commits: no Co-Authored-By lines.

## Key dates
- Mon Nov 16: 3-minute mid-project presentation (needs PPO + DPO working at 0% noise).
- Final due: TBD (plan assumes ~Dec 7).
