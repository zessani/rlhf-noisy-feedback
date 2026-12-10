# PPO vs DPO with Noisy Preference Labels

CSC 496 (Reinforcement Learning) final project, Zayyan Essani, University of Arizona, Fall 2026.

GPT-2 small is trained to write positive movie reviews with PPO (written from scratch) and DPO.
10% to 40% of the preference labels are flipped on purpose to test which method copes better with
wrong labels. Full write-up: the final report (PDF).

**Main result:** with settings fixed in advance, PPO looks more robust. That comes from PPO rescaling
its rewards. When both methods change the model by the same amount, DPO does as well or better and
is more consistent across runs.

## Setup

Python 3.13. Install PyTorch 2.15.0 first, then the rest:

```bash
pip install torch==2.15.0          # on an NVIDIA GPU: add --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements-dev.txt
python -m pytest -q                # unit tests
```



## Run

From the repo root:

```bash
python -m src.data                                   # build the preference pairs (already in data/)
python -m src.train --method dpo --noise_type random --noise_rate 0.2 --seed 0
python -m src.reward_model --noise_type random --noise_rate 0.2 --seed 0
python -m src.train --method ppo --reward rm --noise_type random --noise_rate 0.2 --seed 0
```

- Noise types: `none`, `random`, `hard_pair`, `length_bias`. Seeds 0 to 4.
- PPO needs the reward model for the same noise setting and seed, so train that first.
- Settings are in `configs/`. The matched-KL and no-rescaling runs use `configs/diagnostics/`.

## Results

- `results/`: every run's settings, training log, metrics and test replies.
- `results/noise_seeds012.md`: main results tables.
- `results/examples.md`: example replies.
- `results/figures/`: all figures, made by `python -m analysis.plots`.

## Code

| File | What it does |
|---|---|
| `src/data.py` | Builds prompts and labeled reply pairs |
| `src/noise.py` | Flips labels (random, hard pairs, length bias) |
| `src/reward_model.py` | Trains the reward model |
| `src/ppo.py` | PPO from scratch (actor-critic, GAE, clipped loss) |
| `src/grpo.py` | GRPO |
| `src/train.py` | Runs one training run (DPO, PPO or GRPO) and evaluates it |
| `src/evaluate.py` | Scores replies with the judge and measures KL |
| `analysis/plots.py` | Makes the figures |
