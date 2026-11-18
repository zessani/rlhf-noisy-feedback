"""Reward model (RM) for PPO and GRPO: learn to score text from the (noisy) preference pairs.

The RM is a GPT-2-small sequence classifier with one output (num_labels=1),
initialized from `gpt2` (never from the judge), reading prompt + reply as text,
like the judge does. It is trained with the Bradley-Terry loss:

    P(chosen beats rejected) = sigmoid(r(chosen) - r(rejected))
    loss = -log sigmoid(r(chosen) - r(rejected)),   averaged over pairs

Tokenization (also used whenever the RM scores text later): the policy's GPT-2
tokenizer, right padding with EOS as the pad token, and no EOS appended. The
classifier reads the score at the last non-pad token.

Usage:
    python -m src.reward_model                                   # 0% noise, seed 0
    python -m src.reward_model --noise_type random --noise_rate 0.1 --seed 1
    python -m src.reward_model --smoke                           # tiny data, few steps, no W&B

Outputs:
    checkpoints/rm_<noise_type>_<noise_rate>_s<seed>/   the trained RM + tokenizer (not in git)
    results/rm_<...>/run_config.json, train_log.json, noise_stats.json, eval_metrics.json
        noise_stats.json: the measured flip rate of the training labels.
        eval_metrics.json: accuracy on the clean validation pairs, and accuracy on the
        training pairs against the noisy labels it saw and against the clean labels.
"""

import argparse
import shutil
from pathlib import Path

import torch
import wandb
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from src.common import (
    already_finished,
    configure_gpu_memory,
    get_device,
    load_config,
    read_jsonl,
    save_json,
    set_seed,
)
from src.noise import apply_noise


def load_rm_tokenizer(name: str) -> PreTrainedTokenizerBase:
    """The GPT-2 tokenizer as the RM uses it: EOS as the pad token, padding on the right.

    GPT-2's tokenizer never appends EOS by itself, so the RM never sees one.
    """
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def init_reward_model(init_model: str, tok: PreTrainedTokenizerBase, device: torch.device) -> PreTrainedModel:
    """A fresh GPT-2 classifier with one output: the pretrained trunk plus a new, random score layer."""
    rm = AutoModelForSequenceClassification.from_pretrained(init_model, num_labels=1, dtype=torch.float32)
    rm.config.pad_token_id = tok.pad_token_id  # lets the classifier find the last real token
    return rm.to(device)


def load_reward_model(rm_path: str, device: torch.device) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a trained RM and its tokenizer, set up exactly as in training. Output: (rm in eval mode, tok)."""
    tok = load_rm_tokenizer(rm_path)
    rm = AutoModelForSequenceClassification.from_pretrained(rm_path, dtype=torch.float32).to(device).eval()
    rm.config.pad_token_id = tok.pad_token_id
    return rm, tok


class RewardModel:
    """A trained RM with the same interface as the judge, so PPO can use either as its reward."""

    def __init__(self, rm_path: str, device: torch.device) -> None:
        """Load the RM and its tokenizer from rm_path (set up exactly as in training)."""
        self.rm, self.tok = load_reward_model(rm_path, device)

    def score(self, texts: list[str], batch_size: int) -> list[float]:
        """Score each text (prompt + reply). Input: N strings. Output: N scores."""
        return reward_model_scores(self.rm, self.tok, texts, batch_size)


def score_texts(rm: PreTrainedModel, tok: PreTrainedTokenizerBase, texts: list[str]) -> torch.Tensor:
    """RM scores for a batch of texts (gradients flow if enabled). Input: B texts. Output: (B,) scores."""
    device = next(rm.parameters()).device
    enc = tok(texts, padding=True, return_tensors="pt").to(device)
    return rm(**enc).logits[:, 0]  # logits: (B, 1), the score at the last non-pad token


@torch.no_grad()
def reward_model_scores(
    rm: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    texts: list[str],
    batch_size: int,
) -> list[float]:
    """Score many texts in batches, without gradients. Inputs: N texts (prompt + reply). Output: N scores."""
    scores = []
    for start in range(0, len(texts), batch_size):
        scores.extend(score_texts(rm, tok, texts[start : start + batch_size]).float().tolist())
    return scores


def bradley_terry_loss(chosen_scores: torch.Tensor, rejected_scores: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of the labels under the Bradley-Terry model.

        loss = mean over pairs of -log sigmoid(r_chosen - r_rejected)

    logsigmoid is the numerically stable form of log(sigmoid(.)).
    Inputs: chosen and rejected scores, (B,) each. Output: scalar loss.
    """
    return -nn.functional.logsigmoid(chosen_scores - rejected_scores).mean()


def pair_texts(pairs: list[dict]) -> tuple[list[str], list[str]]:
    """The full texts (prompt + reply) of each pair's chosen and rejected reply, by its "chosen" label.

    Input: N pairs. Outputs: N chosen texts, N rejected texts.
    """
    chosen, rejected = [], []
    for pair in pairs:
        text_a = pair["prompt"] + pair["response_a"]
        text_b = pair["prompt"] + pair["response_b"]
        if pair["chosen"] == "a":
            chosen.append(text_a)
            rejected.append(text_b)
        else:
            chosen.append(text_b)
            rejected.append(text_a)
    return chosen, rejected


def pairwise_accuracy(rm: PreTrainedModel, tok: PreTrainedTokenizerBase, pairs: list[dict], batch_size: int) -> float:
    """Share of pairs where the RM scores the chosen reply above the rejected one."""
    chosen, rejected = pair_texts(pairs)
    chosen_scores = reward_model_scores(rm, tok, chosen, batch_size)
    rejected_scores = reward_model_scores(rm, tok, rejected, batch_size)
    wins = sum(c > r for c, r in zip(chosen_scores, rejected_scores, strict=True))
    return wins / len(pairs)


def train_reward_model(
    rm: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    pairs: list[dict],
    rm_cfg: dict,
    max_steps: int | None,
) -> list[dict]:
    """Train the RM on the pairs with the Bradley-Terry loss (AdamW, constant learning rate).

    Each gradient step scores the chosen and rejected texts of `batch_size` pairs in one
    forward pass. The caller seeds the RNG (score-layer init and shuffling).
    Inputs: the RM, tokenizer, N pairs, the `rm` config section, a step limit (smoke
    tests; None = all epochs). Output: one log entry per `log_every` steps.
    The RM is left in train mode (dropout on); the caller switches it to eval mode.
    """
    optimizer = torch.optim.AdamW(rm.parameters(), lr=rm_cfg["learning_rate"])
    chosen, rejected = pair_texts(pairs)
    batch_size = rm_cfg["batch_size"]
    rm.train()  # dropout on while training
    log_history = []
    step = 0
    window_loss, window_correct, window_pairs = 0.0, 0, 0  # summed since the last log line
    for epoch in range(rm_cfg["num_epochs"]):
        order = torch.randperm(len(pairs)).tolist()
        for start in range(0, len(pairs), batch_size):
            rows = order[start : start + batch_size]
            scores = score_texts(rm, tok, [chosen[i] for i in rows] + [rejected[i] for i in rows])
            chosen_scores, rejected_scores = scores[: len(rows)], scores[len(rows) :]
            loss = bradley_terry_loss(chosen_scores, rejected_scores)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(rm.parameters(), rm_cfg["max_grad_norm"])
            optimizer.step()
            step += 1
            window_loss += loss.item() * len(rows)
            window_correct += (chosen_scores > rejected_scores).sum().item()
            window_pairs += len(rows)

            if step % rm_cfg["log_every"] == 0:
                entry = {
                    "step": step,
                    "epoch": epoch,
                    "loss": window_loss / window_pairs,  # mean over the pairs since the last log line
                    "accuracy": window_correct / window_pairs,  # agreement with the (noisy) labels
                }
                window_loss, window_correct, window_pairs = 0.0, 0, 0
                log_history.append(entry)
                if wandb.run is not None:
                    wandb.log({f"train/{name}": value for name, value in entry.items()}, step=step)
                print(f"step {step:4d}  epoch {epoch}  loss {entry['loss']:.4f}  accuracy {entry['accuracy']:.3f}")
            if max_steps is not None and step >= max_steps:
                return log_history
    return log_history


def make_rm_name(run_cfg: dict, smoke: bool) -> str:
    """Name of a reward model run, e.g. rm_random_0.1_s0 (prefixed smoke_ for smoke tests)."""
    name = f"rm_{run_cfg['noise_type']}_{run_cfg['noise_rate']}_s{run_cfg['seed']}"
    return f"smoke_{name}" if smoke else name


def rm_checkpoint_dir(run_cfg: dict, base_cfg: dict, smoke: bool) -> Path:
    """Where the RM for a run's noise setting and seed is saved: checkpoints/rm_<noise>_<rate>_s<seed>.

    PPO (and later GRPO) runs load the RM trained on the same noisy pairs (same noise type, rate and seed).
    """
    return Path(base_cfg["checkpoints_dir"]) / make_rm_name(run_cfg, smoke)


def parse_args() -> argparse.Namespace:
    """Command-line flags. Noise and seed flags override configs/reward_model.yaml."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reward_model.yaml")
    parser.add_argument("--base_config", default="configs/base.yaml")
    parser.add_argument("--noise_type")
    parser.add_argument("--noise_rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true", help="tiny smoke test")
    parser.add_argument("--force", action="store_true", help="retrain even if results exist")
    return parser.parse_args()


def main() -> None:
    """Train one reward model on the (noisy) training pairs, then measure its accuracy."""
    args = parse_args()
    base_cfg = load_config(args.base_config)
    run_cfg = load_config(args.config)
    for key in ("noise_type", "noise_rate", "seed"):
        if getattr(args, key) is not None:
            run_cfg[key] = getattr(args, key)
    rm_cfg = run_cfg["rm"]

    run_name = make_rm_name(run_cfg, args.smoke)
    data_dir = Path(base_cfg["smoke"]["data_dir"] if args.smoke else base_cfg["data"]["out_dir"])
    ckpt_dir = rm_checkpoint_dir(run_cfg, base_cfg, args.smoke)
    results_dir = Path(base_cfg["results_dir"]) / run_name
    if not args.force and not args.smoke and already_finished(results_dir, run_cfg):
        print(f"{run_name} already has results in {results_dir}: skipping (use --force to rerun)")
        return
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    configure_gpu_memory(base_cfg["gpu_headroom_gb"])
    set_seed(run_cfg["seed"])
    device = get_device()
    print(f"run={run_name} data={data_dir}")

    clean_pairs = read_jsonl(data_dir / "train_pairs.jsonl")
    pairs, noise_stats = apply_noise(clean_pairs, run_cfg["noise_type"], run_cfg["noise_rate"], run_cfg["seed"])
    print(f"noise: {noise_stats}")
    save_json(results_dir / "noise_stats.json", noise_stats)

    tok = load_rm_tokenizer(base_cfg["policy_model"])  # the policy's tokenizer
    rm = init_reward_model(rm_cfg["init_model"], tok, device)
    report_to = base_cfg["smoke"]["report_to"] if args.smoke else base_cfg["report_to"]
    if report_to == "wandb":
        wandb.init(project=base_cfg["wandb_project"], name=run_name, config=run_cfg)
    max_steps = base_cfg["smoke"]["max_steps"] if args.smoke else None
    log_history = train_reward_model(rm, tok, pairs, rm_cfg, max_steps)
    rm.eval()  # dropout off from here on
    rm.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))

    batch_size = rm_cfg["eval_batch_size"]
    metrics = {
        "run_name": run_name,
        "val_accuracy": pairwise_accuracy(rm, tok, read_jsonl(data_dir / "val_pairs.jsonl"), batch_size),
        "train_accuracy_noisy_labels": pairwise_accuracy(rm, tok, pairs, batch_size),
        "train_accuracy_clean_labels": pairwise_accuracy(rm, tok, clean_pairs, batch_size),
    }
    if wandb.run is not None:
        wandb.run.summary.update({f"eval/{name}": value for name, value in metrics.items() if name != "run_name"})
        wandb.finish()

    save_json(results_dir / "run_config.json", {"run": run_cfg, "base": base_cfg})
    save_json(results_dir / "train_log.json", log_history)
    save_json(results_dir / "eval_metrics.json", metrics)  # written last: its presence marks the run finished
    print(metrics)


if __name__ == "__main__":
    main()
