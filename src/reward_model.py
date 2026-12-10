"""python -m src.reward_model [--noise_type random --noise_rate 0.1] [--seed 1] [--smoke]"""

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
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def init_reward_model(init_model: str, tok: PreTrainedTokenizerBase, device: torch.device) -> PreTrainedModel:
    rm = AutoModelForSequenceClassification.from_pretrained(init_model, num_labels=1, dtype=torch.float32)
    rm.config.pad_token_id = tok.pad_token_id  # lets the classifier find the last real token
    return rm.to(device)


def load_reward_model(rm_path: str, device: torch.device) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tok = load_rm_tokenizer(rm_path)
    rm = AutoModelForSequenceClassification.from_pretrained(rm_path, dtype=torch.float32).to(device).eval()
    rm.config.pad_token_id = tok.pad_token_id
    return rm, tok


class RewardModel:
    def __init__(self, rm_path: str, device: torch.device) -> None:
        self.rm, self.tok = load_reward_model(rm_path, device)

    def score(self, texts: list[str], batch_size: int) -> list[float]:
        return reward_model_scores(self.rm, self.tok, texts, batch_size)


def score_texts(rm: PreTrainedModel, tok: PreTrainedTokenizerBase, texts: list[str]) -> torch.Tensor:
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
    scores = []
    for start in range(0, len(texts), batch_size):
        scores.extend(score_texts(rm, tok, texts[start : start + batch_size]).float().tolist())
    return scores


def bradley_terry_loss(chosen_scores: torch.Tensor, rejected_scores: torch.Tensor) -> torch.Tensor:
    """-log sigmoid(r_chosen - r_rejected), averaged over pairs."""
    return -nn.functional.logsigmoid(chosen_scores - rejected_scores).mean()


def pair_texts(pairs: list[dict]) -> tuple[list[str], list[str]]:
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
    optimizer = torch.optim.AdamW(rm.parameters(), lr=rm_cfg["learning_rate"])
    chosen, rejected = pair_texts(pairs)
    batch_size = rm_cfg["batch_size"]
    rm.train()
    log_history = []
    step = 0
    window_loss, window_correct, window_pairs = 0.0, 0, 0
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
                    "loss": window_loss / window_pairs,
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
    name = f"rm_{run_cfg['noise_type']}_{run_cfg['noise_rate']}_s{run_cfg['seed']}"
    return f"smoke_{name}" if smoke else name


def rm_checkpoint_dir(run_cfg: dict, base_cfg: dict, smoke: bool) -> Path:
    return Path(base_cfg["checkpoints_dir"]) / make_rm_name(run_cfg, smoke)


def parse_args() -> argparse.Namespace:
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

    tok = load_rm_tokenizer(base_cfg["policy_model"])
    rm = init_reward_model(rm_cfg["init_model"], tok, device)
    report_to = base_cfg["smoke"]["report_to"] if args.smoke else base_cfg["report_to"]
    if report_to == "wandb":
        wandb.init(project=base_cfg["wandb_project"], name=run_name, config=run_cfg)
    max_steps = base_cfg["smoke"]["max_steps"] if args.smoke else None
    log_history = train_reward_model(rm, tok, pairs, rm_cfg, max_steps)
    rm.eval()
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
