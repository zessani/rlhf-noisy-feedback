"""python -m src.train --method {ppo,grpo,dpo} [--seed N] [--noise_type T --noise_rate P] [--smoke]"""

import argparse
import os
import shutil
from pathlib import Path

import torch
import wandb
from datasets import Dataset
from transformers import AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer

from src.common import (
    already_finished,
    configure_gpu_memory,
    load_config,
    load_policy_tokenizer,
    read_jsonl,
    save_json,
    set_seed,
)
from src.evaluate import evaluate, print_summary, save_eval_results
from src.grpo import train_grpo
from src.noise import apply_noise
from src.ppo import train_ppo
from src.reward_model import rm_checkpoint_dir

METHODS = ["dpo", "ppo", "grpo"]


def make_run_name(run_cfg: dict, smoke: bool) -> str:
    if run_cfg.get("reward") == "judge":
        name = f"{run_cfg['method']}_judge_s{run_cfg['seed']}"
    else:
        name = f"{run_cfg['method']}_{run_cfg['noise_type']}_{run_cfg['noise_rate']}_s{run_cfg['seed']}"
    if run_cfg.get("tag"):
        name = f"{name}_{run_cfg['tag']}"
    return f"smoke_{name}" if smoke else name


def pairs_to_preference_rows(pairs: list[dict]) -> list[dict]:
    rows = []
    for pair in pairs:
        if pair["chosen"] == "a":
            chosen, rejected = pair["response_a"], pair["response_b"]
        else:
            chosen, rejected = pair["response_b"], pair["response_a"]
        rows.append({"prompt": pair["prompt"], "chosen": chosen, "rejected": rejected})
    return rows


def strip_trailing_eos(example: dict, eos_id: int) -> dict:
    for key in ("chosen_ids", "rejected_ids"):
        if example[key] and example[key][-1] == eos_id:
            example[key] = example[key][:-1]
    return example


def check_no_trailing_eos(dataset: Dataset, eos_id: int) -> None:
    for key in ("chosen_ids", "rejected_ids"):
        for ids in dataset[key]:
            if ids[-1] == eos_id:
                raise ValueError(f"A {key} entry still ends in EOS after strip_trailing_eos.")


def build_dpo_config(run_cfg: dict, base_cfg: dict, ckpt_dir: Path, run_name: str, smoke: bool) -> DPOConfig:
    report_to = base_cfg["smoke"]["report_to"] if smoke else base_cfg["report_to"]
    max_steps = base_cfg["smoke"]["max_steps"] if smoke else -1  # -1 = use num_train_epochs
    return DPOConfig(
        output_dir=str(ckpt_dir),
        run_name=run_name,
        seed=run_cfg["seed"],
        bf16=torch.cuda.is_available(),  # bf16 on the RTX 5060; fp32 on the Mac
        report_to=report_to,
        max_steps=max_steps,
        save_strategy="no",
        # Must stay False: precomputing would score the dataset before we strip EOS.
        precompute_ref_log_probs=False,
        **run_cfg["dpo"],
    )


def train_dpo(run_cfg: dict, base_cfg: dict, pairs: list[dict], ckpt_dir: Path, run_name: str, smoke: bool) -> list:
    tok = load_policy_tokenizer(base_cfg["policy_model"])
    policy = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"])
    ref = AutoModelForCausalLM.from_pretrained(base_cfg["policy_model"])

    trainer = DPOTrainer(
        model=policy,
        ref_model=ref,
        args=build_dpo_config(run_cfg, base_cfg, ckpt_dir, run_name, smoke),
        train_dataset=Dataset.from_list(pairs_to_preference_rows(pairs)),
        processing_class=tok,
    )
    trainer.train_dataset = trainer.train_dataset.map(strip_trailing_eos, fn_kwargs={"eos_id": tok.eos_token_id})
    check_no_trailing_eos(trainer.train_dataset, tok.eos_token_id)
    trainer.train()
    trainer.save_model(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    return trainer.state.log_history


def save_run_files(out_dir: Path, run_cfg: dict, base_cfg: dict, log_history: list) -> None:
    save_json(out_dir / "run_config.json", {"run": run_cfg, "base": base_cfg})
    save_json(out_dir / "train_log.json", log_history)


def log_eval_to_wandb(metrics: dict) -> None:
    if wandb.run is None:
        return
    keys = [
        "clean_reward_mean",
        "clean_reward_se",
        "kl_mean",
        "kl_se",
        "degenerate_frac",
        "rm_score_mean",
        "rm_score_shift",
        "clean_reward_shift",
        "reward_hacking_gap",
    ]
    wandb.run.summary.update({f"eval/{k}": metrics[k] for k in keys if metrics[k] is not None})
    wandb.finish()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--config", help="run config (default: configs/<method>.yaml)")
    parser.add_argument("--base_config", default="configs/base.yaml")
    parser.add_argument("--reward", choices=["judge", "rm"], help="PPO reward (default: from the config)")
    parser.add_argument("--noise_type")
    parser.add_argument("--noise_rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true", help="tiny Mac smoke test")
    parser.add_argument(
        "--force",
        action="store_true",
        help="rerun even if results exist: deletes this run's checkpoints and starts from scratch",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = load_config(args.base_config)
    run_cfg = load_config(args.config or f"configs/{args.method}.yaml")
    for key in ("reward", "noise_type", "noise_rate", "seed"):
        if getattr(args, key) is not None:
            run_cfg[key] = getattr(args, key)
    if run_cfg.get("reward") == "judge" and run_cfg["noise_type"] != "none":
        raise ValueError("The judge as reward uses no labels, so label noise does not apply: use --reward rm.")

    run_name = make_run_name(run_cfg, args.smoke)
    data_dir = Path(base_cfg["smoke"]["data_dir"] if args.smoke else base_cfg["data"]["out_dir"])
    ckpt_dir = Path(base_cfg["checkpoints_dir"]) / run_name
    results_dir = Path(base_cfg["results_dir"]) / run_name
    if not args.force and not args.smoke and already_finished(results_dir, run_cfg):
        print(f"{run_name} already has results in {results_dir}: skipping (use --force to rerun)")
        return
    start_over = args.force or args.smoke
    if start_over and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    configure_gpu_memory(base_cfg["gpu_headroom_gb"])
    os.environ["WANDB_PROJECT"] = base_cfg["wandb_project"]  # read by the HF W&B integration
    set_seed(run_cfg["seed"])
    print(f"run={run_name} data={data_dir}")

    pairs = read_jsonl(data_dir / "train_pairs.jsonl")
    if run_cfg["method"] == "dpo":
        pairs, noise_stats = apply_noise(pairs, run_cfg["noise_type"], run_cfg["noise_rate"], run_cfg["seed"])
        print(f"noise: {noise_stats}")
        save_json(results_dir / "noise_stats.json", noise_stats)
        log_history = train_dpo(run_cfg, base_cfg, pairs, ckpt_dir, run_name, args.smoke)
    else:
        prompts = [pair["prompt"] for pair in pairs]  # PPO and GRPO only use the prompts (the RM saw the labels)
        if run_cfg["method"] == "ppo":
            log_history = train_ppo(run_cfg, base_cfg, prompts, ckpt_dir, run_name, args.smoke, resume=not start_over)
        else:
            log_history = train_grpo(run_cfg, base_cfg, prompts, ckpt_dir, run_name, args.smoke)
    save_run_files(results_dir, run_cfg, base_cfg, log_history)

    n_eval = base_cfg["smoke"]["n_eval_prompts"] if args.smoke else None
    eval_prompts = data_dir / "eval_prompts.jsonl"
    rm_dir = str(rm_checkpoint_dir(run_cfg, base_cfg, args.smoke)) if run_cfg.get("reward") == "rm" else None
    metrics, rows = evaluate(
        str(ckpt_dir), base_cfg, reward_model_path=rm_dir, n_prompts=n_eval, eval_prompts_path=eval_prompts
    )
    save_eval_results(results_dir, metrics, rows)
    log_eval_to_wandb(metrics)
    print_summary(metrics)


if __name__ == "__main__":
    main()
