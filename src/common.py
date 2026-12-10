import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


GB = 1e9


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_gpu_memory(headroom_gb: float) -> None:
    if not torch.cuda.is_available():
        return
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # read at the first allocation
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    cap_bytes = free_bytes - headroom_gb * GB
    if cap_bytes <= 0:
        raise RuntimeError(f"Only {free_bytes / GB:.2f} GB GPU memory free; is another GPU job still running?")
    torch.cuda.set_per_process_memory_fraction(cap_bytes / total_bytes)
    print(f"GPU memory cap: {cap_bytes / GB:.2f} GB ({free_bytes / GB:.2f} GB free, {headroom_gb} GB kept free)")


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def save_json(path: str | Path, obj: dict | list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_policy_tokenizer(name: str) -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


class Judge:
    def __init__(self, name: str, device: torch.device, max_length: int) -> None:
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        self.device = device
        self.max_length = max_length
        self.pos_id = self.model.config.label2id["POSITIVE"]
        self.neg_id = self.model.config.label2id["NEGATIVE"]

    @torch.no_grad()
    def score(self, texts: list[str], batch_size: int) -> list[float]:
        scores = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.float()  # (batch, 2)
            log_odds = logits[:, self.pos_id] - logits[:, self.neg_id]  # (batch,)
            scores.extend(log_odds.tolist())
        return scores


def generation_kwargs(n_tokens: int, sampling_cfg: dict, pad_id: int) -> dict:
    return {
        "do_sample": True,
        "max_new_tokens": n_tokens,
        "min_new_tokens": n_tokens,
        "temperature": sampling_cfg["temperature"],
        "top_k": sampling_cfg["top_k"],
        "top_p": sampling_cfg["top_p"],
        "pad_token_id": pad_id,
    }


def strip_left_padding(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> list[int]:
    return input_ids[attention_mask.bool()].tolist()


@torch.no_grad()
def generate_fixed_length(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    n_tokens: int,
    batch_size: int,
    sampling_cfg: dict,
) -> list[tuple[list[int], list[int]]]:
    device = next(model.parameters()).device
    gen_kwargs = generation_kwargs(n_tokens, sampling_cfg, tok.pad_token_id)
    samples = []
    for start in range(0, len(prompts), batch_size):
        enc = tok(prompts[start : start + batch_size], return_tensors="pt", padding=True).to(device)
        generated = model.generate(**enc, **gen_kwargs)  # (batch, padded_prompt_len + n_tokens)
        prompt_len = enc["input_ids"].shape[1]
        for row in range(generated.shape[0]):
            prompt_ids = strip_left_padding(enc["input_ids"][row], enc["attention_mask"][row])
            response_ids = generated[row, prompt_len:].tolist()
            samples.append((prompt_ids, response_ids))
    return samples


def already_finished(results_dir: Path, run_cfg: dict) -> bool:
    if not (results_dir / "eval_metrics.json").exists():
        return False
    with open(results_dir / "run_config.json") as f:
        saved_run_cfg = json.load(f)["run"]
    if saved_run_cfg != run_cfg:
        raise ValueError(f"{results_dir} has results from a different config. Rerun with --force to replace them.")
    return True
