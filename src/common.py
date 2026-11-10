"""Small helpers shared by data.py, evaluate.py and the trainers."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Seed every RNG we use so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_policy_tokenizer(name):
    """GPT-2 tokenizer set up for batched generation.

    GPT-2 has no pad token, so we reuse EOS. Padding goes on the left so every
    prompt ends right where generation starts.
    """
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


class Judge:
    """The gold sentiment scorer. score = logit[POSITIVE] - logit[NEGATIVE] (log-odds)."""

    def __init__(self, name, device):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        self.device = device
        # Look the label ids up instead of hard-coding them.
        label2id = self.model.config.label2id
        self.pos_id = label2id["POSITIVE"]
        self.neg_id = label2id["NEGATIVE"]

    @torch.no_grad()
    def score(self, texts, batch_size=64):
        scores = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()
            scores.extend((logits[:, self.pos_id] - logits[:, self.neg_id]).tolist())
        return scores


@torch.no_grad()
def generate_fixed_length(model, tok, prompts, n_tokens, batch_size, temperature=1.0, top_k=0, top_p=1.0):
    """Sample exactly `n_tokens` new tokens for every prompt.

    EOS is blocked until n_tokens (min_new_tokens), so every reply has the
    same length. Returns a list of (prompt_ids, response_ids) as Python lists.
    The caller is responsible for seeding beforehand.
    """
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True).to(device)
        gen = model.generate(
            **enc,
            do_sample=True,
            max_new_tokens=n_tokens,
            min_new_tokens=n_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            pad_token_id=tok.pad_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        for row in range(gen.shape[0]):
            # Drop the left padding from the prompt using the attention mask.
            mask = enc["attention_mask"][row].bool()
            prompt_ids = enc["input_ids"][row][mask].tolist()
            response_ids = gen[row, prompt_len:].tolist()
            out.append((prompt_ids, response_ids))
    return out
