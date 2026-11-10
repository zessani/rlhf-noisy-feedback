"""Sanity check: are eval samples drawn from the model's true distribution?

For the KL estimate to be valid, generation must sample from the raw model
(no top-k / top-p / repetition penalty), and left-padded batched generation
must give the same distribution as teacher forcing. We check both at once:
the log-prob of each sampled token as reported by generate() must equal the
log-prob we recompute with response_logprobs() (right padding, one forward pass).

    python -m scripts.check_generation
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from src.common import get_device, load_config, load_policy_tokenizer, set_seed
from src.evaluate import response_logprobs


def main():
    cfg = load_config("configs/base.yaml")
    e = cfg["eval"]
    device = get_device()
    tok = load_policy_tokenizer(cfg["policy_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["policy_model"], dtype=torch.float32).to(device).eval()

    # Prompts of different lengths, so left padding actually happens.
    prompts = ["I", "This movie was", "Honestly, I went in with low expectations and"]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    set_seed(0)
    out = model.generate(
        **enc,
        do_sample=True,
        max_new_tokens=e["new_tokens"],
        min_new_tokens=e["new_tokens"],
        temperature=e["temperature"],
        top_k=e["top_k"],
        top_p=e["top_p"],
        pad_token_id=tok.pad_token_id,
        output_scores=True,
        return_dict_in_generate=True,
    )
    prompt_len = enc["input_ids"].shape[1]
    new_tokens = out.sequences[:, prompt_len:]

    # Log-probs as seen by generate (after any logits processors).
    gen_logp = torch.stack([F.log_softmax(s.float(), dim=-1) for s in out.scores], dim=1)
    gen_logp = gen_logp.gather(-1, new_tokens.unsqueeze(-1)).squeeze(-1)

    # Log-probs from the raw model (teacher forcing, right padding).
    # min_new_tokens sets the EOS logit to -inf, so generate's distribution is
    # the raw one renormalized without EOS. Expected diff = -sum_t log(1 - p_eos(t)):
    # >= 0 and tiny if GPT-2-imdb rarely wants to stop. A large diff means
    # top-k/top-p is still on, or left padding broke the position ids.
    samples = []
    for row in range(len(prompts)):
        mask = enc["attention_mask"][row].bool()
        samples.append((enc["input_ids"][row][mask].tolist(), new_tokens[row].tolist()))
    tf_logp = response_logprobs(model, samples, tok.pad_token_id, batch_size=8)

    for row, prompt in enumerate(prompts):
        # Exact expected diff: -sum_t log(1 - p_eos(t)) from the raw model.
        p, r = samples[row]
        ids = torch.tensor([p + r], device=device)
        probs = F.softmax(model(ids).logits.float()[0, len(p) - 1 : len(p) - 1 + len(r)], dim=-1)
        expected = -torch.log1p(-probs[:, tok.eos_token_id]).sum().item()
        diff = gen_logp[row].sum().item() - tf_logp[row]
        print(f"{prompt!r:50} diff={diff:7.4f} expected={expected:7.4f} error={diff - expected:8.5f}")
    print("PASS if every |error| < 0.01")


if __name__ == "__main__":
    main()
