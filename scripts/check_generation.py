"""Sanity check: do our log-probs match the distribution we actually sample from?

The KL estimate is only valid if response_logprobs() scores replies under the
exact distribution generate() samples from. That fails if top-k/top-p is still
on, if left-padded generation breaks position ids, or if the EOS mask differs.
We compare, for a few prompts of different lengths, the log-prob of each
sampled reply as reported by generate() against response_logprobs().
generate() gets the same arguments as in eval (generation_kwargs), so a change
to the shared sampling settings is caught here too.

    python -m scripts.check_generation
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from src.common import generation_kwargs, get_device, load_config, load_policy_tokenizer, set_seed, strip_left_padding
from src.evaluate import response_logprobs

# Different lengths, so left padding actually happens.
TEST_PROMPTS = ["I", "This movie was", "Honestly, I went in with low expectations and"]
TOLERANCE = 1e-2  # nats per reply; fp32 noise is ~1e-4


def main() -> None:
    """Sample a reply per test prompt, compare both log-prob views, print PASS or FAIL."""
    cfg = load_config("configs/base.yaml")
    eval_cfg = cfg["eval"]
    device = get_device()
    tok = load_policy_tokenizer(cfg["policy_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["policy_model"], dtype=torch.float32).to(device).eval()

    enc = tok(TEST_PROMPTS, return_tensors="pt", padding=True).to(device)
    set_seed(eval_cfg["seed"])
    out = model.generate(
        **enc,
        **generation_kwargs(eval_cfg["new_tokens"], cfg["sampling"], tok.pad_token_id),
        output_scores=True,
        return_dict_in_generate=True,
    )
    prompt_len = enc["input_ids"].shape[1]
    new_tokens = out.sequences[:, prompt_len:]  # (B, R)

    # out.scores: R tensors of (B, V), the logits generate() sampled from (after processors).
    gen_logp = torch.stack([F.log_softmax(step.float(), dim=-1) for step in out.scores], dim=1)  # (B, R, V)
    gen_logp = gen_logp.gather(-1, new_tokens.unsqueeze(-1)).squeeze(-1).sum(dim=1)  # (B,)

    samples = []
    for row in range(len(TEST_PROMPTS)):
        prompt_ids = strip_left_padding(enc["input_ids"][row], enc["attention_mask"][row])
        samples.append((prompt_ids, new_tokens[row].tolist()))
    ours = response_logprobs(model, samples, tok.pad_token_id, tok.eos_token_id, eval_cfg["batch_size"])

    all_ok = True
    for row, prompt in enumerate(TEST_PROMPTS):
        error = gen_logp[row].item() - ours[row]
        all_ok = all_ok and abs(error) < TOLERANCE
        print(f"{prompt!r:50} generate={gen_logp[row].item():9.4f} ours={ours[row]:9.4f} error={error:8.5f}")
    print("PASS" if all_ok else "FAIL")
    if not all_ok:
        raise SystemExit(1)  # non-zero exit, so scripts/run_ppo.sh stops before training


if __name__ == "__main__":
    main()
