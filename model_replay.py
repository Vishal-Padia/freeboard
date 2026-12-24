"""Compare incremental generation with full-sequence scoring at fixed weights."""

import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


@torch.inference_mode()
def run():
    torch.manual_seed(1)
    torch.set_num_threads(2)
    print(f"Loading tokenizer and weights for {MODEL}@{REVISION}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 6 + 1? Answer briefly."}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt",
    )
    sequence = prompt
    step_input = prompt
    cache = None
    draws = []
    print("Generating up to 16 tokens with top-20 sampling", flush=True)
    for _ in range(16):
        output = model(step_input, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        values, support = output.logits[0, -1].topk(20)
        probabilities = values.softmax(dim=0)
        index = torch.multinomial(probabilities, 1).item()
        token = support[index].item()
        draws.append((token, support, probabilities[index].log().item()))
        step_input = support[index].reshape(1, 1)
        sequence = torch.cat((sequence, step_input), dim=1)
        if token == tokenizer.eos_token_id:
            break

    print(f"Replaying {len(draws)} saved tokens in one forward pass", flush=True)
    logits = model(sequence, use_cache=False).logits[0]
    max_gap = 0.0
    for offset, (token, support, sampled) in enumerate(draws):
        row = logits[prompt.shape[1] - 1 + offset]
        replayed = (row[token] - row[support].logsumexp(dim=0)).item()
        gap = abs(replayed - sampled)
        print(json.dumps(dict(token=token, sampled_logp=sampled, replayed_logp=replayed)))
        if not math.isfinite(gap):
            raise ValueError("Nonfinite replay gap")
        max_gap = max(max_gap, gap)
    print(f"tokens={len(draws)} max_abs_logprob_gap={max_gap:.8g}")
    print("completion =", repr(tokenizer.decode(sequence[0, prompt.shape[1]:])))
    if max_gap > 1e-4:
        raise ValueError("Fixed-weight replay exceeded the 1e-4 log-probability tolerance")
