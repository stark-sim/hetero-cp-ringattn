#!/usr/bin/env python3
"""FR-701 learnability probe (runs on the learner host, sent over ssh by rl/audit.py).

Reads a JSON spec (--input): {"model_dir", "max_new_tokens", "variants": [
{"name", "prompts": [{"prompt_id", "prompt", "answer"}]}]}.
Runs greedy generation on Qwen2-0.5B for every prompt and prints one JSON line
prefixed with __RL_PROBE_JSON__ (schema rl-probe-v0).

Reward rule (mirrors rl/task.py): the LAST integer in the completion equals
a + b -> correct.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

_INT_RE = re.compile(r"-?\d+")


def _last_int(text):
    ms = _INT_RE.findall(text or "")
    if not ms:
        return None
    return int(ms[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    args = ap.parse_args()
    with open(args.input, "r") as f:
        spec = json.load(f)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = os.path.expanduser(spec["model_dir"])
    max_new = int(spec.get("max_new_tokens", 8))
    tok = AutoTokenizer.from_pretrained(model_dir)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    out_variants = []
    t_all = time.time()
    for var in spec["variants"]:
        samples = []
        n_ok = 0
        for p in var["prompts"]:
            enc = tok(p["prompt"], return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            comp = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            parsed = _last_int(comp)
            ok = parsed == int(p["answer"])
            n_ok += int(ok)
            samples.append({
                "prompt_id": p["prompt_id"],
                "prompt": p["prompt"],
                "answer": p["answer"],
                "completion": comp,
                "parsed": parsed,
                "correct": bool(ok),
            })
        n = len(samples)
        out_variants.append({
            "name": var["name"],
            "n": n,
            "n_correct": n_ok,
            "pass_rate": (float(n_ok) / n if n else 0.0),
            "samples": samples,
        })

    result = {
        "schema": "rl-probe-v0",
        "model_dir": model_dir,
        "max_new_tokens": max_new,
        "device": device,
        "elapsed_s": round(time.time() - t_all, 2),
        "variants": out_variants,
    }
    print("__RL_PROBE_JSON__" + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
