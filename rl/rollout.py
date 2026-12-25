"""Remote CUDA rollout worker (FR-703, S7-3).

Generates `group_size` samples per prompt with an optional canonical
rl-lora-v0 adapter (manual torch LoRA injection, no peft needed).

Input JSON via --input (/dev/stdin over ssh):
  {model_dir, adapter_b64|null, lora_r, lora_alpha, lora_targets,
   prompts: [{prompt_id, prompt, answer}], group_size, max_new_tokens,
   temperature, top_p, seed}
Output: a single stdout line `__RL_RESULT__ <json>` with samples
  [{prompt_id, completion, parsed, parse_ok, reward}], timings and device.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import lora_torch

_INT_RE = re.compile(r"-?\d+")


def _read_input():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/dev/stdin")
    args = ap.parse_args()
    with open(args.input, "r") as f:
        return json.load(f)


def _last_int(text):
    ms = _INT_RE.findall(text or "")
    if not ms:
        return None, False
    return int(ms[-1]), True


def _emit(obj):
    sys.stdout.write("__RL_RESULT__ " + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    spec = _read_input()
    t0 = time.monotonic()
    model_dir = os.path.expanduser(spec["model_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    model = model.to(device)
    model.eval()
    adapter_b64 = spec.get("adapter_b64")
    if adapter_b64:
        adapter = lora_torch.load_adapter_b64(adapter_b64)
        lora_torch.inject_lora(
            model,
            adapter=adapter,
            r=int(spec.get("lora_r", 8)),
            alpha=int(spec.get("lora_alpha", 16)),
            targets=tuple(spec.get("lora_targets", lora_torch.DEFAULT_TARGETS)),
        )
    load_ms = int((time.monotonic() - t0) * 1000)

    group_size = int(spec.get("group_size", 4))
    max_new = int(spec.get("max_new_tokens", 8))
    temperature = float(spec.get("temperature", 0.8))
    top_p = float(spec.get("top_p", 0.95))
    seed = int(spec.get("seed", 7))

    t1 = time.monotonic()
    samples = []
    prompts = spec["prompts"]
    for idx, p in enumerate(prompts):
        answer = int(p["answer"])
        for g in range(group_size):
            torch.manual_seed(seed + idx * 100 + g)
            enc = tok(p["prompt"], return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new,
                    pad_token_id=tok.eos_token_id,
                )
            comp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            parsed, parse_ok = _last_int(comp)
            samples.append({
                "prompt_id": p["prompt_id"],
                "completion": comp,
                "parsed": parsed,
                "parse_ok": parse_ok,
                "reward": 1.0 if (parse_ok and parsed == answer) else 0.0,
            })
    gen_ms = int((time.monotonic() - t1) * 1000)
    _emit({
        "ok": True,
        "worker": "rollout-cuda",
        "backend": "cuda" if device == "cuda" else "cpu",
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "load_ms": load_ms,
        "gen_ms": gen_ms,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
        "n_prompts": len(prompts),
        "n_samples": len(samples),
        "samples": samples,
    })


if __name__ == "__main__":
    main()
