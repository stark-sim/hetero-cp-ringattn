"""Remote GPU learner (FR-703, S7-3): one GRPO-lite step over a sample batch.

Stateless per call: loads base model + canonical rl-lora-v0 adapter (or fresh
LoRA for the first step), does one advantage-weighted completion-NLL update
with AdamW, optionally runs greedy eval, and returns the new adapter (base64
safetensors + sha256).

Input JSON via --input: {model_dir, adapter_b64|null, lora_r, lora_alpha,
  lora_targets, lr, seed, samples: [{prompt_id, prompt, completion, reward}],
  eval_prompts: [{prompt_id, prompt, answer}]|null, eval_max_new_tokens,
  max_len}
Output: `__RL_RESULT__ <json>` {train_loss, train_reward_mean, n_samples,
  nonzero_adv, train_ms, adapter_b64, adapter_sha256, eval_reward|null,
  eval_ms, eval_passed, eval_n}.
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


def _emit(obj):
    sys.stdout.write("__RL_RESULT__ " + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _greedy_eval(model, tok, device, eval_prompts, max_new):
    model.eval()
    n_correct = 0
    for p in eval_prompts:
        enc = tok(p["prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new,
                pad_token_id=tok.eos_token_id,
            )
        comp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ms = _INT_RE.findall(comp)
        if ms and int(ms[-1]) == int(p["answer"]):
            n_correct += 1
    return n_correct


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
    adapter_b64 = spec.get("adapter_b64")
    adapter = lora_torch.load_adapter_b64(adapter_b64) if adapter_b64 else None
    lora_torch.inject_lora(
        model,
        adapter=adapter,
        r=int(spec.get("lora_r", 8)),
        alpha=int(spec.get("lora_alpha", 16)),
        targets=tuple(spec.get("lora_targets", lora_torch.DEFAULT_TARGETS)),
        seed=int(spec.get("seed", 7)),
    )
    params = lora_torch.lora_parameters(model)
    for p in params:
        p.requires_grad = True
    opt = torch.optim.AdamW(params, lr=float(spec.get("lr", 1e-4)), weight_decay=0.0)

    samples = spec["samples"]
    adv = lora_torch.group_advantages(samples)
    rows_ids, rows_lab = lora_torch.tokenize_batch(tok, samples, max_len=int(spec.get("max_len", 128)))

    t1 = time.monotonic()
    model.train()
    loss, nonzero = lora_torch.grpo_lite_loss(model, device, rows_ids, rows_lab, adv, tok.pad_token_id)
    train_loss = float(loss.item())
    if nonzero > 0:
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    train_ms = int((time.monotonic() - t1) * 1000)

    eval_reward = None
    eval_passed = None
    eval_n = None
    eval_ms = 0
    eval_prompts = spec.get("eval_prompts")
    if eval_prompts:
        t2 = time.monotonic()
        eval_passed = _greedy_eval(model, tok, device, eval_prompts, int(spec.get("eval_max_new_tokens", 8)))
        eval_n = len(eval_prompts)
        eval_reward = round(eval_passed / float(eval_n), 6) if eval_n else 0.0
        eval_ms = int((time.monotonic() - t2) * 1000)

    state = lora_torch.lora_state_dict(model, targets=tuple(spec.get("lora_targets", lora_torch.DEFAULT_TARGETS)))
    new_b64, new_sha = lora_torch.adapter_to_b64(state)
    rewards = [float(s["reward"]) for s in samples]
    _emit({
        "ok": True,
        "worker": "learner-cuda",
        "backend": "cuda" if device == "cuda" else "cpu",
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "n_samples": len(samples),
        "train_reward_mean": round(sum(rewards) / len(rewards), 6) if rewards else 0.0,
        "train_loss": train_loss,
        "nonzero_adv": nonzero,
        "train_ms": train_ms,
        "adapter_sha256": new_sha,
        "adapter_b64": new_b64,
        "eval_reward": eval_reward,
        "eval_passed": eval_passed,
        "eval_n": eval_n,
        "eval_ms": eval_ms,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    })


if __name__ == "__main__":
    main()
