"""Arm A co-located worker (FR-703, S7-3): single-process serial loop on one GPU.

Loads the base model once, injects a fresh rl-lora-v0 LoRA, then for each step
does rollout (16 prompts x G=4, sampled) -> GRPO-lite update -> (eval every
eval_every steps, greedy 32 prompts).  Returns per-step detail (timings,
rewards, adapter sha256, samples) so the local orchestrator replays a
staleness-0 rl-event-v0 stream through the S7-2 Scheduler.

Input JSON via --input: {model_dir, train_prompts, eval_prompts, steps,
  prompts_per_step, group_size, max_new_tokens, temperature, top_p,
  eval_every, lora_r, lora_alpha, lora_targets, lr, seed}
Output: `__RL_RESULT__ <json>` {steps: [...], wall_ms, device}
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


def _last_int(text):
    ms = _INT_RE.findall(text or "")
    if not ms:
        return None, False
    return int(ms[-1]), True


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
    targets = tuple(spec.get("lora_targets", lora_torch.DEFAULT_TARGETS))
    lora_torch.inject_lora(
        model,
        adapter=None,
        r=int(spec.get("lora_r", 8)),
        alpha=int(spec.get("lora_alpha", 16)),
        targets=targets,
        seed=int(spec.get("seed", 7)),
    )
    params = lora_torch.lora_parameters(model)
    for p in params:
        p.requires_grad = True
    opt = torch.optim.AdamW(params, lr=float(spec.get("lr", 1e-4)), weight_decay=0.0)

    steps = int(spec["steps"])
    pps = int(spec["prompts_per_step"])
    group_size = int(spec["group_size"])
    max_new = int(spec.get("max_new_tokens", 8))
    temperature = float(spec.get("temperature", 0.8))
    top_p = float(spec.get("top_p", 0.95))
    eval_every = int(spec.get("eval_every", 4))
    seed = int(spec.get("seed", 7))
    max_len = int(spec.get("max_len", 128))
    train = spec["train_prompts"]
    eval_prompts = spec.get("eval_prompts") or []

    out_steps = []
    for step in range(1, steps + 1):
        batch = [train[((step - 1) * pps + j) % len(train)] for j in range(pps)]

        # rollout: pps prompts x group_size sampled completions
        tr = time.monotonic()
        model.eval()
        samples = []
        for idx, p in enumerate(batch):
            answer = int(p["answer"])
            for g in range(group_size):
                torch.manual_seed(seed + step * 1000 + idx * 10 + g)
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
                    "prompt": p["prompt"],
                    "completion": comp,
                    "parsed": parsed,
                    "parse_ok": parse_ok,
                    "reward": 1.0 if (parse_ok and parsed == answer) else 0.0,
                })
        rollout_ms = int((time.monotonic() - tr) * 1000)

        # GRPO-lite update
        tu = time.monotonic()
        adv = lora_torch.group_advantages(samples)
        rows_ids, rows_lab = lora_torch.tokenize_batch(tok, samples, max_len=max_len)
        model.train()
        loss, nonzero = lora_torch.grpo_lite_loss(model, device, rows_ids, rows_lab, adv, tok.pad_token_id)
        train_loss = float(loss.item())
        if nonzero > 0:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        update_ms = int((time.monotonic() - tu) * 1000)

        # version hash of the updated adapter
        state = lora_torch.lora_state_dict(model, targets=targets)
        _b64, adapter_sha = lora_torch.adapter_to_b64(state)

        rewards = [float(s["reward"]) for s in samples]
        train_reward_mean = round(sum(rewards) / len(rewards), 6) if rewards else 0.0

        eval_reward = None
        eval_ms = 0
        if eval_prompts and (step % eval_every == 0 or step == steps):
            te = time.monotonic()
            passed = _greedy_eval(model, tok, device, eval_prompts, max_new)
            eval_reward = round(passed / float(len(eval_prompts)), 6) if eval_prompts else 0.0
            eval_ms = int((time.monotonic() - te) * 1000)

        compact_samples = [
            {
                "prompt_id": s["prompt_id"],
                "completion": s["completion"],
                "parsed": s["parsed"],
                "parse_ok": s["parse_ok"],
                "reward": s["reward"],
            }
            for s in samples
        ]
        out_steps.append({
            "step": step,
            "n_samples": len(samples),
            "train_reward_mean": train_reward_mean,
            "train_loss": train_loss,
            "nonzero_adv": nonzero,
            "rollout_ms": rollout_ms,
            "update_ms": update_ms,
            "eval_ms": eval_ms,
            "eval_reward": eval_reward,
            "adapter_sha256": adapter_sha,
            "samples": compact_samples,
        })

    _emit({
        "ok": True,
        "worker": "colocated-cuda",
        "backend": "cuda" if device == "cuda" else "cpu",
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "steps": out_steps,
        "wall_ms": int((time.monotonic() - t0) * 1000),
    })


if __name__ == "__main__":
    main()
