"""Local MPS/MLX rollout worker (FR-703, S7-3) using mlx_lm on Apple Silicon.

Runs inside the MLX venv (`~/.venv-rl-mlx/bin/python rl/rollout_mlx.py --input
<spec.json>`), unlike the CUDA workers it is invoked locally (no ssh).

Input JSON: {model_dir, adapter_dir|null, prompts: [{prompt_id, prompt,
  answer}], group_size, max_new_tokens, temperature, top_p, seed}
Output: `__RL_RESULT__ <json>` {samples: [{prompt_id, completion, parsed,
  parse_ok, reward}], timings, backend: "mps", runtime: "mlx_lm"}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

_INT_RE = re.compile(r"-?\d+")


def _last_int(text):
    ms = _INT_RE.findall(text or "")
    if not ms:
        return None, False
    return int(ms[-1]), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    args = ap.parse_args()
    with open(args.input, "r") as f:
        spec = json.load(f)
    t0 = time.monotonic()
    model_dir = os.path.expanduser(spec["model_dir"])
    adapter_dir = spec.get("adapter_dir") or None
    if adapter_dir:
        model, tok = load(model_dir, adapter_path=adapter_dir)
    else:
        model, tok = load(model_dir)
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
            mx.random.seed(seed + idx * 100 + g)
            sampler = make_sampler(temp=temperature, top_p=top_p)
            comp = generate(
                model,
                tok,
                prompt=p["prompt"],
                max_tokens=max_new,
                sampler=sampler,
                verbose=False,
            )
            parsed, parse_ok = _last_int(comp)
            samples.append({
                "prompt_id": p["prompt_id"],
                "completion": comp,
                "parsed": parsed,
                "parse_ok": parse_ok,
                "reward": 1.0 if (parse_ok and parsed == answer) else 0.0,
            })
    gen_ms = int((time.monotonic() - t1) * 1000)
    sys.stdout.write("__RL_RESULT__ " + json.dumps({
        "ok": True,
        "worker": "rollout-mlx",
        "backend": "mps",
        "runtime": "mlx_lm",
        "device": "Apple Silicon (MLX)",
        "adapter_dir": adapter_dir or "",
        "load_ms": load_ms,
        "gen_ms": gen_ms,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
        "n_prompts": len(prompts),
        "n_samples": len(samples),
        "samples": samples,
    }, ensure_ascii=False) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
