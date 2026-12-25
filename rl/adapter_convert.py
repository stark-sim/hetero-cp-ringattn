"""Convert canonical rl-lora-v0 safetensors -> mlx_lm LoRA adapter directory.

Runs inside the MLX venv (`~/.venv-rl-mlx/bin/python rl/adapter_convert.py
--input <spec.json>`), because it needs mlx.core for safetensors IO.

Mapping (PEFT orientation -> mlx_lm layout):
  model.layers.{i}.self_attn.{proj}.lora_A (r, in)  -> ...lora_a (in, r)
  model.layers.{i}.self_attn.{proj}.lora_B (out, r) -> ...lora_b (r, out)
adapter_config.json carries num_layers / lora_parameters {keys, rank,
scale=alpha/r, dropout=0}.

Input JSON: {src_safetensors, dst_dir, num_layers, r, alpha, targets}
Output: `__RL_RESULT__ <json>` {ok, dst_dir, n_tensors}
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import mlx.core as mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    args = ap.parse_args()
    with open(args.input, "r") as f:
        spec = json.load(f)
    src = spec["src_safetensors"]
    dst = spec["dst_dir"]
    num_layers = int(spec["num_layers"])
    r = int(spec["r"])
    alpha = float(spec["alpha"])
    targets = list(spec.get("targets", ["q_proj", "k_proj", "v_proj", "o_proj"]))
    os.makedirs(dst, exist_ok=True)
    sd = mx.load(src)
    out = {}
    for i in range(num_layers):
        for proj in targets:
            ka = "model.layers.%d.self_attn.%s.lora_A" % (i, proj)
            kb = "model.layers.%d.self_attn.%s.lora_B" % (i, proj)
            if ka not in sd or kb not in sd:
                continue
            out["model.layers.%d.self_attn.%s.lora_a" % (i, proj)] = mx.contiguous(sd[ka].T)
            out["model.layers.%d.self_attn.%s.lora_b" % (i, proj)] = mx.contiguous(sd[kb].T)
    mx.save_safetensors(os.path.join(dst, "adapters.safetensors"), out)
    cfg = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": {
            "keys": ["self_attn.%s" % p for p in targets],
            "rank": r,
            "scale": float(alpha) / float(r),
            "dropout": 0.0,
        },
    }
    with open(os.path.join(dst, "adapter_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    sys.stdout.write("__RL_RESULT__ " + json.dumps({"ok": True, "dst_dir": dst, "n_tensors": len(out)}) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
