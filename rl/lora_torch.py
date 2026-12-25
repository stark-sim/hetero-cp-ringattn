"""Canonical rl-lora-v0 LoRA for Qwen2 in plain torch (no peft dependency).

Remote learner / rollout / colocated scripts import this module (uploaded next
to them via rl.remote.run_python_stdin extra_files).  Adapter state dict keys:

  model.layers.{i}.self_attn.{proj}.lora_A   shape (r, in_features)   float32
  model.layers.{i}.self_attn.{proj}.lora_B   shape (out_features, r)  float32

Forward delta: y = base(x) + (alpha / r) * (x @ A^T) @ B^T (PEFT orientation).
The MLX converter (rl/adapter_convert.py) transposes these into mlx_lm layout.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_FORMAT = "rl-lora-v0"
DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    """Frozen base Linear + trainable low-rank delta (float32 LoRA weights)."""

    def __init__(self, base: nn.Linear, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_A = nn.Parameter(lora_a)
        self.lora_B = nn.Parameter(lora_b)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x.float() @ self.lora_A.t()) @ self.lora_B.t()
        return out + (self.scale * delta).to(out.dtype)


def inject_lora(
    model: nn.Module,
    adapter: Dict[str, torch.Tensor] = None,
    r: int = 8,
    alpha: int = 16,
    targets: Sequence[str] = DEFAULT_TARGETS,
    seed: int = 7,
) -> nn.Module:
    """Replace the target projections of every decoder layer with LoRALinear."""
    scale = float(alpha) / float(r)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        for proj in targets:
            base = getattr(attn, proj)
            if isinstance(base, LoRALinear):
                continue
            out_f, in_f = base.weight.shape
            dev = base.weight.device
            key_a = "model.layers.%d.self_attn.%s.lora_A" % (i, proj)
            key_b = "model.layers.%d.self_attn.%s.lora_B" % (i, proj)
            if adapter is not None:
                a = adapter[key_a].to(device=dev, dtype=torch.float32).clone()
                b = adapter[key_b].to(device=dev, dtype=torch.float32).clone()
            else:
                a = torch.empty((int(r), in_f), dtype=torch.float32)
                nn.init.kaiming_uniform_(a, a=5 ** 0.5, generator=gen)
                a = a.to(dev)
                b = torch.zeros((out_f, int(r)), dtype=torch.float32, device=dev)
            setattr(attn, proj, LoRALinear(base, a, b, scale))
    return model


def lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for n, p in model.named_parameters() if ".lora_A" in n or ".lora_B" in n]


def lora_state_dict(model: nn.Module, targets: Sequence[str] = DEFAULT_TARGETS) -> Dict[str, torch.Tensor]:
    state: Dict[str, torch.Tensor] = {}
    for i, layer in enumerate(model.model.layers):
        for proj in targets:
            mod = getattr(layer.self_attn, proj)
            if isinstance(mod, LoRALinear):
                state["model.layers.%d.self_attn.%s.lora_A" % (i, proj)] = (
                    mod.lora_A.detach().to("cpu", torch.float32).contiguous()
                )
                state["model.layers.%d.self_attn.%s.lora_B" % (i, proj)] = (
                    mod.lora_B.detach().to("cpu", torch.float32).contiguous()
                )
    return state


def adapter_to_bytes(state: Dict[str, torch.Tensor]) -> bytes:
    from safetensors.torch import save

    return save({k: v.contiguous() for k, v in state.items()})


def adapter_to_b64(state: Dict[str, torch.Tensor]) -> Tuple[str, str]:
    raw = adapter_to_bytes(state)
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


def load_adapter_b64(b64: str) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load

    return load(base64.b64decode(b64))


def group_advantages(samples: List[Dict[str, object]]) -> List[float]:
    """GRPO-lite group-relative advantage by prompt_id (std==0 -> all zero)."""
    groups: Dict[str, List[int]] = {}
    for i, s in enumerate(samples):
        groups.setdefault(str(s["prompt_id"]), []).append(i)
    adv = [0.0] * len(samples)
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        rewards = [float(samples[i]["reward"]) for i in idxs]
        mean = sum(rewards) / len(rewards)
        var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
        std = var ** 0.5
        if std <= 1e-6:
            continue
        for i in idxs:
            adv[i] = (float(samples[i]["reward"]) - mean) / (std + 1e-4)
    return adv


def tokenize_batch(tok, samples: List[Dict[str, object]], max_len: int = 128) -> Tuple[List[List[int]], List[List[int]]]:
    """Tokenize prompt + completion; labels mask the prompt part with -100."""
    rows_ids: List[List[int]] = []
    rows_lab: List[List[int]] = []
    for s in samples:
        p_ids = tok(str(s["prompt"]))["input_ids"]
        c_ids = tok(str(s["completion"]), add_special_tokens=False)["input_ids"]
        ids = (p_ids + c_ids)[:max_len]
        lab = ([-100] * len(p_ids) + c_ids)[:max_len]
        rows_ids.append(ids)
        rows_lab.append(lab)
    return rows_ids, rows_lab


def grpo_lite_loss(
    model: nn.Module,
    device: str,
    rows_ids: List[List[int]],
    rows_lab: List[List[int]],
    adv: List[float],
    pad_id: int,
) -> Tuple[torch.Tensor, int]:
    """Advantage-weighted completion-token NLL over one batch (one backward)."""
    if not rows_ids:
        return torch.zeros((), device=device), 0
    maxlen = max(len(r) for r in rows_ids)
    n = len(rows_ids)
    input_ids = torch.full((n, maxlen), int(pad_id), dtype=torch.long, device=device)
    labels = torch.full((n, maxlen), -100, dtype=torch.long, device=device)
    attn = torch.zeros((n, maxlen), dtype=torch.long, device=device)
    for i, (ids, lab) in enumerate(zip(rows_ids, rows_lab)):
        if ids:
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[i, : len(ids)] = 1
        if lab:
            labels[i, : len(lab)] = torch.tensor(lab, dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, attention_mask=attn).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    valid = (shift_labels != -100).float()
    token_lp = log_probs.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    per_sample = (-token_lp * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
    adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
    nonzero = int((adv_t.abs() > 1e-8).sum().item())
    if nonzero <= 0:
        return per_sample.sum() * 0.0, 0
    loss = (per_sample * adv_t).sum() / float(nonzero)
    return loss, nonzero
