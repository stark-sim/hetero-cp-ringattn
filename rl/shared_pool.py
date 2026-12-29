"""020 real-model isolation and instrumented independent/RL decoding."""

from __future__ import annotations

import hashlib
import threading
from contextlib import nullcontext
from time import perf_counter

from rl import GROUP_SIZE, MAX_NEW_TOKENS, TEMPERATURE, TOP_P, task
from rl.resident import fingerprint


def now():
    return perf_counter() * 1000


def _legacy_tensors(cache):
    legacy = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
    return [tensor for layer in legacy for tensor in layer]


class CacheRegistry:
    """Track actual live KV tensor identities without retaining the caches."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active = {}
        self._tensor_refs = {}
        self._counter = 0
        self.observations = []

    @staticmethod
    def _summary(cache_id, owner, tensors):
        return dict(
            cache_id=cache_id, owner=owner, layers=len(tensors) // 2,
            tensor_count=len(tensors),
            tensor_ids=[id(t) for t in tensors],
            data_ptrs=[t.untyped_storage().data_ptr() for t in tensors],
            storage_identities=[[str(t.device), t.untyped_storage().data_ptr()] for t in tensors],
            devices=sorted({str(t.device) for t in tensors}),
            shapes=[list(t.shape) for t in tensors],
            dtypes=sorted({str(t.dtype) for t in tensors}),
            bytes=sum(t.numel() * t.element_size() for t in tensors),
            sequence_lengths=[int(t.shape[-2]) for t in tensors],
        )

    def register(self, owner, cache):
        with self._lock:
            self._counter += 1
            cache_id = "kv-%06d" % self._counter
            tensors = _legacy_tensors(cache)
            summary = self._summary(cache_id, owner, tensors)
            ids = set(summary["tensor_ids"])
            storages = {tuple(item) for item in summary["storage_identities"]}
            for other in self._active.values():
                other_storages = {tuple(item) for item in other["storage_identities"]}
                shared_ids = ids & set(other["tensor_ids"])
                shared_storages = storages & other_storages
                if shared_ids or shared_storages:
                    raise RuntimeError(
                        "live KV tensor or storage shared between owners: %s <-> %s; "
                        "tensor_ids=%r; device_storage=%r" % (
                            owner, other["owner"], sorted(shared_ids), sorted(shared_storages)))
            self._active[cache_id] = summary
            # Prevent Python id reuse while this live identity is being audited.
            # References are dropped at release; the cache itself is not retained.
            self._tensor_refs[cache_id] = tensors
            return cache_id

    def release(self, cache_id, cache):
        with self._lock:
            summary = self._active.pop(cache_id)
            tensors = self._tensor_refs.pop(cache_id)
            summary["final_sequence_lengths"] = [int(t.shape[-2]) for t in tensors]
            summary["released"] = True
            summary["active_after"] = len(self._active)
            self.observations.append(summary)
            return summary

    def active_count(self):
        with self._lock:
            return len(self._active)


def decode_online(model, tokenizer, ids, count, registry, owner, tokenizer_lock=None):
    """Normal independent greedy request execution; no ring or borrowed KV."""
    import torch

    start = now()
    cache = cache_id = None
    first = None
    tokens = []
    try:
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device=model.device)
            for _ in range(count):
                out = model(input_ids=x, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                if cache_id is None:
                    cache_id = registry.register(owner, cache)
                x = out.logits[:, -1:].argmax(dim=-1)
                tokens.append(x.item())
                if first is None:
                    first = now()
        ended = now()
        kv = registry.release(cache_id, cache)
        cache_id = None
        with tokenizer_lock or nullcontext():
            text = tokenizer.decode(tokens, skip_special_tokens=True)
        return dict(tokens=tokens, text=text, started=start, first=first, ended=ended, kv=kv)
    finally:
        if cache_id is not None:
            registry.release(cache_id, cache)


def generate_rl(model, tokenizer, prompts, seed, registry, owner, tokenizer_lock=None):
    """018-compatible sampled/greedy decoding with explicit KV ownership evidence."""
    import torch
    from rl import lora_torch

    start = now()
    group = GROUP_SIZE if seed is not None else 1
    batch = [p for p in prompts for _ in range(group)]
    with tokenizer_lock or nullcontext():
        enc = tokenizer([p["prompt"] for p in batch], padding=True, return_tensors="pt")
    ids = enc.input_ids.to(model.device)
    mask = enc.attention_mask.to(model.device)
    seqs = [[] for _ in batch]
    cache = cache_id = None
    rng = torch.Generator().manual_seed(seed) if seed is not None else None
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(MAX_NEW_TOKENS):
                pos = (mask.cumsum(-1) - 1).clamp_min(0)[:, -ids.size(1):]
                out = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                            past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                if cache_id is None:
                    cache_id = registry.register(owner, cache)
                logits = out.logits[:, -1].float().cpu()
                if seed is None:
                    picked = logits.argmax(-1, keepdim=True)
                else:
                    scores, indices = (logits / TEMPERATURE).sort(descending=True)
                    probs = scores.softmax(-1)
                    probs.masked_fill_(probs.cumsum(-1) - probs >= TOP_P, 0)
                    picked = indices.gather(1, torch.multinomial(probs, 1, generator=rng))
                for seq, token in zip(seqs, picked.flatten().tolist()):
                    if not seq or seq[-1] != tokenizer.eos_token_id:
                        seq.append(token)
                if all(seq[-1] == tokenizer.eos_token_id for seq in seqs):
                    break
                ids = picked.to(model.device)
                mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
        ended = now()
        kv = registry.release(cache_id, cache)
        cache_id = None
    finally:
        if cache_id is not None:
            registry.release(cache_id, cache)

    samples = []
    for i, (prompt, seq) in enumerate(zip(batch, seqs)):
        prefix = enc.input_ids[i][enc.attention_mask[i].bool()].tolist()
        with tokenizer_lock or nullcontext():
            text = tokenizer.decode(seq, skip_special_tokens=True)
        judged = task.reward(text, prompt["answer"])
        terminated = bool(seq) and seq[-1] == tokenizer.eos_token_id
        samples.append(dict(
            prompt_id=prompt["prompt_id"], prompt=prompt["prompt"], a=prompt["a"],
            b=prompt["b"], answer=prompt["answer"], completion=text,
            prompt_ids=prefix, output_ids=seq, reward=judged["reward"],
            parsed=judged["parsed"], parse_ok=judged["parse_ok"], terminated=terminated,
            truncated=not terminated and len(seq) == MAX_NEW_TOKENS,
            decode="sample" if seed is not None else "greedy",
        ))
    for sample, advantage in zip(samples, lora_torch.group_advantages(samples)):
        sample["advantage"] = advantage
    return samples, start, ended, kv


def _base_parameters(model):
    return [(name, p) for name, p in model.named_parameters()
            if ".lora_A" not in name and ".lora_B" not in name]


def base_sha256(model):
    """Stream every frozen base tensor through SHA256 without a whole-model copy."""
    digest = hashlib.sha256()
    for name, parameter in _base_parameters(model):
        # LoRALinear wraps the same nn.Linear as ``<proj>.base``; compare the
        # canonical projection identity while still hashing every actual value.
        canonical_name = name.replace(".base.", ".")
        digest.update(canonical_name.encode())
        digest.update(str(parameter.dtype).encode())
        digest.update(str(tuple(parameter.shape)).encode())
        array = parameter.detach().cpu().contiguous().numpy()
        digest.update(memoryview(array))
    return digest.hexdigest()


def model_summary(model):
    from rl import lora_torch

    base = _base_parameters(model)
    loras = lora_torch.lora_parameters(model)
    storages = sorted((str(p.device), p.untyped_storage().data_ptr()) for _, p in base)
    objects = sorted(id(p) for _, p in base)
    return dict(
        device=str(next(model.parameters()).device),
        parameters=sum(p.numel() for p in model.parameters()),
        base_parameters=sum(p.numel() for _, p in base),
        base_tensors=len(base), base_storage_count=len(storages),
        base_frozen=all(not p.requires_grad for _, p in base),
        base_object_digest=hashlib.sha256(repr(objects).encode()).hexdigest(),
        base_storage_digest=hashlib.sha256(repr(storages).encode()).hexdigest(),
        base_sha256=base_sha256(model),
        adapter_parameters=len(loras),
        adapter_trainable=all(p.requires_grad for p in loras) if loras else None,
        adapter_sha256=fingerprint(model) if loras else None,
    )


def parameter_isolation(online, actor, learner, optimizer):
    models = {"online": online, "actor": actor, "learner": learner}
    identities = {}
    objects = {}
    for name, model in models.items():
        identities[name] = {(str(p.device), p.untyped_storage().data_ptr())
                            for _, p in _base_parameters(model)}
        objects[name] = {id(p) for _, p in _base_parameters(model)}
    overlaps = {}
    for left, right in (("online", "actor"), ("online", "learner"), ("actor", "learner")):
        key = left + ":" + right
        overlaps[key] = dict(storage=len(identities[left] & identities[right]),
                             objects=len(objects[left] & objects[right]))
    from rl import lora_torch

    expected = {id(p) for p in lora_torch.lora_parameters(learner)}
    actual = {id(p) for group in optimizer.param_groups for p in group["params"]}
    return dict(
        pairwise_overlaps=overlaps,
        independent_base_storage=all(v["storage"] == 0 for v in overlaps.values()),
        independent_base_objects=all(v["objects"] == 0 for v in overlaps.values()),
        optimizer_parameter_count=len(actual), learner_lora_parameter_count=len(expected),
        optimizer_matches_learner_lora=actual == expected,
        optimizer_excludes_online_and_actor=not actual & (objects["online"] | objects["actor"]),
    )


def optimizer_summary(optimizer):
    steps = set()
    tensors = 0
    tensor_bytes = 0
    for state in optimizer.state.values():
        for value in state.values():
            if hasattr(value, "numel"):
                tensors += 1
                tensor_bytes += value.numel() * value.element_size()
        if "step" in state:
            step = state["step"]
            steps.add(int(step.item() if hasattr(step, "item") else step))
    return dict(state_entries=len(optimizer.state), state_tensors=tensors,
                state_tensor_bytes=tensor_bytes, steps=sorted(steps))


def memory_snapshot(registry=None):
    import torch

    try:
        import psutil
        rss = psutil.Process().memory_info().rss
    except ImportError:
        rss = None
    mps_available = torch.backends.mps.is_available()
    return dict(
        process_rss_bytes=rss,
        mps_current_allocated_bytes=(torch.mps.current_allocated_memory() if mps_available else None),
        mps_driver_allocated_bytes=(torch.mps.driver_allocated_memory() if mps_available else None),
        active_kv=registry.active_count() if registry is not None else None,
    )
