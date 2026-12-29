"""Temporary remote resident decoder for 016; source is passed via ``python -c``.

Only JSON protocol messages go to stdout.  All timestamps/durations use this
host's monotonic clock and must never be subtracted from controller timestamps.
"""
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


def emit(kind, **fields):
    print(json.dumps(dict(event=kind, **fields), sort_keys=True), flush=True)


def fail(message):
    emit("fatal", message=str(message))
    raise SystemExit(2)


def export_cache(cache):
    legacy = ([(layer.keys, layer.values) for layer in cache.layers]
              if hasattr(cache, "layers") else cache.to_legacy_cache())
    layers, payloads = [], {}
    total = 0
    for index, (key, value) in enumerate(legacy):
        records = {}
        for kind, tensor in (("key", key), ("value", value)):
            cpu = tensor.detach().to("cpu").contiguous()
            raw = cpu.numpy().tobytes()
            name = "layer_%03d_%s" % (index, kind)
            records[kind] = tensor_manifest(name, raw, cpu.shape, "float32")
            payloads[name] = base64.b64encode(raw).decode("ascii")
            total += len(raw)
        layers.append(dict(index=index, **records))
    manifest = dict(format=FORMAT, layers=layers, tensor_bytes=total)
    return manifest, payloads


def main():
    if len(sys.argv) != 3:
        fail("usage: worker MODEL_PATH DEVICE")
    path, device = sys.argv[1:]
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager",
    ).to(device).eval()
    if device == "cuda":
        torch.cuda.synchronize()
    cfg = model.config
    imported_caches = {}
    emit(
        "ready", load_ms=(time.perf_counter() - load_started) * 1000,
        model_type=cfg.model_type, hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=cfg.max_position_embeddings,
        dtype=str(next(model.parameters()).dtype), device=device,
        vocab_size=len(tokenizer),
    )
    for line in sys.stdin:
        try:
            command = json.loads(line)
            op = command.get("op")
            if op == "quit":
                emit("bye")
                return
            if op == "tokenize":
                emit("tokens", input_ids=tokenizer.encode(command["text"]))
                continue
            if op == "prefill_export":
                ids = command["input_ids"]
                started = time.perf_counter()
                with torch.inference_mode():
                    out = model(
                        input_ids=torch.tensor([ids], dtype=torch.long, device=device),
                        use_cache=True,
                    )
                    next_token = out.logits[:, -1:].argmax(dim=-1).item()
                prefill_ms = (time.perf_counter() - started) * 1000
                export_started = time.perf_counter()
                manifest, payloads = export_cache(out.past_key_values)
                export_ms = (time.perf_counter() - export_started) * 1000
                emit("cache_ready", cache_id=command["cache_id"],
                     next_token=next_token, prefill_ms=prefill_ms,
                     export_ms=export_ms, prompt_tokens=len(ids),
                     tensor_bytes=manifest["tensor_bytes"],
                     encoded_bytes=sum(len(v) for v in payloads.values()))
                emit("cache", cache_id=command["cache_id"], next_token=next_token,
                     prefill_ms=prefill_ms, export_ms=export_ms,
                     manifest=manifest, payloads=payloads)
                continue
            if op == "import_cache":
                cache_id = command["cache_id"]
                emit("import_started", cache_id=cache_id)
                started = time.perf_counter()
                try:
                    imported_caches.pop(cache_id, None)
                    decoded = validate_kv_package(command["manifest"], command["payloads"])
                    legacy = []
                    for layer in command["manifest"]["layers"]:
                        pair = []
                        for kind in ("key", "value"):
                            record = layer[kind]
                            tensor = torch.frombuffer(
                                bytearray(decoded[record["name"]]), dtype=torch.float32,
                            ).reshape(record["shape"]).to(device)
                            pair.append(tensor)
                        legacy.append(tuple(pair))
                    cache = DynamicCache()
                    for layer_index, (key, value) in enumerate(legacy):
                        cache.update(key, value, layer_index)
                    imported_caches[cache_id] = cache
                    emit("imported", cache_id=cache_id,
                         import_ms=(time.perf_counter() - started) * 1000,
                         cache_seq_len=cache.get_seq_length(),
                         cache_slots=len(imported_caches), prompt_recomputed=False)
                except Exception as exc:
                    imported_caches.clear()
                    emit("import_rejected", cache_id=cache_id,
                         message="%s: %s" % (type(exc).__name__, exc),
                         cache_slots=0, prompt_recomputed=False)
                continue
            if op == "decode_imported":
                cache_id = command["cache_id"]
                cache = imported_caches.pop(cache_id, None)
                if cache is None:
                    emit("error", message="missing imported cache")
                    continue
                count = command["max_output_tokens"]
                started = time.perf_counter()
                tokens = []
                cache_seq_len = cache.get_seq_length()
                try:
                    with torch.inference_mode():
                        x = torch.tensor([[command["last_token"]]], dtype=torch.long,
                                         device=device)
                        for _ in range(count):
                            out = model(input_ids=x, past_key_values=cache, use_cache=True)
                            cache = out.past_key_values
                            x = out.logits[:, -1:].argmax(dim=-1)
                            token = x.item()
                            tokens.append(token)
                            if len(tokens) == 1:
                                first = time.perf_counter()
                                emit("first", attempt_id=command["attempt_id"],
                                     remote_ttft_ms=(first - started) * 1000,
                                     input_tokens=1, cache_seq_len=cache_seq_len,
                                     execution_mode="kv_handoff",
                                     prompt_recomputed=False)
                    ended = time.perf_counter()
                    emit("done", attempt_id=command["attempt_id"], output_ids=tokens,
                         remote_service_ms=(ended - started) * 1000,
                         remote_decode_after_first_ms=(ended - first) * 1000,
                         input_tokens=1, cache_seq_len=cache_seq_len,
                         execution_mode="kv_handoff", prompt_recomputed=False,
                         cache_slots_after=len(imported_caches))
                finally:
                    imported_caches.pop(cache_id, None)
                continue
            if op == "cache_stats":
                emit("cache_stats", cache_slots=len(imported_caches))
                continue
            if op != "run":
                raise ValueError("unknown operation")
            ids = command["input_ids"]
            count = command["max_output_tokens"]
            crash_after = command.get("crash_after_tokens", 0)
            attempt_id = command["attempt_id"]
            started = time.perf_counter()
            tokens = []
            with torch.inference_mode():
                x = torch.tensor([ids], dtype=torch.long, device=device)
                cache = None
                for _ in range(count):
                    out = model(input_ids=x, past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    x = out.logits[:, -1:].argmax(dim=-1)
                    token = x.item()  # synchronizes the selected token
                    tokens.append(token)
                    if len(tokens) == 1:
                        first = time.perf_counter()
                        emit("first", attempt_id=attempt_id,
                             remote_ttft_ms=(first - started) * 1000)
                    if crash_after and len(tokens) == crash_after:
                        # Synthetic trigger, real worker/SSH failure: no done message.
                        os._exit(73)
            ended = time.perf_counter()
            emit("done", attempt_id=attempt_id, output_ids=tokens,
                 remote_service_ms=(ended - started) * 1000,
                 remote_decode_after_first_ms=(ended - first) * 1000,
                 input_tokens=len(ids), execution_mode="independent")
        except Exception as exc:
            emit("error", message="%s: %s" % (type(exc).__name__, exc))


if __name__ == "__main__":
    main()
