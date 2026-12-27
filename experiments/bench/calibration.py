"""013 capacity-calibration helpers (FR-1301..FR-1303).

Pure-stdlib re-computation of:

* device / link profiles collected by ``scripts/run_013_capacity_calibration.sh``;
* end-to-end timing correction (client-perceived TTFT vs coordinator TTFT,
  pre-enqueue wait, queue, prefill, decode, service time);
* the five-element capacity ledger (weights / raw capacity / workspace /
  resident KV / output growth / model context wall) and strategy comparison
  (single-domain CP=1, even ring split, capacity-aware ring split, safe reject).

All capacity numbers are MiB-based (1 MiB = 1048576 bytes) and reuse the
Rust-isomorphic admission chain in ``experiments/bench/capacity.py``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from experiments.bench.capacity import (
    BYTES_PER_MIB,
    capacity_geometry,
    capacity_scan,
    kv_budgets_bytes,
    workspace_bytes,
)
from experiments.bench.metrics import percentile

DEVICE_PROFILE_SCHEMA = "hcp-device-profile-v0"
LINK_PROFILE_SCHEMA = "hcp-link-profile-v0"
TIMING_SCHEMA = "hcp-timing-correction-v0"
LEDGER_SCHEMA = "hcp-capacity-ledger-v0"

MB_PER_S_NOTE = "mb_per_s = 10^6 bytes/s; kb_per_s = 10^3 bytes/s; MiB = 1024*1024 bytes"

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "qwen2-0.5b": {
        "layers": 24,
        "heads": 14,
        "kv_heads": 2,
        "head_dim": 64,
        "elem_bytes": 2,
        "max_position_embeddings": 131072,
        "weights_bytes": 988097824,
    },
    "qwen2-0.5b-1m": {
        "layers": 24,
        "heads": 14,
        "kv_heads": 2,
        "head_dim": 64,
        "elem_bytes": 2,
        "max_position_embeddings": 1048576,
        "weights_bytes": 988097824,
    },
    "qwen2.5-3b-instruct": {
        "layers": 36,
        "heads": 16,
        "kv_heads": 2,
        "head_dim": 128,
        "elem_bytes": 2,
        "max_position_embeddings": 32768,
        "weights_bytes": 6171926992,
    },
    "qwen2.5-7b-instruct": {
        "layers": 28,
        "heads": 28,
        "kv_heads": 4,
        "head_dim": 128,
        "elem_bytes": 2,
        "max_position_embeddings": 32768,
        "weights_bytes": 15231271888,
    },
}

DEFAULT_LEDGER_CONTEXTS: Tuple[int, ...] = (512, 4096, 32768, 131072, 524288, 1048576)
DEFAULT_OUTPUT_GROWTH_TOKENS: Tuple[int, ...] = (1, 2, 16, 128)
DEFAULT_RESERVE_MB = 1536

BACKEND_RAW_RULES = {
    "cuda": "cuda_free_vram",
    "hip": "rocm_free_vram",
    "rocm": "rocm_free_vram",
    "mps": "mps_total_ram_over_2",
    "cpu": "cpu_avail_ram_over_4",
}


def _req_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _opt_number(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or null, got {value!r}")
    return float(value)


def _pos_number(value: Any, name: str) -> float:
    num = _opt_number(value, name)
    if num is None or num <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return num


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{lineno}: record must be a JSON object")
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# FR-1301: model geometry, device profile, link profile
# ---------------------------------------------------------------------------


def model_geometry(model_key: str) -> Dict[str, Any]:
    key = _req_str(model_key, "model_key").lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model_key {model_key!r}; known: {sorted(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[key]
    geo = capacity_geometry(
        {
            "layers": spec["layers"],
            "heads": spec["heads"],
            "kv_heads": spec["kv_heads"],
            "head_dim": spec["head_dim"],
            "elem_bytes": spec["elem_bytes"],
        }
    )
    geo["max_position_embeddings"] = spec["max_position_embeddings"]
    geo["weights_bytes"] = spec["weights_bytes"]
    geo["weights_mib"] = round(spec["weights_bytes"] / BYTES_PER_MIB, 3)
    geo["model_key"] = key
    return geo


def raw_capacity_rule_for_backend(backend: str) -> str:
    key = _req_str(backend, "backend").lower()
    if key not in BACKEND_RAW_RULES:
        raise ValueError(f"unsupported backend {backend!r}")
    return BACKEND_RAW_RULES[key]


def _model_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    key = _req_str(entry.get("model_key"), "models[].model_key").lower()
    geo = model_geometry(key)
    weights_bytes = entry.get("weights_bytes")
    if weights_bytes is None:
        weights_bytes = geo["weights_bytes"]
    if isinstance(weights_bytes, bool) or not isinstance(weights_bytes, int) or weights_bytes <= 0:
        raise ValueError(f"weights_bytes must be a positive int, got {weights_bytes!r}")
    if "weights_mib" in entry:
        declared = _pos_number(entry["weights_mib"], "models[].weights_mib")
        if abs(declared - weights_bytes / BYTES_PER_MIB) > 1.0:
            raise ValueError(
                f"weights_mib {declared} inconsistent with weights_bytes {weights_bytes}"
            )
    return {
        "model_key": key,
        "dir": entry.get("dir", ""),
        "layers": geo["layers"],
        "heads": geo["heads"],
        "kv_heads": geo["kv_heads"],
        "head_dim": geo["head_dim"],
        "elem_bytes": geo["elem_bytes"],
        "bytes_per_token_per_layer": geo["bytes_per_token_per_layer"],
        "bytes_per_token_all_layers": geo["bytes_per_token_all_layers"],
        "max_position_embeddings": geo["max_position_embeddings"],
        "weights_bytes": weights_bytes,
        "weights_mib": round(weights_bytes / BYTES_PER_MIB, 3),
        "source": entry.get("source", "measured"),
    }


def _device_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    host = _req_str(entry.get("host"), "devices[].host")
    backend = _req_str(entry.get("backend"), "devices[].backend")
    rule = raw_capacity_rule_for_backend(backend)
    device = _req_str(entry.get("device"), "devices[].device")
    total_mib = _opt_number(entry.get("memory_total_mib"), "memory_total_mib")
    free_mib = _opt_number(entry.get("memory_free_mib"), "memory_free_mib")
    used_mib = _opt_number(entry.get("memory_used_mib"), "memory_used_mib")
    ram_mib = _opt_number(entry.get("system_ram_mib"), "system_ram_mib")
    if rule == "mps_total_ram_over_2" and (ram_mib is None or ram_mib <= 0):
        raise ValueError(f"{host}: mps device requires measured system_ram_mib")
    models_in = entry.get("models") or []
    if not isinstance(models_in, list) or not models_in:
        raise ValueError(f"{host}: models must be a non-empty list")
    models: Dict[str, Dict[str, Any]] = {}
    for m in models_in:
        if not isinstance(m, dict):
            raise ValueError(f"{host}: models[] entries must be objects")
        me = _model_entry(m)
        if me["model_key"] in models:
            raise ValueError(f"{host}: duplicate model_key {me['model_key']}")
        if rule == "mps_total_ram_over_2":
            fits = bool(ram_mib is not None and me["weights_mib"] <= ram_mib)
        else:
            fits = bool(total_mib is not None and me["weights_mib"] <= total_mib)
        me["weights_fit"] = fits
        models[me["model_key"]] = me
    measured_raw: Dict[str, int] = {}
    for key, value in (entry.get("measured_raw_mib") or {}).items():
        if key not in models:
            raise ValueError(f"{host}: measured_raw_mib references unknown model {key!r}")
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{host}: measured_raw_mib[{key}] must be a positive int")
        measured_raw[key] = value
    return {
        "host": host,
        "backend": backend.lower(),
        "device": device,
        "raw_capacity_rule": rule,
        "memory_total_mib": total_mib,
        "memory_free_mib": free_mib,
        "memory_used_mib": used_mib,
        "system_ram_mib": ram_mib,
        "cpu": entry.get("cpu", "n/a"),
        "ssh": entry.get("ssh", ""),
        "models": models,
        "measured_raw_mib": measured_raw,
        "notes": entry.get("notes", ""),
    }


def build_device_profile(entries: Sequence[Dict[str, Any]], captured_at: Optional[str] = None) -> Dict[str, Any]:
    if not entries:
        raise ValueError("device profile entries must not be empty")
    seen: set = set()
    devices: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("device entries must be objects")
        dev = _device_entry(entry)
        if dev["host"] in seen:
            raise ValueError(f"duplicate device host {dev['host']!r}")
        seen.add(dev["host"])
        devices.append(dev)
    return {
        "schema": DEVICE_PROFILE_SCHEMA,
        "captured_at": captured_at or "",
        "units_note": MB_PER_S_NOTE,
        "devices": devices,
    }


def parse_ping(text: str) -> Dict[str, Any]:
    """Parse Linux/macOS ping output (min/avg/max RTT)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty ping output")
    import re

    transmitted = received = None
    m = re.search(r"(\d+)\s+packets transmitted,\s*(\d+)\s+(?:packets\s+)?received", text)
    if m:
        transmitted, received = int(m.group(1)), int(m.group(2))
    rtt = None
    m = re.search(
        r"(?:rtt|round-trip)\s+min/avg/max(?:/\w+)?\s*=\s*"
        r"([0-9.]+)/([0-9.]+)/([0-9.]+)",
        text,
    )
    if m:
        rtt = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    else:
        times = [float(x) for x in re.findall(r"time[=<]\s*([0-9.]+)\s*ms", text)]
        if times:
            rtt = (min(times), sum(times) / len(times), max(times))
            transmitted = transmitted or len(times)
            received = received if received is not None else len(times)
    if rtt is None:
        raise ValueError("no RTT samples found in ping output")
    if received is None:
        received = transmitted or 0
    loss = None
    if transmitted:
        loss = round(100.0 * (transmitted - received) / transmitted, 2)
    return {
        "transmitted": transmitted,
        "received": received,
        "loss_pct": loss,
        "min_ms": rtt[0],
        "avg_ms": round(rtt[1], 3),
        "max_ms": rtt[2],
    }


def parse_iperf3_json(text: str) -> Dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid iperf3 JSON: {exc}") from exc
    end = data.get("end", {}) if isinstance(data, dict) else {}
    block = end.get("sum_received") or end.get("sum_sent") or end.get("sum")
    if not isinstance(block, dict) or "bits_per_second" not in block:
        raise ValueError("iperf3 JSON missing end.sum_received/sum_sent bits_per_second")
    bps = float(block["bits_per_second"])
    if bps < 0:
        raise ValueError("iperf3 bits_per_second must be non-negative")
    bytes_total = block.get("bytes")
    seconds = block.get("seconds")
    bytes_per_s = bps / 8.0
    return {
        "method": "iperf3",
        "bytes": int(bytes_total) if bytes_total is not None else None,
        "seconds": float(seconds) if seconds is not None else None,
        "bytes_per_s": bytes_per_s,
        "kb_per_s": round(bytes_per_s / 1e3, 3),
        "mb_per_s": round(bytes_per_s / 1e6, 4),
        "direction_block": "sum_received" if "sum_received" in end else (
            "sum_sent" if "sum_sent" in end else "sum"
        ),
    }


def parse_ssh_pipe(transferred_bytes: int, elapsed_s: float) -> Dict[str, Any]:
    if isinstance(transferred_bytes, bool) or not isinstance(transferred_bytes, int) or transferred_bytes <= 0:
        raise ValueError("transferred_bytes must be a positive int")
    seconds = _pos_number(elapsed_s, "elapsed_s")
    bytes_per_s = transferred_bytes / seconds
    return {
        "method": "ssh-pipe",
        "bytes": transferred_bytes,
        "seconds": round(seconds, 4),
        "bytes_per_s": bytes_per_s,
        "kb_per_s": round(bytes_per_s / 1e3, 3),
        "mb_per_s": round(bytes_per_s / 1e6, 4),
    }


def build_link_profile(pairs: Sequence[Dict[str, Any]], captured_at: Optional[str] = None) -> Dict[str, Any]:
    out: List[Dict[str, Any]] = []
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("link pairs must be objects")
        a = _req_str(pair.get("a"), "pairs[].a")
        b = _req_str(pair.get("b"), "pairs[].b")
        if a == b:
            raise ValueError("link pair endpoints must differ")
        item: Dict[str, Any] = {
            "a": a,
            "b": b,
            "rtt": pair.get("rtt"),
            "bandwidth": pair.get("bandwidth"),
            "note": pair.get("note", ""),
        }
        out.append(item)
    return {
        "schema": LINK_PROFILE_SCHEMA,
        "captured_at": captured_at or "",
        "units_note": MB_PER_S_NOTE,
        "pairs": out,
    }


# ---------------------------------------------------------------------------
# FR-1302: timing correction
# ---------------------------------------------------------------------------

_TIMING_FIELDS: Tuple[str, ...] = (
    "pre_enqueue_wait_ms",
    "queue_ms",
    "prefill_ms",
    "decode_ms",
    "coordinator_ttft_ms",
    "client_perceived_ttft_ms",
    "coordinator_service_ms",
    "client_wall_ms",
    "client_perceived_total_ms",
    "residual_ms",
)


def _int_field(rec: Dict[str, Any], key: str) -> int:
    val = rec.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"field {key!r} must be numeric, got {val!r}")
    return int(val)


def _num_field(rec: Dict[str, Any], key: str) -> float:
    val = rec.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"field {key!r} must be numeric, got {val!r}")
    return float(val)


def summarize_timing(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"count": len(records)}
    for field in _TIMING_FIELDS:
        vals = sorted(float(r[field]) for r in records if field in r and r[field] is not None)
        if not vals:
            summary[field] = {"count": 0, "p50": None, "p99": None, "max": None, "min": None, "mean": None}
            continue
        summary[field] = {
            "count": len(vals),
            "p50": round(percentile(vals, 50), 3),
            "p99": round(percentile(vals, 99), 3),
            "max": round(vals[-1], 3),
            "min": round(vals[0], 3),
            "mean": round(sum(vals) / len(vals), 3),
        }
    return summary


def correct_timing(
    trace_requests: Sequence[Dict[str, Any]],
    coord_trace: Sequence[Dict[str, Any]],
    responses: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Decompose client-perceived TTFT / queue / service time for matched requests."""
    trace_by_id: Dict[str, Dict[str, Any]] = {}
    for rec in trace_requests:
        if "request_id" not in rec or "arrival_ms" not in rec:
            raise ValueError("trace request missing request_id/arrival_ms")
        trace_by_id[str(rec["request_id"])] = rec
    coord_by_id: Dict[int, Dict[str, Any]] = {}
    for rec in coord_trace:
        if "request_id" not in rec:
            raise ValueError("coord trace record missing request_id")
        coord_by_id[int(rec["request_id"])] = rec

    matched: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    excluded: List[str] = []
    for resp in responses:
        tid = resp.get("trace_request_id")
        cid = resp.get("coord_request_id")
        if tid is None or cid is None:
            excluded.append(str(tid))
            continue
        trec = trace_by_id.get(str(tid))
        crec = coord_by_id.get(int(cid))
        if trec is None or crec is None:
            excluded.append(str(tid))
            continue
        if resp.get("http_code") != 200 or resp.get("wall_ms") is None:
            excluded.append(str(tid))
            continue
        matched.append((trec, crec, resp))
    if not matched:
        raise ValueError("no matched request between trace, coordinator trace and responses")

    offset_ms = min(float(t["arrival_ms"]) for t, _, _ in matched) - min(
        _int_field(c, "enqueued_elapsed_ms") for _, c, _ in matched
    )

    records: List[Dict[str, Any]] = []
    for trec, crec, resp in matched:
        enqueued = _int_field(crec, "enqueued_elapsed_ms") + offset_ms
        formed_raw = crec.get("group_formed_elapsed_ms")
        formed = (
            _int_field(crec, "prefill_accepted_elapsed_ms")
            if formed_raw in (None, 0)
            else _int_field(crec, "group_formed_elapsed_ms") + offset_ms
        )
        accepted = _int_field(crec, "prefill_accepted_elapsed_ms") + offset_ms
        completed = _int_field(crec, "completed_elapsed_ms") + offset_ms
        trace_arrival = float(trec["arrival_ms"])
        pre_enqueue_wait = enqueued - trace_arrival
        queue = formed - enqueued
        prefill = accepted - formed
        decode = completed - accepted
        coord_ttft = accepted - enqueued
        client_ttft = pre_enqueue_wait + coord_ttft
        coord_service = completed - enqueued
        client_total = pre_enqueue_wait + coord_service
        wall = _num_field(resp, "wall_ms")
        usage = resp.get("usage") or {}
        rec = {
            "trace_request_id": str(trec["request_id"]),
            "coord_request_id": int(crec["request_id"]),
            "trace_arrival_ms": trace_arrival,
            "send_at_ms": resp.get("send_at_ms"),
            "enqueued_ms": enqueued,
            "formed_ms": formed,
            "prefill_accepted_ms": accepted,
            "completed_ms": completed,
            "prompt_tokens": crec.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "finish_reason": resp.get("finish_reason"),
            "http_code": resp.get("http_code"),
            "pre_enqueue_wait_ms": pre_enqueue_wait,
            "queue_ms": queue,
            "prefill_ms": prefill,
            "decode_ms": decode,
            "coordinator_ttft_ms": coord_ttft,
            "client_perceived_ttft_ms": client_ttft,
            "coordinator_service_ms": coord_service,
            "client_wall_ms": wall,
            "client_perceived_total_ms": client_total,
            "residual_ms": round(wall - client_total, 3),
        }
        records.append(rec)

    return {
        "schema": TIMING_SCHEMA,
        "alignment": {
            "offset_ms": offset_ms,
            "matched": len(records),
            "excluded": excluded,
            "rule": "offset = min(trace arrival_ms) - min(matched enqueued_elapsed_ms); "
            "client_perceived_ttft = (enqueued - trace arrival) + (prefill_accepted - enqueued)",
        },
        "requests": records,
        "summary": summarize_timing(records),
    }


def render_timing_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# E2 端到端计时修正（FR-1302）",
        "",
        f"- schema: `{payload.get('schema', TIMING_SCHEMA)}`",
        "- 口径：`coordinator_ttft_ms = prefill_accepted − enqueued`（E2 原口径）；"
        "`client_perceived_ttft_ms = (enqueued − trace_arrival) + coordinator_ttft_ms`；"
        "`residual_ms = client_wall_ms − (pre_enqueue_wait + coordinator_service)`（HTTP/时钟残差，仅信息项）。",
        "",
    ]
    arms = payload.get("arms") or []
    if arms:
        lines.append("| arm | matched | TTFT coord p50 | TTFT client p50 | wait p50 | queue p50 | prefill p50 | decode p50 | service p50 | wall p50 | residual p50 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in arms:
            s = arm["summary"]
            lines.append(
                "| {name} | {n} | {tc} | {tcl} | {w} | {q} | {p} | {d} | {sv} | {wl} | {rs} |".format(
                    name=arm["arm"],
                    n=arm.get("alignment", {}).get("matched"),
                    tc=s["coordinator_ttft_ms"]["p50"],
                    tcl=s["client_perceived_ttft_ms"]["p50"],
                    w=s["pre_enqueue_wait_ms"]["p50"],
                    q=s["queue_ms"]["p50"],
                    p=s["prefill_ms"]["p50"],
                    d=s["decode_ms"]["p50"],
                    sv=s["coordinator_service_ms"]["p50"],
                    wl=s["client_wall_ms"]["p50"],
                    rs=s["residual_ms"]["p50"],
                )
            )
        lines.append("")
        lines.append("## 逐请求明细")
        lines.append("")
        for arm in arms:
            lines.append(f"### {arm['arm']}")
            lines.append("")
            lines.append("| req | trace_arrival | enqueued | wait | queue | prefill | decode | TTFT coord | TTFT client | service | wall | residual |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for r in arm["requests"]:
                lines.append(
                    "| {tid} | {ta} | {en} | {w} | {q} | {p} | {d} | {tc} | {tcl} | {sv} | {wl} | {rs} |".format(
                        tid=r["trace_request_id"],
                        ta=r["trace_arrival_ms"],
                        en=r["enqueued_ms"],
                        w=r["pre_enqueue_wait_ms"],
                        q=r["queue_ms"],
                        p=r["prefill_ms"],
                        d=r["decode_ms"],
                        tc=r["coordinator_ttft_ms"],
                        tcl=r["client_perceived_ttft_ms"],
                        sv=r["coordinator_service_ms"],
                        wl=r["client_wall_ms"],
                        rs=r["residual_ms"],
                    )
                )
            lines.append("")
        return "\n".join(lines) + "\n"

    s = payload["summary"]
    lines.append("| metric | n | p50 | p99 | max | mean |")
    lines.append("|---|---|---|---|---|---|")
    for field in _TIMING_FIELDS:
        b = s[field]
        lines.append(f"| {field} | {b['count']} | {b['p50']} | {b['p99']} | {b['max']} | {b['mean']} |")
    lines.append("")
    lines.append("| req | wait | queue | prefill | decode | TTFT coord | TTFT client | service | wall | residual |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in payload["requests"]:
        lines.append(
            f"| {r['trace_request_id']} | {r['pre_enqueue_wait_ms']} | {r['queue_ms']} | {r['prefill_ms']} | "
            f"{r['decode_ms']} | {r['coordinator_ttft_ms']} | {r['client_perceived_ttft_ms']} | "
            f"{r['coordinator_service_ms']} | {r['client_wall_ms']} | {r['residual_ms']} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# FR-1303: five-element capacity ledger + strategy comparison
# ---------------------------------------------------------------------------


def _raw_for_model(device: Dict[str, Any], model_key: str) -> Tuple[Optional[int], str, Optional[float]]:
    """Return (raw_capacity_mib, raw_source, overhead_mib_used)."""
    measured = device.get("measured_raw_mib") or {}
    if model_key in measured:
        return int(measured[model_key]), "measured_handshake", None
    rule = device["raw_capacity_rule"]
    if rule == "mps_total_ram_over_2":
        ram = device.get("system_ram_mib")
        if ram is not None and ram > 0:
            return int(ram // 2), "rule_mps_total_ram_over_2", None
        return None, "unavailable_no_ram", None
    models = device.get("models") or {}
    if model_key not in models:
        return None, "not_present_on_device", None
    total = device.get("memory_total_mib")
    if total is None or total <= 0:
        return None, "unavailable_no_total_memory", None
    weights_mib = models[model_key]["weights_mib"]
    # Prefer a measured baseline overhead from another model on the same device.
    overhead = None
    overhead_src = None
    for other_key, other_raw in measured.items():
        if other_key in models:
            candidate = float(total) - models[other_key]["weights_mib"] - float(other_raw)
            if candidate >= 0:
                overhead = candidate
                overhead_src = f"measured_baseline_from:{other_key}"
                break
    if overhead is None:
        free = device.get("memory_free_mib")
        if free is not None:
            # Idle free VRAM vs total gives runtime/baseline used at capture time.
            overhead = max(0.0, float(total) - float(free))
            overhead_src = "idle_used_memory_at_profile"
    if overhead is None:
        return None, "unavailable_no_baseline", None
    projected = int(round(float(total) - weights_mib - overhead))
    if projected <= 0:
        return None, f"projected_nonpositive({overhead_src})", overhead
    return projected, f"projected({overhead_src})", overhead


def _ceiling_tokens(kv_budget_mib: Optional[float], bytes_per_token: int, max_tokens: int) -> Optional[int]:
    if kv_budget_mib is None:
        return None
    budget_bytes = int(kv_budget_mib * BYTES_PER_MIB)
    return max(0, budget_bytes // bytes_per_token - max_tokens)


def _verdict_for_cp1(raw_mib: int, reserve_mb: int, prompt_tokens: int, max_tokens: int, bytes_per_token: int) -> str:
    budget = kv_budgets_bytes(raw_mib, reserve_mb)
    required = (prompt_tokens + max_tokens) * bytes_per_token
    return "accepted" if required <= budget else "rejected"


def _strategy_row_for_domain_set(
    hosts: Sequence[str],
    model_key: str,
    raw_caps: Sequence[int],
    device_rows: Dict[str, Dict[str, Any]],
    reserve_mb: int,
    contexts: Sequence[int],
    max_tokens: int,
) -> Dict[str, Any]:
    geo = model_geometry(model_key)
    context_limit = geo["max_position_embeddings"]
    domains = list(hosts)
    n_domains = len(domains)
    if n_domains < 2:
        # Single device: explicit CP=1 verdicts only.
        scan_rows = []
        for ctx in contexts:
            cp1 = {}
            for host, raw in zip(domains, raw_caps):
                row = device_rows.get(host, {}).get(model_key, {})
                cp1[host] = {
                    "verdict": _verdict_for_cp1(
                        raw, reserve_mb, ctx, max_tokens, geo["bytes_per_token_all_layers"]
                    ),
                    "raw_capacity_mib": raw,
                    "raw_source": row.get("raw_source"),
                }
            scan_rows.append(
                {
                    "context": ctx,
                    "beyond_model_context": ctx > context_limit,
                    "cp1": cp1,
                    "ring_even": {"verdict": "n/a"},
                    "ring_capacity_aware": {"verdict": "n/a"},
                    "safe_reject": all(v["verdict"] == "rejected" for v in cp1.values()),
                }
            )
        ceilings = {
            "cp1_by_domain": [
                {
                    "domain": idx,
                    "host": host,
                    "raw_capacity_mib": raw,
                    "max_prompt_tokens": _ceiling_tokens(
                        max(0, raw - reserve_mb), geo["bytes_per_token_all_layers"], max_tokens
                    ),
                }
                for idx, (host, raw) in enumerate(zip(domains, raw_caps))
            ],
            "ring_even_max_prompt_tokens": None,
            "ring_capacity_aware_max_prompt_tokens": None,
        }
    else:
        scan = capacity_scan(
            raw_capacities_mib=list(raw_caps),
            reserve_mb=reserve_mb,
            geometry={
                "layers": geo["layers"],
                "heads": geo["heads"],
                "kv_heads": geo["kv_heads"],
                "head_dim": geo["head_dim"],
                "elem_bytes": geo["elem_bytes"],
            },
            contexts=list(contexts),
            max_tokens=max_tokens,
            request_id=1,
            source="model",
            context_limit=context_limit,
        )
        scan_rows = []
        for row in scan["scan"]:
            cp1_verdict = row["cp1"]["verdict"]
            even_v = row["ring_even"]["verdict"]
            aware_v = row["ring_capacity_aware"]["verdict"]
            scan_rows.append(
                {
                    "context": row["context"],
                    "beyond_model_context": row["beyond_model_context"],
                    "cp1": {
                        "domain": domains[row["cp1"]["domain"]],
                        "verdict": cp1_verdict,
                        "domain_verdicts": {
                            host: _verdict_for_cp1(
                                raw, reserve_mb, row["context"], max_tokens, geo["bytes_per_token_all_layers"]
                            )
                            for host, raw in zip(domains, raw_caps)
                        },
                    },
                    "ring_even": {
                        "verdict": even_v,
                        "chunks": row["ring_even"].get("chunks"),
                    },
                    "ring_capacity_aware": {
                        "verdict": aware_v,
                        "chunks": row["ring_capacity_aware"].get("chunks"),
                    },
                    "safe_reject": all(v == "rejected" for v in (cp1_verdict, even_v, aware_v)),
                }
            )
        ceilings = {
            "cp1_by_domain": [
                {
                    "domain": d["domain"],
                    "host": domains[d["domain"]],
                    "raw_capacity_mib": d["raw_capacity_mib"],
                    "max_prompt_tokens": d["max_prompt_tokens"],
                }
                for d in scan["ceilings"]["cp1_by_domain"]
            ],
            "ring_even_max_prompt_tokens": scan["ceilings"]["ring_even_max_prompt_tokens"],
            "ring_capacity_aware_max_prompt_tokens": scan["ceilings"]["ring_capacity_aware_max_prompt_tokens"],
            "aggregate_ratio_ring_even_over_cp1": scan["ceilings"]["aggregate_ratio_ring_even_over_cp1"],
            "aggregate_ratio_ring_capacity_aware_over_cp1": scan["ceilings"]["aggregate_ratio_ring_capacity_aware_over_cp1"],
        }
    return {
        "devices": domains,
        "model_key": model_key,
        "context_limit": context_limit,
        "reserve_mb": reserve_mb,
        "max_tokens": max_tokens,
        "raw_capacities_mib": list(raw_caps),
        "kind": "model_level",
        "scan": scan_rows,
        "ceilings": ceilings,
    }


def build_capacity_ledger(
    device_profile: Dict[str, Any],
    reserve_mb: int = DEFAULT_RESERVE_MB,
    max_tokens: int = 1,
    contexts: Sequence[int] = DEFAULT_LEDGER_CONTEXTS,
    output_growth_tokens: Sequence[int] = DEFAULT_OUTPUT_GROWTH_TOKENS,
    device_sets: Optional[Sequence[Sequence[str]]] = None,
) -> Dict[str, Any]:
    if device_profile.get("schema") != DEVICE_PROFILE_SCHEMA:
        raise ValueError(f"device_profile schema must be {DEVICE_PROFILE_SCHEMA}")
    if isinstance(reserve_mb, bool) or not isinstance(reserve_mb, int) or reserve_mb < 0:
        raise ValueError(f"reserve_mb must be a non-negative int, got {reserve_mb!r}")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")
    ctx_list = [int(c) for c in contexts]
    if not ctx_list or any(c <= 0 for c in ctx_list):
        raise ValueError("contexts must be positive ints")
    growth = [int(g) for g in output_growth_tokens]
    if not growth or any(g <= 0 for g in growth):
        raise ValueError("output_growth_tokens must be positive ints")

    devices = device_profile["devices"]
    rows: List[Dict[str, Any]] = []
    device_rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for dev in devices:
        host = dev["host"]
        device_rows[host] = {}
        for model_key, model in dev["models"].items():
            geo = model_geometry(model_key)
            raw, raw_source, overhead = _raw_for_model(dev, model_key)
            workspace = reserve_mb
            kv_budget = max(0, raw - workspace) if raw is not None else None
            bpt = geo["bytes_per_token_all_layers"]
            ledger_ceiling = _ceiling_tokens(kv_budget, bpt, max_tokens)
            context_limit = geo["max_position_embeddings"]
            if ledger_ceiling is None:
                binding = "unknown"
                effective = None
            elif ledger_ceiling < context_limit:
                binding = "ledger"
                effective = ledger_ceiling
            elif ledger_ceiling > context_limit:
                binding = "model_context"
                effective = context_limit
            else:
                binding = "tie"
                effective = ledger_ceiling
            output_growth = {
                str(d): _ceiling_tokens(kv_budget, bpt, d) for d in growth
            }
            row = {
                "host": host,
                "backend": dev["backend"],
                "device": dev["device"],
                "model_key": model_key,
                "weights_mib": model["weights_mib"],
                "weights_fit": model.get("weights_fit"),
                "raw_capacity_mib": raw,
                "raw_source": raw_source,
                "projection_overhead_mib": round(overhead, 3) if overhead is not None else None,
                "workspace_mib": workspace,
                "workspace_source": "configured_activation_reserve_mb",
                "kv_budget_mib": kv_budget,
                "bytes_per_token_per_layer": geo["bytes_per_token_per_layer"],
                "bytes_per_token_all_layers": bpt,
                "ledger_prompt_ceiling_tokens": ledger_ceiling,
                "output_growth_prompt_ceiling_tokens": output_growth,
                "model_context_limit": context_limit,
                "binding_wall": binding,
                "effective_max_prompt_tokens": effective,
                "kind": "model_level",
            }
            rows.append(row)
            device_rows[host][model_key] = {
                "raw_capacity_mib": raw,
                "raw_source": raw_source,
                "binding_wall": binding,
                "ledger_prompt_ceiling_tokens": ledger_ceiling,
            }

    # Strategy comparison for single-domain and two-domain sets (only where the
    # device actually carries the model and we have a raw capacity).
    models_by_key: Dict[str, List[str]] = {}
    for dev in devices:
        for model_key in dev["models"]:
            models_by_key.setdefault(model_key, []).append(dev["host"])

    explicit_sets: List[List[str]] = []
    if device_sets is not None:
        for s in device_sets:
            explicit_sets.append(list(s))
    else:
        hosts_order = [dev["host"] for dev in devices]
        for model_key, hosts in models_by_key.items():
            for host in hosts:
                explicit_sets.append([host])
            for i in range(len(hosts)):
                for j in range(i + 1, len(hosts)):
                    pair = sorted([hosts[i], hosts[j]], key=hosts_order.index)
                    explicit_sets.append(pair)

    strategy_rows: List[Dict[str, Any]] = []
    seen_sets: set = set()
    for hosts in explicit_sets:
        if len(hosts) < 1 or len(hosts) > 2:
            raise ValueError("device_sets entries must have 1 or 2 hosts")
        if len(set(hosts)) != len(hosts):
            raise ValueError(f"device set contains duplicate hosts: {hosts}")
        for host in hosts:
            if host not in device_rows:
                raise ValueError(f"device set references unknown host {host!r}")
        # A single-host set only makes sense for the union of its models; a pair
        # runs each model present on all its domains with available raw capacity.
        if len(hosts) == 1:
            model_keys = list(device_rows[hosts[0]].keys())
        else:
            model_keys = sorted(set(device_rows[hosts[0]]) & set(device_rows[hosts[1]]))
        for model_key in model_keys:
            key = (tuple(hosts), model_key)
            if key in seen_sets:
                continue
            seen_sets.add(key)
            raw_caps = []
            ok = True
            for host in hosts:
                info = device_rows[host].get(model_key)
                if not info or info["raw_capacity_mib"] is None:
                    ok = False
                    break
                raw_caps.append(int(info["raw_capacity_mib"]))
            if not ok:
                strategy_rows.append(
                    {
                        "devices": hosts,
                        "model_key": model_key,
                        "kind": "model_level",
                        "status": "skipped_no_raw_capacity",
                        "scan": [],
                        "ceilings": None,
                    }
                )
                continue
            strategy_rows.append(
                _strategy_row_for_domain_set(
                    hosts, model_key, raw_caps, device_rows, reserve_mb, ctx_list, max_tokens
                )
            )

    return {
        "schema": LEDGER_SCHEMA,
        "meta": {
            "reserve_mb": reserve_mb,
            "max_tokens": max_tokens,
            "contexts": ctx_list,
            "output_growth_tokens": growth,
            "units_note": "MiB = 1024*1024 bytes; required_kv = (prompt + max_tokens) * layers * bptpl",
            "data_source": "model_level",
            "notes": [
                "weights_mib from measured safetensors/bin sizes",
                "workspace_mb is the configured --activation-reserve-mb constant, not a measured peak",
                "raw_capacity_mib is measured_handshake when a live GET /workers exists, otherwise projected (labeled in raw_source)",
                "MPS raw capacity = system RAM / 2 per rust/src/capacity.rs (weights are not deducted)",
            ],
        },
        "ledger": rows,
        "strategy_comparison": strategy_rows,
    }


def summarize_admission_checks(checks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total_checked = 0
    total_mismatches = 0
    total_skipped = 0
    items: List[Dict[str, Any]] = []
    for chk in checks:
        checked = int(chk.get("checked", 0))
        mismatches = int(chk.get("mismatches", 0))
        skipped = int(chk.get("skipped", 0))
        total_checked += checked
        total_mismatches += mismatches
        total_skipped += skipped
        items.append(
            {
                "name": chk.get("name", ""),
                "checked": checked,
                "mismatches": mismatches,
                "skipped": skipped,
                "unparsed_admission_lines": int(chk.get("unparsed_admission_lines", 0)),
            }
        )
    return {
        "total_checked": total_checked,
        "total_mismatches": total_mismatches,
        "total_skipped": total_skipped,
        "prediction_error_rate": (
            round(total_mismatches / total_checked, 6) if total_checked else None
        ),
        "checks": items,
    }


def render_ledger_markdown(ledger: Dict[str, Any]) -> str:
    meta = ledger["meta"]
    lines = [
        "# 013 容量五要素账本与策略对比",
        "",
        f"- schema: `{ledger.get('schema', LEDGER_SCHEMA)}`；reserve={meta['reserve_mb']} MiB；max_tokens={meta['max_tokens']}；data_source={meta['data_source']}",
        "",
        "## 1. 五要素账本（权重 / raw / 工作区 / 常驻 KV / 输出增长 / 模型上下文）",
        "",
        "| host | backend | model | weights MiB | raw MiB | raw source | workspace MiB | kv budget MiB | B/token | ledger ceiling | output growth ceilings | context limit | binding | effective max prompt |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ledger["ledger"]:
        growth = ", ".join(f"{k}:{v}" for k, v in r["output_growth_prompt_ceiling_tokens"].items())
        lines.append(
            "| {host} | {backend} | {model} | {w} | {raw} | {rs} | {ws} | {kv} | {bpt} | {lc} | {og} | {ctx} | {bind} | {eff} |".format(
                host=r["host"],
                backend=r["backend"],
                model=r["model_key"],
                w=r["weights_mib"],
                raw=r["raw_capacity_mib"],
                rs=r["raw_source"],
                ws=r["workspace_mib"],
                kv=r["kv_budget_mib"],
                bpt=r["bytes_per_token_all_layers"],
                lc=r["ledger_prompt_ceiling_tokens"],
                og=growth,
                ctx=r["model_context_limit"],
                bind=r["binding_wall"],
                eff=r["effective_max_prompt_tokens"],
            )
        )
    lines += ["", "## 2. 策略对比（单域 CP=1 / 均分 ring / 容量感知 ring / 安全拒绝）", ""]
    lines.append("| devices | model | context | beyond_ctx | cp1 | ring_even | ring_aware | safe_reject |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for strat in ledger.get("strategy_comparison") or []:
        if strat.get("status") == "skipped_no_raw_capacity":
            lines.append(
                f"| {'+'.join(strat['devices'])} | {strat['model_key']} | — | — | skipped (no raw) | skipped | skipped | — |"
            )
            continue
        for row in strat["scan"]:
            cp1 = row["cp1"]
            cp1_verdict = cp1.get("verdict") if isinstance(cp1, dict) and "verdict" in cp1 else (
                ",".join(f"{k}:{v['verdict']}" for k, v in cp1.items()) if isinstance(cp1, dict) else "n/a"
            )
            even = row["ring_even"]["verdict"]
            aware = row["ring_capacity_aware"]["verdict"]
            lines.append(
                f"| {'+'.join(strat['devices'])} | {strat['model_key']} | {row['context']} | {row['beyond_model_context']} | {cp1_verdict} | {even} | {aware} | {row['safe_reject']} |"
            )
    lines.append("")
    lines.append("### ceilings (tokens)")
    lines.append("")
    lines.append("| devices | model | cp1 by domain | ring even | ring aware |")
    lines.append("|---|---|---|---|---|")
    for strat in ledger.get("strategy_comparison") or []:
        if strat.get("status") == "skipped_no_raw_capacity":
            continue
        c = strat["ceilings"]
        cp1_desc = "; ".join(
            f"{d['host']}:{d['max_prompt_tokens']}" for d in c.get("cp1_by_domain", [])
        )
        lines.append(
            f"| {'+'.join(strat['devices'])} | {strat['model_key']} | {cp1_desc} | "
            f"{c.get('ring_even_max_prompt_tokens')} | {c.get('ring_capacity_aware_max_prompt_tokens')} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"
