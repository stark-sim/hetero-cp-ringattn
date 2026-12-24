"""Deterministic mixed short/long workload trace generator (FR-201).

Each trace record is one request::

    {"request_id": "r00000", "arrival_ms": 0, "kind": "short",
     "prompt_tokens": 128, "max_output_tokens": 32,
     "slo_ttft_ms": 300, "slo_tpot_ms": 50}   # SLO keys optional

Output is byte-identical for the same config + seed (JSONL, sorted keys,
compact separators, LF line endings).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional


@dataclass
class TraceConfig:
    seed: int = 0
    num_requests: int = 100
    long_ratio: float = 0.1
    short_prompt_tokens: tuple = (64, 512)
    long_prompt_tokens: tuple = (4096, 32768)
    short_output_tokens: tuple = (16, 128)
    long_output_tokens: tuple = (64, 512)
    arrival_rate_per_s: float = 2.0
    start_ms: int = 0
    long_slo_ttft_ms: Optional[int] = None
    long_slo_tpot_ms: Optional[int] = None

    def validate(self) -> None:
        if self.num_requests < 0:
            raise ValueError("num_requests must be >= 0")
        if not 0.0 <= self.long_ratio <= 1.0:
            raise ValueError("long_ratio must be within [0, 1]")
        if self.arrival_rate_per_s <= 0:
            raise ValueError("arrival_rate_per_s must be > 0")
        if self.start_ms < 0:
            raise ValueError("start_ms must be >= 0")
        for name in (
            "short_prompt_tokens",
            "long_prompt_tokens",
            "short_output_tokens",
            "long_output_tokens",
        ):
            lo, hi = getattr(self, name)
            if not (isinstance(lo, int) and isinstance(hi, int)):
                raise ValueError(f"{name} bounds must be integers")
            if lo < 1 or lo > hi:
                raise ValueError(
                    f"{name} must satisfy 1 <= min <= max, got {(lo, hi)}"
                )
        for name in ("long_slo_ttft_ms", "long_slo_tpot_ms"):
            val = getattr(self, name)
            if val is not None and (not isinstance(val, int) or val <= 0):
                raise ValueError(f"{name} must be a positive integer or None")


def generate_trace(config: Optional[TraceConfig] = None) -> List[Dict[str, Any]]:
    """Generate a deterministic mixed short/long request trace."""
    cfg = config or TraceConfig()
    cfg.validate()
    rng = random.Random(cfg.seed)
    requests: List[Dict[str, Any]] = []
    t_ms = float(cfg.start_ms)
    mean_interarrival_ms = 1000.0 / cfg.arrival_rate_per_s

    for i in range(cfg.num_requests):
        if i > 0:
            t_ms += rng.expovariate(1.0 / mean_interarrival_ms)
        is_long = rng.random() < cfg.long_ratio
        if is_long:
            kind = "long"
            p_lo, p_hi = cfg.long_prompt_tokens
            o_lo, o_hi = cfg.long_output_tokens
        else:
            kind = "short"
            p_lo, p_hi = cfg.short_prompt_tokens
            o_lo, o_hi = cfg.short_output_tokens
        rec: Dict[str, Any] = {
            "request_id": f"r{i:05d}",
            "arrival_ms": int(round(t_ms)),
            "kind": kind,
            "prompt_tokens": rng.randint(p_lo, p_hi),
            "max_output_tokens": rng.randint(o_lo, o_hi),
        }
        if is_long:
            if cfg.long_slo_ttft_ms is not None:
                rec["slo_ttft_ms"] = cfg.long_slo_ttft_ms
            if cfg.long_slo_tpot_ms is not None:
                rec["slo_tpot_ms"] = cfg.long_slo_tpot_ms
        requests.append(rec)
    return requests


def dump_jsonl(records: List[Dict[str, Any]]) -> str:
    """Serialize records as deterministic JSONL text."""
    lines = [
        json.dumps(rec, sort_keys=True, separators=(",", ":"))
        for rec in records
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def write_trace(
    path: str, config: Optional[TraceConfig] = None
) -> List[Dict[str, Any]]:
    """Generate a trace from config and write it as JSONL to ``path``."""
    cfg = config or TraceConfig()
    requests = generate_trace(cfg)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dump_jsonl(requests))
    return requests


def load_trace(path: str) -> List[Dict[str, Any]]:
    """Load a trace JSONL file and validate required fields."""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{lineno}: record must be a JSON object")
            for key in (
                "request_id",
                "arrival_ms",
                "kind",
                "prompt_tokens",
                "max_output_tokens",
            ):
                if key not in rec:
                    raise ValueError(f"{path}:{lineno}: missing {key!r}")
            if rec["kind"] not in ("short", "long"):
                raise ValueError(
                    f"{path}:{lineno}: kind must be 'short' or 'long'"
                )
            records.append(rec)
    return records


def config_to_dict(config: TraceConfig) -> Dict[str, Any]:
    """Plain-dict view of a TraceConfig (for report metadata)."""
    out = {}
    for f in fields(config):
        val = getattr(config, f.name)
        out[f.name] = list(val) if isinstance(val, tuple) else val
    return out
