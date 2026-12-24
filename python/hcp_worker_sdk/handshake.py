"""Handshake v1/v2 codec for HCP worker -> coordinator (003 FR-301).

Layouts (little-endian):

- v1 (legacy, 16 bytes): ``domain_id u64`` + ``capacity_mb u64``.
- v2: 16-byte prefix ``magic b"HCPCAPS2"`` + ``payload_len u32`` +
  4 reserved zero bytes, followed by a UTF-8 JSON object
  ``{"domain_id": u64, "capacity_mb": u64, "backend": str, "link_hint": str}``
  with ``1 <= payload_len <= 4096``.

Unknown backend / link strings normalize to ``"unknown"`` (never an error),
matching the Rust side (``rust/src/distributed/registry.rs``).
"""
from __future__ import annotations

import json
import struct
from typing import Any, Dict, Tuple

HANDSHAKE_V2_MAGIC = b"HCPCAPS2"
HANDSHAKE_V2_PREFIX_SIZE = 16
MAX_HANDSHAKE_V2_PAYLOAD = 4096
LEGACY_HANDSHAKE_SIZE = 16

_BACKENDS = {"cuda", "rocm", "mps", "cpu", "unknown"}
_LINKS = {"loopback", "lan", "tailscale", "unknown"}


def normalize_backend(value: str) -> str:
    v = (value or "").strip().lower()
    if v == "hip":
        return "rocm"
    return v if v in _BACKENDS else "unknown"


def normalize_link_hint(value: str) -> str:
    v = (value or "").strip().lower()
    if v == "local":
        return "loopback"
    if v == "ts":
        return "tailscale"
    return v if v in _LINKS else "unknown"


def is_handshake_v2(data: bytes) -> bool:
    """True when ``data`` starts with the handshake-v2 magic."""
    return len(data) >= 8 and data[:8] == HANDSHAKE_V2_MAGIC


def encode_handshake_v2(
    domain_id: int,
    capacity_mb: int,
    backend: str = "unknown",
    link_hint: str = "unknown",
) -> bytes:
    """Encode a handshake-v2 capability report."""
    payload = json.dumps(
        {
            "domain_id": int(domain_id),
            "capacity_mb": int(capacity_mb),
            "backend": normalize_backend(backend),
            "link_hint": normalize_link_hint(link_hint),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    if not payload or len(payload) > MAX_HANDSHAKE_V2_PAYLOAD:
        raise ValueError(
            f"handshake v2 payload length {len(payload)} out of range "
            f"(1..={MAX_HANDSHAKE_V2_PAYLOAD})"
        )
    return HANDSHAKE_V2_MAGIC + struct.pack("<II", len(payload), 0) + payload


def parse_v2_prefix(prefix: bytes) -> int:
    """Validate a handshake-v2 prefix and return ``payload_len``."""
    if len(prefix) != HANDSHAKE_V2_PREFIX_SIZE:
        raise ValueError(
            f"handshake v2 prefix must be {HANDSHAKE_V2_PREFIX_SIZE} bytes, got {len(prefix)}"
        )
    if prefix[:8] != HANDSHAKE_V2_MAGIC:
        raise ValueError("handshake v2 magic mismatch")
    payload_len, reserved = struct.unpack("<II", prefix[8:16])
    if reserved != 0:
        raise ValueError("handshake v2 reserved bytes must be zero")
    if payload_len == 0 or payload_len > MAX_HANDSHAKE_V2_PAYLOAD:
        raise ValueError(
            f"handshake v2 payload length {payload_len} out of range "
            f"(1..={MAX_HANDSHAKE_V2_PAYLOAD})"
        )
    return int(payload_len)


def decode_handshake_v2(data: bytes) -> Dict[str, Any]:
    """Decode a complete handshake-v2 frame (prefix + JSON payload)."""
    if len(data) < HANDSHAKE_V2_PREFIX_SIZE:
        raise ValueError("handshake v2 frame truncated before payload length")
    payload_len = parse_v2_prefix(data[:HANDSHAKE_V2_PREFIX_SIZE])
    payload = data[HANDSHAKE_V2_PREFIX_SIZE:]
    if len(payload) != payload_len:
        raise ValueError(
            f"handshake v2 payload length mismatch: header={payload_len}, actual={len(payload)}"
        )
    try:
        obj = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"handshake v2 payload is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict) or "domain_id" not in obj or "capacity_mb" not in obj:
        raise ValueError("handshake v2 payload must be a JSON object with domain_id/capacity_mb")
    return {
        "domain_id": int(obj["domain_id"]),
        "capacity_mb": int(obj["capacity_mb"]),
        "backend": normalize_backend(str(obj.get("backend", "unknown"))),
        "link_hint": normalize_link_hint(str(obj.get("link_hint", "unknown"))),
    }


def decode_handshake_legacy(data: bytes) -> Dict[str, Any]:
    """Decode a 16-byte legacy handshake into the normalized capability dict."""
    if len(data) != LEGACY_HANDSHAKE_SIZE:
        raise ValueError(
            f"legacy handshake must be {LEGACY_HANDSHAKE_SIZE} bytes, got {len(data)}"
        )
    domain_id, capacity_mb = struct.unpack("<QQ", data)
    return {
        "domain_id": int(domain_id),
        "capacity_mb": int(capacity_mb),
        "backend": "unknown",
        "link_hint": "unknown",
    }


def decode_handshake_any(data: bytes) -> Dict[str, Any]:
    """Decode either a v1 (16-byte) or v2 (prefix + JSON) handshake."""
    if is_handshake_v2(data):
        return decode_handshake_v2(data)
    return decode_handshake_legacy(data)


def encode_from_env(domain_id: int, capacity_mb: int) -> Tuple[bytes, str]:
    """Encode the handshake selected by environment.

    ``HCP_HANDSHAKE_V2=1`` selects the v2 capability report (backend from
    ``HCP_BACKEND_HINT``, link from ``HCP_LINK_HINT``); otherwise legacy v1.
    Returns ``(frame_bytes, "v2"|"v1")``.
    """
    import os

    if os.environ.get("HCP_HANDSHAKE_V2", "") in ("1", "true", "TRUE", "yes"):
        backend = os.environ.get("HCP_BACKEND_HINT", "unknown")
        link_hint = os.environ.get("HCP_LINK_HINT", "unknown")
        return encode_handshake_v2(domain_id, capacity_mb, backend, link_hint), "v2"
    return (
        struct.pack("<QQ", int(domain_id), int(capacity_mb)) + b"",
        "v1",
    )
