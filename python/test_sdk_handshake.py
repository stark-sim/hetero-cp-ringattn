"""Unit tests for the v1/v2 worker handshake codec (003 FR-301).

Byte-level expectations mirror the Rust implementation in
``rust/src/distributed/protocol.rs`` / ``registry.rs``:
prefix = magic(b"HCPCAPS2") + payload_len(u32 LE) + reserved(4 zero bytes),
payload = compact UTF-8 JSON with fields in declaration order.
"""
import importlib.util
import os
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

# Load handshake.py directly (by path) so this codec test stays free of the
# package __init__ chain (which pulls torch/aioquic at import time).
_HANDSHAKE_PATH = Path(__file__).resolve().parent / "hcp_worker_sdk" / "handshake.py"
_spec = importlib.util.spec_from_file_location("hcp_sdk_handshake", _HANDSHAKE_PATH)
_hs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hs)

HANDSHAKE_V2_MAGIC = _hs.HANDSHAKE_V2_MAGIC
MAX_HANDSHAKE_V2_PAYLOAD = _hs.MAX_HANDSHAKE_V2_PAYLOAD
decode_handshake_any = _hs.decode_handshake_any
decode_handshake_legacy = _hs.decode_handshake_legacy
decode_handshake_v2 = _hs.decode_handshake_v2
encode_from_env = _hs.encode_from_env
encode_handshake_v2 = _hs.encode_handshake_v2
is_handshake_v2 = _hs.is_handshake_v2
normalize_backend = _hs.normalize_backend
normalize_link_hint = _hs.normalize_link_hint
parse_v2_prefix = _hs.parse_v2_prefix


def encode_handshake(domain_id: int, capacity_mb: int) -> bytes:
    return struct.pack("<QQ", int(domain_id), int(capacity_mb))


def decode_handshake(data: bytes):
    return struct.unpack("<QQ", data)


class TestHandshakeV1(unittest.TestCase):

    def test_v1_is_16_bytes_le_and_decodes_with_unknown_hints(self):
        data = encode_handshake(1, 6633)
        self.assertEqual(len(data), 16)
        self.assertEqual(data, struct.pack("<QQ", 1, 6633))
        self.assertFalse(is_handshake_v2(data))
        self.assertEqual(decode_handshake(data), (1, 6633))
        self.assertEqual(
            decode_handshake_any(data),
            {
                "domain_id": 1,
                "capacity_mb": 6633,
                "backend": "unknown",
                "link_hint": "unknown",
            },
        )

    def test_legacy_requires_exactly_16_bytes(self):
        with self.assertRaises(ValueError):
            decode_handshake_legacy(b"\x00" * 15)
        with self.assertRaises(ValueError):
            decode_handshake_legacy(b"\x00" * 17)


class TestHandshakeV2(unittest.TestCase):

    def test_v2_layout_matches_rust_ground_truth(self):
        data = encode_handshake_v2(1, 6633, "cuda", "tailscale")
        expected_payload = (
            b'{"domain_id":1,"capacity_mb":6633,"backend":"cuda","link_hint":"tailscale"}'
        )
        expected = (
            b"HCPCAPS2"
            + struct.pack("<II", len(expected_payload), 0)
            + expected_payload
        )
        self.assertEqual(data, expected)
        self.assertTrue(is_handshake_v2(data))
        self.assertEqual(len(data), 16 + len(expected_payload))
        self.assertEqual(parse_v2_prefix(data[:16]), len(expected_payload))

    def test_v2_roundtrip(self):
        data = encode_handshake_v2(0, 8192, "mps", "loopback")
        decoded = decode_handshake_v2(data)
        self.assertEqual(
            decoded,
            {
                "domain_id": 0,
                "capacity_mb": 8192,
                "backend": "mps",
                "link_hint": "loopback",
            },
        )
        self.assertEqual(decode_handshake_any(data), decoded)

    def test_unknown_strings_normalize_to_unknown(self):
        self.assertEqual(normalize_backend("HIP"), "rocm")
        self.assertEqual(normalize_backend("tpu"), "unknown")
        self.assertEqual(normalize_backend(""), "unknown")
        self.assertEqual(normalize_link_hint("local"), "loopback")
        self.assertEqual(normalize_link_hint("TS"), "tailscale")
        self.assertEqual(normalize_link_hint("carrier-pigeon"), "unknown")
        data = encode_handshake_v2(0, 100, "tpu", "weird")
        decoded = decode_handshake_v2(data)
        self.assertEqual(decoded["backend"], "unknown")
        self.assertEqual(decoded["link_hint"], "unknown")

    def test_v2_rejects_malformed_frames(self):
        good = encode_handshake_v2(1, 6633, "cuda", "tailscale")

        # Non-zero reserved bytes.
        bad = bytearray(good)
        bad[13] = 1
        with self.assertRaisesRegex(ValueError, "reserved"):
            decode_handshake_v2(bytes(bad))

        # Zero payload length.
        bad = bytearray(good)
        bad[8:12] = struct.pack("<I", 0)
        with self.assertRaisesRegex(ValueError, "out of range"):
            decode_handshake_v2(bytes(bad))

        # Oversized payload length.
        bad = bytearray(good)
        bad[8:12] = struct.pack("<I", MAX_HANDSHAKE_V2_PAYLOAD + 1)
        with self.assertRaisesRegex(ValueError, "out of range"):
            decode_handshake_v2(bytes(bad))

        # Truncated payload.
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            decode_handshake_v2(good[:-3])

        # Invalid JSON payload.
        bad_json = b"not-json"
        frame = HANDSHAKE_V2_MAGIC + struct.pack("<II", len(bad_json), 0) + bad_json
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            decode_handshake_v2(frame)

        # Prefix too short.
        with self.assertRaises(ValueError):
            decode_handshake_v2(b"HCPCAPS2" + b"\x00" * 4)

    def test_legacy_domain_colliding_with_magic_is_rejected(self):
        colliding_domain = int.from_bytes(HANDSHAKE_V2_MAGIC, "little")
        data = encode_handshake(colliding_domain, 8192)
        # The bytes start with the v2 magic, so decoders treat it as v2 and
        # fail closed on the out-of-range payload length (8192 > 4096).
        self.assertTrue(is_handshake_v2(data))
        with self.assertRaisesRegex(ValueError, "out of range"):
            decode_handshake_any(data)


class TestHandshakeEnvToggle(unittest.TestCase):

    def test_default_is_v1(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            data, version = encode_from_env(1, 4096)
        self.assertEqual(version, "v1")
        self.assertEqual(data, encode_handshake(1, 4096))

    def test_env_flag_selects_v2_with_hints(self):
        env = {
            "HCP_HANDSHAKE_V2": "1",
            "HCP_BACKEND_HINT": "rocm",
            "HCP_LINK_HINT": "tailscale",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            data, version = encode_from_env(1, 4096)
        self.assertEqual(version, "v2")
        decoded = decode_handshake_v2(data)
        self.assertEqual(decoded["domain_id"], 1)
        self.assertEqual(decoded["capacity_mb"], 4096)
        self.assertEqual(decoded["backend"], "rocm")
        self.assertEqual(decoded["link_hint"], "tailscale")

    def test_env_flag_without_hints_defaults_to_unknown(self):
        with mock.patch.dict(os.environ, {"HCP_HANDSHAKE_V2": "1"}, clear=True):
            data, version = encode_from_env(0, 8192)
        self.assertEqual(version, "v2")
        decoded = decode_handshake_v2(data)
        self.assertEqual(decoded["backend"], "unknown")
        self.assertEqual(decoded["link_hint"], "unknown")


if __name__ == "__main__":
    unittest.main()
