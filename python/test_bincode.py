"""Unit tests for Python bincode encoder/decoder against Rust ground truth."""
import unittest
import sys
sys.path.insert(0, "python")

from hcp_worker_sdk.bincode import (
    encode_command, decode_command,
    encode_response, decode_response,
    encode_handshake, decode_handshake,
)


class TestBincode(unittest.TestCase):

    def test_prefill_cmd(self):
        """Match Rust: WorkerCommand::Prefill { request_id, chunk, seq_offset, position_ids: None, layer_kv_capacities: None }"""
        data = encode_command("Prefill", request_id=1, chunk=[1, 2, 3], seq_offset=0)
        expected = bytes([
            0, 0, 0, 0,          # tag = 0
            1, 0, 0, 0, 0, 0, 0, 0,  # request_id = 1
            3, 0, 0, 0, 0, 0, 0, 0,  # vec len = 3
            1, 0, 0, 0, 0, 0, 0, 0,  # chunk[0] = 1
            2, 0, 0, 0, 0, 0, 0, 0,  # chunk[1] = 2
            3, 0, 0, 0, 0, 0, 0, 0,  # chunk[2] = 3
            0, 0, 0, 0, 0, 0, 0, 0,  # seq_offset = 0
            0,                   # position_ids = None
            0,                   # layer_kv_capacities = None
        ])
        self.assertEqual(data, expected)
        decoded = decode_command(data)
        self.assertEqual(decoded["kind"], "Prefill")
        self.assertEqual(decoded["request_id"], 1)
        self.assertEqual(decoded["chunk"], [1, 2, 3])
        self.assertEqual(decoded["seq_offset"], 0)
        self.assertIsNone(decoded["position_ids"])
        self.assertIsNone(decoded["layer_kv_capacities"])

    def test_decode_cmd(self):
        """Match Rust: WorkerCommand::Decode { request_id: 1, token: 42 }"""
        data = encode_command("Decode", request_id=1, token=42)
        expected = bytes([
            1, 0, 0, 0,          # tag = 1
            1, 0, 0, 0, 0, 0, 0, 0,  # request_id = 1
            42, 0, 0, 0, 0, 0, 0, 0,  # token = 42
        ])
        self.assertEqual(data, expected)
        decoded = decode_command(data)
        self.assertEqual(decoded["kind"], "Decode")
        self.assertEqual(decoded["request_id"], 1)
        self.assertEqual(decoded["token"], 42)

    def test_sync_global_seq_len_cmd(self):
        """Match Rust: WorkerCommand::SyncGlobalSeqLen { request_id: 1, len: 11 }"""
        data = encode_command("SyncGlobalSeqLen", request_id=1, global_seq_len=11)
        expected = bytes([
            5, 0, 0, 0,          # tag = 5
            1, 0, 0, 0, 0, 0, 0, 0,  # request_id = 1
            11, 0, 0, 0, 0, 0, 0, 0,  # global_seq_len = 11
        ])
        self.assertEqual(data, expected)
        decoded = decode_command(data)
        self.assertEqual(decoded["kind"], "SyncGlobalSeqLen")
        self.assertEqual(decoded["request_id"], 1)
        self.assertEqual(decoded["global_seq_len"], 11)

    def test_shutdown_cmd(self):
        """Match Rust: WorkerCommand::Shutdown"""
        data = encode_command("Shutdown")
        expected = bytes([
            9, 0, 0, 0,          # tag = 9
        ])
        self.assertEqual(data, expected)
        decoded = decode_command(data)
        self.assertEqual(decoded["kind"], "Shutdown")

    def test_prefill_done_resp(self):
        """Match Rust: WorkerResponse::PrefillDone { request_id: 1, last_logits_bytes: vec![0xAB, 0xCD], global_seq_len: 11 }"""
        data = encode_response("PrefillDone", request_id=1, last_logits_bytes=bytes([0xAB, 0xCD]), global_seq_len=11)
        expected = bytes([
            0, 0, 0, 0,          # tag = 0
            1, 0, 0, 0, 0, 0, 0, 0,  # request_id = 1
            2, 0, 0, 0, 0, 0, 0, 0,  # bytes len = 2
            0xAB, 0xCD,          # bytes
            11, 0, 0, 0, 0, 0, 0, 0,  # global_seq_len = 11
        ])
        self.assertEqual(data, expected)
        decoded = decode_response(data)
        self.assertEqual(decoded["kind"], "PrefillDone")
        self.assertEqual(decoded["request_id"], 1)
        self.assertEqual(decoded["last_logits_bytes"], bytes([0xAB, 0xCD]))
        self.assertEqual(decoded["global_seq_len"], 11)

    def test_standalone_cp1_tags_rejected(self):
        """004: standalone CP=1 tags 10/11 must fail closed in the Python worker."""
        from hcp_worker_sdk.bincode import CMD_STANDALONE_PREFILL, CMD_STANDALONE_DECODE
        self.assertEqual(CMD_STANDALONE_PREFILL, 10)
        self.assertEqual(CMD_STANDALONE_DECODE, 11)
        for tag in (CMD_STANDALONE_PREFILL, CMD_STANDALONE_DECODE):
            with self.assertRaises(NotImplementedError):
                decode_command(bytes([tag, 0, 0, 0]))

    def test_handshake(self):
        """Match Rust: WorkerHandshake { domain_id: 0, capacity_mb: 4096 }"""
        data = encode_handshake(0, 4096)
        expected = bytes([
            0, 0, 0, 0, 0, 0, 0, 0,  # domain_id = 0
            0, 16, 0, 0, 0, 0, 0, 0,  # capacity_mb = 4096
        ])
        self.assertEqual(data, expected)
        domain_id, capacity_mb = decode_handshake(data)
        self.assertEqual(domain_id, 0)
        self.assertEqual(capacity_mb, 4096)


if __name__ == "__main__":
    unittest.main(verbosity=2)
