#!/usr/bin/env python3
"""G0-B fail-closed unit tests for the Python worker SDK (FR-102 / FR-103).

Run:
    python3 python/test_sdk_fail_closed.py

The local python3 usually has neither torch nor aioquic installed, so minimal
stub modules are injected into sys.modules before importing the SDK.  These
tests only exercise protocol / control-flow logic (fake streams, fake
backends); no real tensor math or QUIC I/O is involved.
"""

import asyncio
import json
import os
import struct
import sys
import types
import unittest

PY_DIR = os.path.dirname(os.path.abspath(__file__))
if PY_DIR not in sys.path:
    sys.path.insert(0, PY_DIR)


def _install_stubs():
    if "torch" not in sys.modules:
        torch = types.ModuleType("torch")

        class _DType:
            def __init__(self, name):
                self.name = name

            def __repr__(self):
                return "torch." + self.name

        torch.float32 = _DType("float32")
        torch.bfloat16 = _DType("bfloat16")
        torch.float16 = _DType("float16")
        torch.long = _DType("int64")
        torch.Tensor = object
        torch.device = lambda spec: types.SimpleNamespace(
            type=str(spec).split(":")[0], index=None
        )
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        sys.modules["torch"] = torch

    if "aioquic" not in sys.modules:
        aioquic = types.ModuleType("aioquic")
        aioquic.__path__ = []
        asyncio_mod = types.ModuleType("aioquic.asyncio")
        asyncio_mod.__path__ = []
        client_mod = types.ModuleType("aioquic.asyncio.client")
        server_mod = types.ModuleType("aioquic.asyncio.server")
        quic_mod = types.ModuleType("aioquic.quic")
        quic_mod.__path__ = []
        config_mod = types.ModuleType("aioquic.quic.configuration")
        tls_mod = types.ModuleType("aioquic.tls")

        async def _connect(*_a, **_kw):
            raise ConnectionError("aioquic stub: connect unavailable in unit tests")

        async def _serve(*_a, **_kw):
            raise ConnectionError("aioquic stub: serve unavailable in unit tests")

        class _QuicConfiguration:
            def __init__(self, *a, **kw):
                pass

            def load_cert_chain(self, *a, **kw):
                pass

        client_mod.connect = _connect
        server_mod.serve = _serve
        config_mod.QuicConfiguration = _QuicConfiguration
        tls_mod.SessionTicket = object
        asyncio_mod.client = client_mod
        asyncio_mod.server = server_mod
        quic_mod.configuration = config_mod
        aioquic.asyncio = asyncio_mod
        aioquic.quic = quic_mod
        aioquic.tls = tls_mod
        for name, mod in {
            "aioquic": aioquic,
            "aioquic.asyncio": asyncio_mod,
            "aioquic.asyncio.client": client_mod,
            "aioquic.asyncio.server": server_mod,
            "aioquic.quic": quic_mod,
            "aioquic.quic.configuration": config_mod,
            "aioquic.tls": tls_mod,
        }.items():
            sys.modules[name] = mod


_install_stubs()

from hcp_worker_sdk.types import KvBlock, WorkerCommand, WorkerResponse  # noqa: E402
from hcp_worker_sdk.backend import HcpWorkerBackend  # noqa: E402
from hcp_worker_sdk.quic_transport import QuicKvTransport  # noqa: E402
from hcp_worker_sdk.quic_server import QuicWorkerServer  # noqa: E402
from hcp_worker_sdk.cp_server import CpVllmWorkerServer  # noqa: E402
from hcp_worker_sdk.server import HcpWorkerServer  # noqa: E402


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class _ScriptedReader:
    """readexactly() driven by a script of bytes / exception instances."""

    def __init__(self, script):
        self._script = list(script)

    async def readexactly(self, n):
        if not self._script:
            raise asyncio.IncompleteReadError(b"", n)
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if len(item) != n:
            raise AssertionError("script item len %d != requested %d" % (len(item), n))
        return item


def _transport_with_script(script, recv_dummy_done=False):
    t = QuicKvTransport(_ScriptedReader(script), writer=None, device="cpu")
    t._recv_dummy_done = recv_dummy_done
    return t


class _FakeRecvTransport:
    def __init__(self, results):
        self._results = list(results)
        self.recv_calls = 0

    async def _recv_kv_block(self):
        self.recv_calls += 1
        if not self._results:
            return None
        return self._results.pop(0)


class _FakeSendTransport:
    def __init__(self):
        self.sent = []

    async def _send_kv_block(self, block):
        self.sent.append(block)


class _FakeCpBackend:
    def __init__(self, num_layers=2, global_seq_len=8, block_size=4,
                 combined_table=None):
        self.num_layers = num_layers
        self._global_seq_len = global_seq_len
        self.block_size = block_size
        self._combined_block_table = (
            list(combined_table) if combined_table is not None else [0, 1, 2, 3]
        )
        self.applied = []
        self.seq_lens = []
        self.blocks_created = []

    def get_kv_block(self, layer_idx, seq_start, seq_end):
        blk = KvBlock(layer_idx, seq_start, seq_end, k=None, v=None)
        self.blocks_created.append(blk)
        return blk

    def apply_peer_kv(self, layer_idx, peer_block, rotate_delta=0):
        self.applied.append((layer_idx, peer_block, rotate_delta))

    def set_global_seq_len(self, length):
        self.seq_lens.append(length)
        self._global_seq_len = length

    def prefill_with_context_kv(self, chunk, seq_offset, context_kv,
                                context_len=None):
        raise AssertionError("not used in this test")


class _FakeServerBackend:
    def __init__(self, num_layers=2, prefill_exc=None, decode_exc=None):
        self.num_layers = num_layers
        self.prefill_exc = prefill_exc
        self.decode_exc = decode_exc
        self.released = []
        self.applied = []
        self.blocks_created = []

    def prefill(self, chunk, seq_offset, position_ids=None):
        if self.prefill_exc is not None:
            raise self.prefill_exc
        raise AssertionError("not used in this test")

    def decode(self, token):
        if self.decode_exc is not None:
            raise self.decode_exc
        raise AssertionError("not used in this test")

    def get_kv_block(self, layer_idx, seq_start, seq_end):
        blk = KvBlock(layer_idx, seq_start, seq_end, k=None, v=None)
        self.blocks_created.append(blk)
        return blk

    def apply_peer_kv(self, layer_idx, peer_block):
        self.applied.append((layer_idx, peer_block))

    def release_request(self, request_id):
        self.released.append(request_id)


class _FakeTcpTransport:
    def __init__(self, result=None):
        self.result = result
        self.sent = []

    def exchange_kv_block(self, block):
        self.sent.append(block)
        return self.result


class _MinimalBackend(HcpWorkerBackend):
    def load_model(self, model_dir, device):
        pass

    def prefill(self, chunk, seq_offset, position_ids=None):
        return None, 0

    def decode(self, token):
        return None

    def get_kv_block(self, layer_idx, seq_start, seq_end):
        return None

    def apply_peer_kv(self, layer_idx, peer_block):
        pass

    @property
    def capacity_mb(self):
        return 1

    @property
    def num_layers(self):
        return 1

    @property
    def num_heads(self):
        return 1

    @property
    def head_dim(self):
        return 1


# ---------------------------------------------------------------------------
# 1. QuicKvTransport._recv_kv_block must fail closed (FR-103)
# ---------------------------------------------------------------------------
class QuicTransportFailClosedTest(unittest.TestCase):
    def _assert_connection_error(self, transport, needle):
        with self.assertRaises(ConnectionError) as ctx:
            asyncio.run(transport._recv_kv_block())
        self.assertIn(needle, str(ctx.exception))

    def test_dummy_handshake_eof_raises(self):
        t = _transport_with_script(
            [asyncio.IncompleteReadError(b"", 1)], recv_dummy_done=False
        )
        self._assert_connection_error(t, "dummy handshake")

    def test_header_eof_raises(self):
        for exc in (
            asyncio.IncompleteReadError(b"", 4),
            ConnectionResetError("reset"),
        ):
            t = _transport_with_script([exc], recv_dummy_done=True)
            self._assert_connection_error(t, "before block header")

    def test_metadata_truncated_raises(self):
        t = _transport_with_script(
            [struct.pack(">I", 16), asyncio.IncompleteReadError(b"{}", 16)],
            recv_dummy_done=True,
        )
        self._assert_connection_error(t, "block metadata")

    def test_payload_truncated_raises(self):
        meta = json.dumps({
            "layer_idx": 0,
            "global_seq_start": 0,
            "global_seq_end": 4,
            "k_shape": [1, 1, 4, 2],
            "v_shape": [1, 1, 4, 2],
            "k_bytes": 32,
            "v_bytes": 32,
        }).encode()
        for script in (
            # truncated while reading k payload
            [struct.pack(">I", len(meta)), meta,
             asyncio.IncompleteReadError(b"\x00" * 8, 32)],
            # k complete, truncated while reading v payload
            [struct.pack(">I", len(meta)), meta, b"\x00" * 32,
             ConnectionResetError("reset")],
        ):
            t = _transport_with_script(script, recv_dummy_done=True)
            self._assert_connection_error(t, "block payload")


# ---------------------------------------------------------------------------
# 2. CpVllmWorkerServer context-passing KV helpers (FR-103, out/in fix)
# ---------------------------------------------------------------------------
class CpVllmWorkerServerFailClosedTest(unittest.TestCase):
    def _make_server(self, domain_id=1, num_domains=2, backend=None):
        backend = backend or _FakeCpBackend()
        server = CpVllmWorkerServer(
            backend, domain_id=domain_id, num_domains=num_domains, device="cpu"
        )
        return server, backend

    def test_send_own_kv_requires_out_transport(self):
        server, _ = self._make_server(domain_id=0, num_domains=2)
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(server._send_own_kv())
        self.assertIn("kv_transport_out", str(ctx.exception))

    def test_send_own_kv_uses_out_transport_for_all_layers(self):
        server, backend = self._make_server(domain_id=0, num_domains=2)
        out = _FakeSendTransport()
        server.kv_transport_out = out
        server.seq_offset = 4
        asyncio.run(server._send_own_kv())
        self.assertEqual(len(out.sent), backend.num_layers)
        self.assertEqual([b.layer_idx for b in out.sent], [0, 1])
        self.assertEqual([(b.global_seq_start, b.global_seq_end) for b in out.sent],
                         [(4, 8), (4, 8)])

    def test_send_own_kv_single_domain_is_noop(self):
        server, backend = self._make_server(domain_id=0, num_domains=1)
        asyncio.run(server._send_own_kv())  # no transport needed
        self.assertEqual(backend.blocks_created, [])

    def test_recv_all_context_kv_requires_in_transport(self):
        server, _ = self._make_server(domain_id=1, num_domains=2)
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(server._recv_all_context_kv())
        self.assertIn("kv_transport_in", str(ctx.exception))

    def test_recv_all_context_kv_none_block_raises_connection_error(self):
        server, _ = self._make_server(domain_id=1, num_domains=2)
        server.kv_transport_in = _FakeRecvTransport([None])
        with self.assertRaises(ConnectionError) as ctx:
            asyncio.run(server._recv_all_context_kv())
        self.assertIn("before context layer 0", str(ctx.exception))

    def test_recv_all_context_kv_partial_stream_raises(self):
        server, _ = self._make_server(domain_id=1, num_domains=2)
        b0 = KvBlock(0, 0, 4, k=None, v=None)
        server.kv_transport_in = _FakeRecvTransport([b0, None])
        with self.assertRaises(ConnectionError) as ctx:
            asyncio.run(server._recv_all_context_kv())
        self.assertIn("before context layer 1", str(ctx.exception))

    def test_recv_all_context_kv_out_of_order_layer_raises(self):
        server, _ = self._make_server(domain_id=1, num_domains=2)
        server.kv_transport_in = _FakeRecvTransport([KvBlock(1, 0, 4, k=None, v=None)])
        with self.assertRaises(ConnectionError) as ctx:
            asyncio.run(server._recv_all_context_kv())
        self.assertIn("out of order", str(ctx.exception))

    def test_recv_all_context_kv_happy_path(self):
        server, backend = self._make_server(domain_id=1, num_domains=2)
        blocks = [KvBlock(i, 0, 4, k=None, v=None) for i in range(backend.num_layers)]
        server.kv_transport_in = _FakeRecvTransport(blocks)
        got = asyncio.run(server._recv_all_context_kv())
        self.assertEqual(got, blocks)

    def test_recv_and_apply_peer_kv_requires_in_transport(self):
        server, _ = self._make_server(domain_id=0, num_domains=2)
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(server._recv_and_apply_peer_kv())
        self.assertIn("kv_transport_in", str(ctx.exception))

    def test_recv_and_apply_peer_kv_none_block_raises(self):
        server, _ = self._make_server(domain_id=0, num_domains=2)
        server.kv_transport_in = _FakeRecvTransport([None])
        with self.assertRaises(ConnectionError) as ctx:
            asyncio.run(server._recv_and_apply_peer_kv())
        self.assertIn("before peer layer 0", str(ctx.exception))

    def test_recv_and_apply_peer_kv_happy_path_updates_seq_len(self):
        server, backend = self._make_server(domain_id=0, num_domains=2)
        blocks = [KvBlock(i, 4, 8, k=None, v=None) for i in range(backend.num_layers)]
        server.kv_transport_in = _FakeRecvTransport(blocks)
        asyncio.run(server._recv_and_apply_peer_kv())
        self.assertEqual(backend.applied, [(0, blocks[0], 0), (1, blocks[1], 0)])
        # max(_global_seq_len=8, len(combined_table)=4 * block_size=4) == 16
        self.assertEqual(backend.seq_lens, [16])

    def test_dispatch_prefill_missing_transport_returns_error(self):
        server, _ = self._make_server(domain_id=1, num_domains=2)
        resp = asyncio.run(server._dispatch_command({
            "kind": "Prefill",
            "request_id": 9,
            "chunk": [1, 2],
            "seq_offset": 0,
        }))
        self.assertEqual(resp["kind"], "Error")
        self.assertEqual(resp["request_id"], 9)
        self.assertIn("RuntimeError", resp["msg"])
        self.assertIn("kv_transport_in", resp["msg"])

    def test_dispatch_prefill_closed_stream_returns_error(self):
        server, _ = self._make_server(domain_id=1, num_domains=2)
        server.kv_transport_in = _FakeRecvTransport([None])
        resp = asyncio.run(server._dispatch_command({
            "kind": "Prefill",
            "request_id": 10,
            "chunk": [1, 2],
            "seq_offset": 0,
        }))
        self.assertEqual(resp["kind"], "Error")
        self.assertEqual(resp["request_id"], 10)
        self.assertIn("ConnectionError", resp["msg"])
        self.assertNotIn("IndexError", resp["msg"])


# ---------------------------------------------------------------------------
# 3. QuicWorkerServer command dispatch + ring guards (FR-102 / FR-103)
# ---------------------------------------------------------------------------
class QuicWorkerServerFailClosedTest(unittest.TestCase):
    def _make_server(self, domain_id=1, num_domains=2, ring_mode="python",
                     backend=None):
        backend = backend or _FakeServerBackend()
        server = QuicWorkerServer(
            backend, domain_id=domain_id, num_domains=num_domains,
            device="cpu", ring_mode=ring_mode,
        )
        return server, backend

    def test_dispatch_release_request_calls_backend(self):
        server, backend = self._make_server()
        resp = asyncio.run(server._dispatch_command(
            {"kind": "ReleaseRequest", "request_id": 42}
        ))
        self.assertIsNone(resp)
        self.assertEqual(backend.released, [42])

    def test_dispatch_release_request_without_backend_method_is_noop(self):
        server, _ = self._make_server(backend=types.SimpleNamespace())
        resp = asyncio.run(server._dispatch_command(
            {"kind": "ReleaseRequest", "request_id": 42}
        ))
        self.assertIsNone(resp)

    def test_dispatch_sync_global_seq_len(self):
        server, _ = self._make_server()
        resp = asyncio.run(server._dispatch_command(
            {"kind": "SyncGlobalSeqLen", "global_seq_len": 12}
        ))
        self.assertIsNone(resp)
        self.assertEqual(server.global_seq_len, 12)

    def test_dispatch_unknown_command_returns_error(self):
        server, _ = self._make_server()
        resp = asyncio.run(server._dispatch_command(
            {"kind": "Bogus", "request_id": 3}
        ))
        self.assertEqual(resp["kind"], "Error")
        self.assertEqual(resp["request_id"], 3)
        self.assertIn("unknown command: Bogus", resp["msg"])

    def test_dispatch_prefill_failure_becomes_error_response(self):
        backend = _FakeServerBackend(prefill_exc=RuntimeError("boom"))
        server, _ = self._make_server(num_domains=1, backend=backend)
        resp = asyncio.run(server._dispatch_command({
            "kind": "Prefill",
            "request_id": 5,
            "chunk": [1],
            "seq_offset": 0,
        }))
        self.assertEqual(resp["kind"], "Error")
        self.assertEqual(resp["request_id"], 5)
        self.assertIn("RuntimeError: boom", resp["msg"])

    def test_dispatch_decode_failure_becomes_error_response(self):
        backend = _FakeServerBackend(decode_exc=ValueError("bad token"))
        server, _ = self._make_server(num_domains=1, backend=backend)
        resp = asyncio.run(server._dispatch_command({
            "kind": "Decode",
            "request_id": 6,
            "token": 3,
        }))
        self.assertEqual(resp["kind"], "Error")
        self.assertEqual(resp["request_id"], 6)
        self.assertIn("ValueError: bad token", resp["msg"])

    def test_exchange_kv_ring_requires_transports(self):
        server, _ = self._make_server(num_domains=2)
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(server._exchange_kv_ring(prefill=True))
        self.assertIn("KV transports are not initialized", str(ctx.exception))

    def test_exchange_kv_ring_single_domain_noop(self):
        server, _ = self._make_server(num_domains=1)
        asyncio.run(server._exchange_kv_ring(prefill=True))

    def test_exchange_kv_ring_decode_skips(self):
        server, _ = self._make_server(num_domains=2)
        asyncio.run(server._exchange_kv_ring(prefill=False))

    def test_exchange_kv_ring_none_peer_block_raises(self):
        server, _ = self._make_server(num_domains=2)
        server.kv_transport_out = _FakeSendTransport()
        server.kv_transport_in = _FakeRecvTransport([None])
        server.seq_offset = 0
        server.global_seq_len = 4
        with self.assertRaises(ConnectionError) as ctx:
            asyncio.run(server._exchange_kv_ring(prefill=True))
        self.assertIn("missing peer KV block at layer 0 round 0", str(ctx.exception))

    def test_exchange_kv_ring_happy_path(self):
        server, backend = self._make_server(num_domains=2)
        out = _FakeSendTransport()
        peer_blocks = [KvBlock(0, 4, 8, k=None, v=None),
                       KvBlock(1, 4, 8, k=None, v=None)]
        server.kv_transport_out = out
        server.kv_transport_in = _FakeRecvTransport(peer_blocks)
        server.seq_offset = 0
        server.global_seq_len = 4
        asyncio.run(server._exchange_kv_ring(prefill=True))
        self.assertEqual(len(out.sent), backend.num_layers)
        self.assertEqual(backend.applied,
                         [(0, peer_blocks[0]), (1, peer_blocks[1])])

    def test_prefill_ring_exact_python_requires_transports(self):
        server, _ = self._make_server(num_domains=2, ring_mode="python")
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(server._prefill_ring_exact([1, 2]))
        self.assertIn("KV transports are not initialized", str(ctx.exception))

    def test_prefill_ring_exact_rust_requires_rust_peer(self):
        server, _ = self._make_server(num_domains=2, ring_mode="rust")
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(server._prefill_ring_exact([1, 2]))
        self.assertIn("rust_peer", str(ctx.exception))


# ---------------------------------------------------------------------------
# 4. HcpWorkerServer (TCP/JSON) dispatch + ring guards (FR-102 / FR-103)
# ---------------------------------------------------------------------------
class HcpWorkerServerFailClosedTest(unittest.TestCase):
    def _make_server(self, backend=None, transport=None, domain_id=0,
                     num_domains=2):
        backend = backend or _FakeServerBackend()
        return HcpWorkerServer(backend, transport, domain_id, num_domains)

    def test_worker_command_release_request_roundtrip(self):
        cmd = WorkerCommand.release_request(7)
        self.assertEqual(cmd.kind, "ReleaseRequest")
        self.assertEqual(cmd.request_id, 7)
        d = cmd.to_dict()
        self.assertEqual(d, {"kind": "ReleaseRequest", "request_id": 7})
        back = WorkerCommand.from_dict(d)
        self.assertEqual(back.kind, "ReleaseRequest")
        self.assertEqual(back.request_id, 7)
        # commands without request_id keep the field unset
        self.assertIsNone(WorkerCommand.prefill([1], 0).request_id)
        self.assertNotIn("request_id", WorkerCommand.decode(3).to_dict())

    def test_dispatch_release_request_calls_backend(self):
        backend = _FakeServerBackend()
        server = self._make_server(backend=backend, num_domains=1)
        resp = server._dispatch_command(WorkerCommand.release_request(7))
        self.assertIsNone(resp)
        self.assertEqual(backend.released, [7])

    def test_dispatch_release_request_without_backend_method_is_noop(self):
        server = self._make_server(backend=types.SimpleNamespace(), num_domains=1)
        resp = server._dispatch_command(WorkerCommand.release_request(7))
        self.assertIsNone(resp)

    def test_dispatch_sync_global_seq_len(self):
        server = self._make_server(num_domains=1)
        resp = server._dispatch_command(WorkerCommand.sync_global_seq_len(10))
        self.assertIsNone(resp)
        self.assertEqual(server.global_seq_len, 10)

    def test_dispatch_unknown_command_returns_error_response(self):
        server = self._make_server(num_domains=1)
        resp = server._dispatch_command(WorkerCommand(kind="Bogus"))
        self.assertEqual(resp.kind, "Error")
        self.assertIn("unknown command: Bogus", resp.error)

    def test_dispatch_prefill_exception_becomes_error_response(self):
        backend = _FakeServerBackend(prefill_exc=RuntimeError("boom"))
        server = self._make_server(backend=backend, num_domains=1)
        resp = server._dispatch_command(WorkerCommand.prefill([1, 2], 0))
        self.assertEqual(resp.kind, "Error")
        self.assertIn("prefill failed: RuntimeError: boom", resp.error)

    def test_dispatch_decode_exception_becomes_error_response(self):
        backend = _FakeServerBackend(decode_exc=ValueError("bad token"))
        server = self._make_server(backend=backend, num_domains=1)
        resp = server._dispatch_command(WorkerCommand.decode(3))
        self.assertEqual(resp.kind, "Error")
        self.assertIn("decode failed: ValueError: bad token", resp.error)

    def test_exchange_kv_ring_missing_transport_raises(self):
        server = self._make_server(num_domains=2)
        with self.assertRaises(RuntimeError) as ctx:
            server._exchange_kv_ring(prefill=True)
        self.assertIn("transport is not initialized", str(ctx.exception))

    def test_exchange_kv_ring_single_domain_noop(self):
        server = self._make_server(num_domains=1)
        server._exchange_kv_ring(prefill=True)  # no transport needed

    def test_exchange_kv_ring_decode_skips(self):
        server = self._make_server(num_domains=2)
        server._exchange_kv_ring(prefill=False)  # no transport needed

    def test_exchange_kv_ring_none_peer_block_raises(self):
        server = self._make_server(transport=_FakeTcpTransport(None),
                                   num_domains=2)
        server.seq_offset = 0
        server.global_seq_len = 4
        with self.assertRaises(ConnectionError) as ctx:
            server._exchange_kv_ring(prefill=True)
        self.assertIn("missing peer KV block at layer 0 round 0", str(ctx.exception))

    def test_exchange_kv_ring_happy_path(self):
        peer_blocks = [KvBlock(0, 4, 8, k=None, v=None),
                       KvBlock(1, 4, 8, k=None, v=None)]
        backend = _FakeServerBackend(num_layers=2)
        transport = _FakeTcpTransport(None)
        server = self._make_server(backend=backend, transport=transport,
                                   num_domains=2)
        server.seq_offset = 0
        server.global_seq_len = 4
        # num_domains=2 -> one exchange per layer; return the block for each
        results = list(peer_blocks)
        transport.exchange_kv_block = lambda block: results.pop(0)
        server._exchange_kv_ring(prefill=True)
        self.assertEqual(backend.applied,
                         [(0, peer_blocks[0]), (1, peer_blocks[1])])


# ---------------------------------------------------------------------------
# 5. Backend release_request implementations
# ---------------------------------------------------------------------------
class BackendReleaseRequestTest(unittest.TestCase):
    def test_base_default_release_request_is_noop(self):
        b = _MinimalBackend()
        self.assertIsNone(b.release_request(123))
        self.assertIsNone(b.release_request(123))  # idempotent

    def test_transformers_backend_release_request(self):
        from hcp_transformers_quic_worker import TransformersBackend
        b = object.__new__(TransformersBackend)
        b._num_layers = 2
        b._history = [1, 2, 3]
        b._past_key_values = object()
        b._layer_kv_start = [4, 4]
        b._ring_my_start = 0
        b._ring_my_end = 3
        b._ring_my_len = 3
        b._ring_prefill_total = 6
        b._ring_domain_id = 0
        b._ring_num_domains = 2

        b.release_request(1)
        self.assertEqual(b._history, [])
        self.assertIsNone(b._past_key_values)
        self.assertEqual(b._layer_kv_start, [0, 0])
        for attr in (
            "_ring_my_start", "_ring_my_end", "_ring_my_len",
            "_ring_prefill_total", "_ring_domain_id", "_ring_num_domains",
        ):
            self.assertFalse(hasattr(b, attr), attr)
        b.release_request(1)  # idempotent (ring attrs already gone)

    def test_vllm_backend_release_request(self):
        from hcp_vllm_worker import VllmBackend
        b = object.__new__(VllmBackend)
        b._history = [1, 2]
        b.release_request(1)
        self.assertEqual(b._history, [])
        b.release_request(1)  # idempotent

    def test_vllm_block_ring_plugins_release_request(self):
        from hcp_vllm_block_ring_plugin import VllmBlockRingPlugin
        from hcp_vllm_block_ring_plugin_v1 import VllmBlockRingPluginV1
        for cls in (VllmBlockRingPlugin, VllmBlockRingPluginV1):
            with self.subTest(cls=cls.__name__):
                b = object.__new__(cls)
                b._history = [1, 2]
                b._combined_block_table = [3, 4]
                b._local_block_table = [1]
                b._remote_block_table = [2]
                b._query_block = 5
                b._global_seq_len = 16
                b._local_seq_offset = 8

                b.release_request(1)
                self.assertEqual(b._history, [])
                self.assertIsNone(b._combined_block_table)
                self.assertEqual(b._local_block_table, [])
                self.assertEqual(b._remote_block_table, [])
                self.assertIsNone(b._query_block)
                self.assertEqual(b._global_seq_len, 0)
                self.assertEqual(b._local_seq_offset, 0)
                b.release_request(1)  # idempotent


if __name__ == "__main__":
    unittest.main(verbosity=2)
