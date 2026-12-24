"""
HCP Worker Server — QUIC control-plane + QUIC KV transport version.

Replaces HcpWorkerServer (TCP/JSON) with QUIC/bincode for coordinator
and QUIC streams for peer KV ring exchange.
"""

import asyncio
import traceback
import torch
from typing import List, Optional, Tuple

from .backend import HcpWorkerBackend
from .bincode import encode_response, decode_command
from .quic_control import QuicControlClient
from .quic_transport import QuicKvTransport, create_quic_server, create_quic_client
from .types import KvBlock


class QuicWorkerServer:
    """
    HCP Worker server using QUIC for both control plane and data plane.

    Flow:
    1. Connect to coordinator (QUIC + bincode)
    2. Setup peer connection (QUIC KV transport)
    3. Command loop: Prefill → KV ring exchange → response
                     Decode  → response
                     Shutdown → exit
    """

    def __init__(
        self,
        backend: HcpWorkerBackend,
        domain_id: int,
        num_domains: int,
        device: torch.device,
        ring_mode: str = "python",
    ):
        self.backend = backend
        self.domain_id = domain_id
        self.num_domains = num_domains
        self.device = device
        self.ring_mode = ring_mode
        self.global_seq_len = 0
        self.seq_offset = 0
        self.control_client: Optional[QuicControlClient] = None
        self.kv_transport_out: Optional[QuicKvTransport] = None  # to next peer
        self.kv_transport_in: Optional[QuicKvTransport] = None   # from prev peer
        self.rust_peer = None  # RustRingPeer when ring_mode == "rust"

    async def run(
        self,
        coordinator_host: str,
        coordinator_port: int,
        peer_listen_host: str,
        peer_listen_port: int,
        next_peer_host: str,
        next_peer_port: int,
        shutdown_event: Optional[asyncio.Event] = None,
    ) -> None:
        """Main worker event loop."""
        # 1. Setup peer connection (before coordinator, to avoid deadlock)
        await self._setup_peer_connection(
            peer_listen_host, peer_listen_port,
            next_peer_host, next_peer_port,
        )

        # 2. Connect to coordinator
        self.control_client = QuicControlClient()
        await self.control_client.connect(coordinator_host, coordinator_port)
        await self.control_client.send_handshake(
            domain_id=self.domain_id,
            capacity_mb=self.backend.capacity_mb,
        )
        print(f"[worker {self.domain_id}] handshake sent, capacity={self.backend.capacity_mb} MB")

        # 3. Command loop
        try:
            while True:
                if shutdown_event is not None and shutdown_event.is_set():
                    print(f"[worker {self.domain_id}] shutdown event received, exiting command loop")
                    break

                try:
                    cmd = await self.control_client.recv_command()
                except ConnectionError:
                    print(f"[worker {self.domain_id}] coordinator closed connection, exiting")
                    break
                kind = cmd["kind"]
                print(f"[worker {self.domain_id}] received: {kind}")

                if kind == "Shutdown":
                    print(f"[worker {self.domain_id}] shutting down")
                    break

                resp = await self._dispatch_command(cmd)
                if resp is not None:
                    await self.control_client.send_response(**resp)
        finally:
            try:
                await self.control_client.close()
            except Exception as e:
                print(f"[worker {self.domain_id}] control client close warning: {e}")
            await self.cleanup()

    async def _dispatch_command(self, cmd: dict) -> Optional[dict]:
        """Execute one control command; return a response dict or None.

        Handler failures become an ``Error`` response (once per command) so
        the coordinator fails fast instead of blocking on a missing reply.
        Commands without a response (SyncGlobalSeqLen / ReleaseRequest)
        return None.
        """
        kind = cmd["kind"]
        try:
            if kind == "Prefill":
                return await self._handle_prefill(cmd)

            elif kind == "SyncGlobalSeqLen":
                self.global_seq_len = cmd["global_seq_len"]
                print(f"[worker {self.domain_id}] synced global_seq_len = {self.global_seq_len}")
                return None

            elif kind == "ReleaseRequest":
                request_id = cmd["request_id"]
                release = getattr(self.backend, "release_request", None)
                if callable(release):
                    release(request_id)
                print(f"[worker {self.domain_id}] released request {request_id}")
                return None

            elif kind == "Decode":
                return await self._handle_decode(cmd)

            else:
                raise ValueError(f"unknown command: {kind}")
        except Exception as e:
            traceback.print_exc()
            return {
                "kind": "Error",
                "request_id": cmd.get("request_id", 0),
                "msg": f"{type(e).__name__}: {e}",
            }

    async def cleanup(self) -> None:
        """Cleanup QUIC connections and peer resources."""
        print(f"[worker {self.domain_id}] cleaning up connections...")
        if self.control_client is not None:
            try:
                await self.control_client.close()
            except Exception as e:
                print(f"[worker {self.domain_id}] control client close warning: {e}")
        if self.rust_peer is not None:
            try:
                await self.rust_peer.close()
            except Exception as e:
                print(f"[worker {self.domain_id}] rust peer close warning: {e}")
        if hasattr(self, "_peer_conn_mgr"):
            try:
                self._peer_conn_mgr.close()
            except Exception as e:
                print(f"[worker {self.domain_id}] peer conn mgr close warning: {e}")
        if hasattr(self, "_peer_server_task"):
            try:
                self._peer_server_task.cancel()
            except Exception as e:
                print(f"[worker {self.domain_id}] peer server task cancel warning: {e}")
        print(f"[worker {self.domain_id}] cleanup done")

    async def _setup_peer_connection(
        self,
        listen_host: str,
        listen_port: int,
        next_host: str,
        next_port: int,
    ) -> None:
        """Setup N-domain ring: every worker dials next AND accepts from prev.

        KV flows i -> i+1 over each worker's outbound (client) connection;
        inbound (server) connection carries KV from the prev peer.
        num_domains=2 is just the N=2 special case of the same topology.
        """
        if self.num_domains <= 1:
            return

        if self.ring_mode == "rust":
            from .rust_ring import RustRingPeer
            self.rust_peer = RustRingPeer(self.backend.num_layers, self.device)
            await asyncio.gather(
                self.rust_peer.connect_out(next_host, next_port),
                self.rust_peer.serve_in(listen_host, listen_port),
            )
            print(f"[worker {self.domain_id}] rust-mode ring peer ready "
                  f"({self.backend.num_layers} layer streams each way)")
            return

        print(f"[worker {self.domain_id}] listening for peer on {listen_host}:{listen_port}...")
        connected_event, accepted_streams, server_task = await create_quic_server(listen_host, listen_port)
        self._peer_server_task = server_task

        async def dial_next():
            print(f"[worker {self.domain_id}] connecting to peer {next_host}:{next_port}...")
            for attempt in range(1, 31):
                try:
                    reader, writer, conn_mgr = await asyncio.wait_for(
                        create_quic_client(next_host, next_port, send_dummy=True),
                        timeout=30.0,
                    )
                    return reader, writer, conn_mgr
                except (ConnectionError, asyncio.TimeoutError, OSError) as e:
                    print(f"[worker {self.domain_id}] peer connect attempt {attempt}/30 failed: {e}")
                    await asyncio.sleep(2.0)
            raise ConnectionError(f"failed to connect to peer {next_host}:{next_port} after 30 attempts")

        (out_reader, out_writer, conn_mgr), _ = await asyncio.gather(
            dial_next(),
            asyncio.wait_for(connected_event.wait(), timeout=300.0),
        )
        self._peer_conn_mgr = conn_mgr
        self.kv_transport_out = QuicKvTransport(out_reader, out_writer, self.device, dummy_sent=True)
        print(f"[worker {self.domain_id}] peer connected (outbound)")
        in_reader, in_writer = accepted_streams[0]
        self.kv_transport_in = QuicKvTransport(in_reader, in_writer, self.device)
        print(f"[worker {self.domain_id}] peer accepted (inbound)")

    async def _handle_prefill(self, cmd: dict) -> dict:
        """Run prefill, exchange KV ring, return PrefillDone."""
        request_id = cmd["request_id"]
        chunk = cmd["chunk"]
        self.seq_offset = cmd["seq_offset"]
        position_ids = cmd.get("position_ids")
        if position_ids is not None:
            expected = list(range(self.seq_offset, self.seq_offset + len(chunk)))
            if list(position_ids) != expected:
                raise NotImplementedError(
                    f"non-contiguous position_ids (striped/zigzag ring strategy) "
                    f"are not supported by the Python worker"
                )

        if self.num_domains > 1 and hasattr(self.backend, "prefill_ring_exact"):
            # 精确 CP：逐层 KV ring 交换在 forward 过程中完成（与 Rust Q-ring
            # 同算法）；最后一个 domain 的最后位置 logits 直接精确，无需 recalc。
            logits, seq_len = await self._prefill_ring_exact(chunk)
        else:
            logits, seq_len = self.backend.prefill(chunk, self.seq_offset, position_ids=position_ids)

            # KV Ring exchange
            await self._exchange_kv_ring(prefill=True)

            # KV exchange 后，最后一个 domain 用完整 KV 重新计算 logits
            # （只有最后一个 domain 的 self._history[-1] 是 prompt 最后一个 token）
            if hasattr(self.backend, 'recalculate_logits') and self.domain_id == self.num_domains - 1:
                logits = self.backend.recalculate_logits()
        self.global_seq_len = seq_len

        logits_bytes = logits.detach().cpu().numpy().astype("float32").tobytes()
        return {
            "kind": "PrefillDone",
            "request_id": request_id,
            "last_logits_bytes": logits_bytes,
            "global_seq_len": self.global_seq_len,
        }

    async def _prefill_ring_exact(self, chunk: List[int]) -> Tuple[torch.Tensor, int]:
        """精确 CP prefill：逐层调用 backend.prefill_ring_exact，每层做 N-1 轮
        ring 交换（发送本层本地块、接收并转发前序块），与 Rust worker 同构。"""
        from .types import KvBlock

        my_start = self.seq_offset
        my_len = len(chunk)

        if self.ring_mode == "rust":
            if self.rust_peer is None:
                raise RuntimeError(
                    f"worker {self.domain_id}: ring_mode=rust but rust_peer is not initialized"
                )
            rep = self.backend.num_heads // max(1, getattr(self.backend, "_num_kv_heads", self.backend.num_heads))

            async def exchange_layer(layer_idx: int, k: torch.Tensor, v: torch.Tensor):
                k_w = k.repeat_interleave(rep, dim=1) if rep > 1 else k
                v_w = v.repeat_interleave(rep, dim=1) if rep > 1 else v
                await self.rust_peer.send_kv(layer_idx, k_w, v_w, my_start, my_start + my_len)
                remote = []
                for r in range(1, self.num_domains):
                    blk = await self.rust_peer.recv_kv(layer_idx)
                    if r < self.num_domains - 1:
                        await self.rust_peer.send_kv(
                            layer_idx, blk["k"], blk["v"],
                            blk["global_seq_start"], blk["global_seq_end"])
                    remote.append(KvBlock(
                        layer_idx, blk["global_seq_start"], blk["global_seq_end"],
                        blk["k"][:, ::rep] if rep > 1 else blk["k"],
                        blk["v"][:, ::rep] if rep > 1 else blk["v"]))
                return remote

            return await self.backend.prefill_ring_exact(
                chunk, my_start, exchange_layer, self.domain_id, self.num_domains)

        if self.kv_transport_out is None or self.kv_transport_in is None:
            raise RuntimeError(
                f"worker {self.domain_id}: num_domains={self.num_domains} but ring "
                f"KV transports are not initialized"
            )

        async def exchange_layer(layer_idx: int, k: torch.Tensor, v: torch.Tensor):
            block = KvBlock(layer_idx, my_start, my_start + my_len, k, v)
            remote = []
            cur = block
            for _round in range(self.num_domains - 1):
                send_task = asyncio.create_task(self.kv_transport_out._send_kv_block(cur))
                recv_task = asyncio.create_task(self.kv_transport_in._recv_kv_block())
                await asyncio.gather(send_task, recv_task)
                blk = recv_task.result()
                if blk is None:
                    raise ConnectionError(f"ring peer closed during prefill layer {layer_idx}")
                remote.append(blk)
                cur = blk  # forward to next peer
            return remote

        return await self.backend.prefill_ring_exact(
            chunk, my_start, exchange_layer, self.domain_id, self.num_domains)

    async def _handle_decode(self, cmd: dict) -> dict:
        """Run decode, return DecodeDone."""
        request_id = cmd["request_id"]
        token = cmd["token"]

        if self.ring_mode == "rust" and self.num_domains > 1:
            logits = await self._decode_ring_exact(token)
        else:
            logits = self.backend.decode(token)

        logits_bytes = logits.detach().cpu().numpy().astype("float32").tobytes()
        return {
            "kind": "DecodeDone",
            "request_id": request_id,
            "logits_bytes": logits_bytes,
        }

    async def _decode_ring_exact(self, token: int) -> torch.Tensor:
        """Q-ring decode：seed 本地 owned partial，N-1 轮 merge+forward。"""
        from .rust_ring import online_merge, online_partial

        scale = 1.0 / (self.backend.head_dim ** 0.5)
        num_domains = self.num_domains

        async def packet_exchange(layer_idx, q, k_owned, v_owned, k_new, v_new):
            k_seed = torch.cat([k_owned, k_new], dim=2)
            v_seed = torch.cat([v_owned, v_new], dim=2)
            o, lse = online_partial(q, k_seed, v_seed, scale)
            await self.rust_peer.send_packet(layer_idx, q, o, lse, scale)
            for r in range(1, num_domains):
                pq, po, plse, pscale = await self.rust_peer.recv_packet(layer_idx)
                po, plse = online_merge(pq, po, plse, k_owned, v_owned, pscale)
                if r < num_domains - 1:
                    await self.rust_peer.send_packet(layer_idx, pq, po, plse, pscale)
                o, lse = po, plse
            return o

        return await self.backend.decode_ring_exact(token, packet_exchange)

    async def _exchange_kv_ring(self, prefill: bool) -> None:
        """Exchange KV blocks through the ring (N-domain).

        Per layer: send local block to next peer while receiving from prev
        peer, forward the received block next round. After num_domains-1
        rounds every worker has seen every domain's chunk exactly once.
        """
        if self.num_domains <= 1:
            return

        if not prefill:
            return  # Skip decode phase KV exchange

        if self.kv_transport_out is None or self.kv_transport_in is None:
            raise RuntimeError(
                f"worker {self.domain_id}: num_domains={self.num_domains} but ring "
                f"KV transports are not initialized"
            )

        for layer_idx in range(self.backend.num_layers):
            seq_start = self.seq_offset
            seq_end = self.global_seq_len

            local_block = self.backend.get_kv_block(layer_idx, seq_start, seq_end)

            for _round in range(self.num_domains - 1):
                send_task = asyncio.create_task(self.kv_transport_out._send_kv_block(local_block))
                recv_task = asyncio.create_task(self.kv_transport_in._recv_kv_block())
                await asyncio.gather(send_task, recv_task)
                peer_block = recv_task.result()
                if peer_block is None:
                    raise ConnectionError(
                        f"worker {self.domain_id}: missing peer KV block at layer "
                        f"{layer_idx} round {_round}"
                    )
                self.backend.apply_peer_kv(layer_idx, peer_block)
                local_block = peer_block  # Forward to next peer
