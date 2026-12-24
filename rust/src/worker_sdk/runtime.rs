//! HCP Worker 协议运行时。
//!
//! 负责：
//! 1. 连接 coordinator（QUIC）
//! 2. 发送 handshake（domain_id + capacity_mb）
//! 3. 建立 peer KV ring 传输（QUIC）
//! 4. 循环接收 WorkerCommand，调用 Backend 处理，返回 WorkerResponse
//! 5. 优雅处理 Shutdown
//!
//! 模型计算层通过 `WorkerBackend` trait 解耦，默认实现为 `TchWorkerBackend`。

use crate::distributed::protocol::{
    recv_command_quic, send_response_quic, write_handshake_quic, write_handshake_quic_v2,
    WorkerCommand, WorkerHandshake, WorkerResponse,
};
use crate::distributed::registry::{LinkHint, WorkerBackendKind, WorkerCapabilities};
use crate::model::transport::KvTransport;
use crate::worker_sdk::backend::WorkerBackend;
#[cfg(feature = "nixl-backend")]
use crate::distributed::transport::nixl::NixlBlockTransport;
#[cfg(feature = "nixl-backend")]
use crate::model::transport::block_transport::{BlockDesc, KvBlockTransport as BlockTransport};
use quinn::{RecvStream, SendStream};
use std::net::SocketAddr;
use tokio::runtime::Runtime;

/// Resolve the backend kind reported in handshake v2: `HCP_BACKEND_HINT`
/// (e.g. `rocm` on a CUDA-build HIP box) overrides the device-derived kind
/// when it names a known backend; unknown/absent hints fall back to the device.
fn resolve_backend_kind(device: tch::Device) -> WorkerBackendKind {
    if let Ok(hint) = std::env::var("HCP_BACKEND_HINT") {
        let parsed = WorkerBackendKind::from_str_lossy(&hint);
        if parsed != WorkerBackendKind::Unknown {
            return parsed;
        }
    }
    WorkerBackendKind::from_device(device)
}

/// HCP Worker 协议运行时。
///
/// 运行时负责所有网络协议，后端只负责模型计算。
/// 通过 `Box<dyn WorkerBackend>` 支持运行时后端切换（tch / vllm / 其他）。
pub struct WorkerRuntime {
    backend: Box<dyn WorkerBackend>,
    domain_id: usize,
    coord_send: SendStream,
    coord_recv: RecvStream,
    rt: Runtime,
    /// S3b: NIXL block transport (cross-vendor host-staging path), only present
    /// when built with nixl-backend (white/pearl). Its metadata is exchanged
    /// over the coordinator control plane via NixlExchange/NixlPeers.
    #[cfg(feature = "nixl-backend")]
    nixl_transport: Option<NixlBlockTransport>,
    /// S3b: the probe block's descriptor, serialized and reported to the
    /// coordinator so peers can address this worker's registered block.
    #[cfg(feature = "nixl-backend")]
    nixl_block_desc: Option<BlockDesc>,
}

impl WorkerRuntime {
    /// 创建并初始化 WorkerRuntime。
    ///
    /// 此函数会：
    /// 1. 创建 tokio runtime
    /// 2. 创建 QUIC endpoint 并绑定到 `listen_addr`
    /// 3. 连接到 next peer（`next_peer_addr`）并接受 prev peer 的连接
    /// 4. 为每层创建 bidirectional QUIC stream（KV ring 传输）
    /// 5. 连接到 coordinator（`coordinator_addr`）
    /// 6. 调用 `backend.setup_kv_transports()` 将 per-layer transports 传给后端
    /// 7. 发送 handshake（domain_id + capacity_mb）
    ///
    /// # Arguments
    /// - `backend`: 已加载的后端实例
    /// - `domain_id`: 本 domain 的 ID
    /// - `num_domains`: 总 domain 数
    /// - `listen_addr`: 本 worker 监听 peer 连接的地址
    /// - `next_peer_addr`: 下一个 peer 的地址（ring 中的下游）
    /// - `coordinator_addr`: coordinator 的地址
    pub fn new(
        mut backend: Box<dyn WorkerBackend>,
        domain_id: usize,
        num_domains: usize,
        listen_addr: SocketAddr,
        next_peer_addr: SocketAddr,
        coordinator_addr: SocketAddr,
    ) -> Result<Self, String> {
        println!(
            "[worker {domain_id}] starting, listen={listen_addr}, next_peer={next_peer_addr}, coordinator={coordinator_addr}"
        );

        let rt = Runtime::new().map_err(|e| format!("tokio runtime failed: {e}"))?;

        let (kv_transports, mut coord_send, coord_recv) = rt.block_on(async {
            Self::setup_network(
                domain_id,
                num_domains,
                backend.num_layers(),
                backend.device(),
                listen_addr,
                next_peer_addr,
                coordinator_addr,
            )
            .await
        })?;

        // 将 per-layer transports 传给后端
        backend.setup_kv_transports(kv_transports);
        println!("[worker {domain_id}] distributed domain setup complete");

        // 发送 handshake（默认 v2 能力报告；HCP_HANDSHAKE_LEGACY=1 回退 16 字节 v1）
        let capacity_mb = backend.capacity_mb();
        let backend_kind = resolve_backend_kind(backend.device());
        let link_hint = LinkHint::from_str_lossy(&std::env::var("HCP_LINK_HINT").unwrap_or_default());
        println!(
            "[worker {domain_id}] capacity: {capacity_mb} MB, backend={}, link={}",
            backend_kind.as_str(),
            link_hint.as_str()
        );
        let legacy_handshake = std::env::var("HCP_HANDSHAKE_LEGACY")
            .map(|v| v == "1")
            .unwrap_or(false);
        if legacy_handshake {
            let handshake = WorkerHandshake {
                domain_id: domain_id as u64,
                capacity_mb,
            };
            write_handshake_quic(&mut coord_send, &handshake, rt.handle())
                .map_err(|e| format!("handshake write failed: {e}"))?;
            println!("[worker {domain_id}] handshake v1 (legacy) sent to coordinator");
        } else {
            let caps = WorkerCapabilities {
                domain_id: domain_id as u64,
                capacity_mb,
                backend: backend_kind,
                link_hint,
            };
            write_handshake_quic_v2(&mut coord_send, &caps, rt.handle())
                .map_err(|e| format!("handshake v2 write failed: {e}"))?;
            println!("[worker {domain_id}] handshake v2 sent to coordinator");
        }

        // S3b: create the NIXL block transport and register a small host block
        // so its metadata can be exchanged over the coordinator control plane.
        #[cfg(feature = "nixl-backend")]
        let (nixl_transport, nixl_block_desc) = {
            let mut t = NixlBlockTransport::new(&format!("hcp-worker-{domain_id}"))
                .map_err(|e| format!("nixl transport failed: {e}"))?;
            let probe = tch::Tensor::zeros([1, 2, 3, 4], (tch::Kind::Float, tch::Device::Cpu));
            let handle = t
                .register_block(&probe)
                .map_err(|e| format!("nixl register probe block: {e}"))?;
            println!("[worker {domain_id}] NIXL transport ready, probe block id={}", handle.id);
            (Some(t), Some(handle.desc))
        };

        Ok(Self {
            backend,
            domain_id,
            coord_send,
            coord_recv,
            rt,
            #[cfg(feature = "nixl-backend")]
            nixl_transport,
            #[cfg(feature = "nixl-backend")]
            nixl_block_desc,
        })
    }

    /// 启动 command loop，阻塞直到收到 Shutdown。
    pub fn run(&mut self) -> Result<(), String> {
        let domain_id = self.domain_id;
        let rt_handle = self.rt.handle().clone();

        loop {
            println!("[worker {domain_id}] waiting for command...");
            let cmd = match recv_command_quic(&mut self.coord_recv, &rt_handle) {
                Ok(c) => c,
                Err(e) => {
                    // Graceful exit when coordinator closes the connection.
                    // This happens after coordinator sends Shutdown and tears
                    // down the QUIC endpoint; it's not an error condition.
                    let msg = e.to_lowercase();
                    if msg.contains("connection lost")
                        || msg.contains("stream closed")
                        || msg.contains("peer closed")
                        || msg.contains("reset by peer")
                        || msg.contains("closed")
                    {
                        println!("[worker {domain_id}] coordinator connection closed, exiting gracefully");
                        return Ok(());
                    }
                    // A length-read timeout only means no command arrived within
                    // the read window. Idle periods longer than the timeout are
                    // normal for a service (orchestration stalls, gaps between
                    // requests) and must not kill the worker. Payload timeouts
                    // remain fatal because the framing is then desynchronized.
                    if msg.contains("length timeout") {
                        eprintln!("[worker {domain_id}] command wait timed out, keep waiting: {e}");
                        continue;
                    }
                    return Err(format!("recv_command failed: {e}"));
                }
            };
            println!("[worker {domain_id}] received command: {cmd:?}");

            match cmd {
                WorkerCommand::Prefill {
                    request_id,
                    chunk,
                    seq_offset,
                    position_ids,
                    layer_kv_capacities,
                } => {
                    let seq_offset = seq_offset as usize;
                    let pos_slice = position_ids.as_deref();
                    let (logits_vec, global_seq_len) = self
                        .backend
                        .prefill_request_with_reservation(
                            request_id,
                            &chunk,
                            seq_offset,
                            pos_slice,
                            layer_kv_capacities.as_deref(),
                        )
                        .map_err(|e| format!("prefill failed: {e}"))?;

                    let logits_bytes: Vec<u8> =
                        logits_vec.iter().flat_map(|&v| v.to_le_bytes()).collect();

                    let resp = WorkerResponse::PrefillDone {
                        request_id,
                        last_logits_bytes: logits_bytes,
                        global_seq_len,
                    };
                    send_response_quic(&mut self.coord_send, &resp, &rt_handle)
                        .map_err(|e| format!("send PrefillDone failed: {e}"))?;
                }
                WorkerCommand::Decode { request_id, token } => {
                    let logits_vec = self
                        .backend
                        .decode_request(request_id, token)
                        .map_err(|e| format!("decode failed: {e}"))?;

                    let logits_bytes: Vec<u8> =
                        logits_vec.iter().flat_map(|&v| v.to_le_bytes()).collect();

                    let resp = WorkerResponse::DecodeDone {
                        request_id,
                        logits_bytes,
                    };
                    send_response_quic(&mut self.coord_send, &resp, &rt_handle)
                        .map_err(|e| format!("send DecodeDone failed: {e}"))?;
                }
                WorkerCommand::DecodeBatch { request_tokens } => {
                    let request_logits = self
                        .backend
                        .decode_batch(&request_tokens)
                        .map_err(|e| format!("decode_batch failed: {e}"))?;

                    let request_logits_bytes: Vec<(u64, Vec<u8>)> = request_logits
                        .into_iter()
                        .map(|(id, logits_vec)| {
                            let bytes: Vec<u8> =
                                logits_vec.iter().flat_map(|&v| v.to_le_bytes()).collect();
                            (id, bytes)
                        })
                        .collect();

                    let resp = WorkerResponse::DecodeBatchDone {
                        request_logits: request_logits_bytes,
                    };
                    send_response_quic(&mut self.coord_send, &resp, &rt_handle)
                        .map_err(|e| format!("send DecodeBatchDone failed: {e}"))?;
                }
                WorkerCommand::SyncGlobalSeqLen { request_id, len } => {
                    self.backend
                        .sync_global_seq_len_for_request(request_id, len);
                    println!(
                        "[worker {domain_id}] request {request_id} synced global_seq_len = {len}"
                    );
                }
                WorkerCommand::ReleaseRequest { request_id } => {
                    self.backend.release_request(request_id);
                    println!("[worker {domain_id}] released request {request_id}");
                }
                WorkerCommand::StationaryContinuation {
                    request_id,
                    tokens,
                    position_ids,
                    capacity_tickets,
                    starter_domain,
                } => {
                    let resp = match self.backend.run_stationary_continuation(
                        request_id,
                        &tokens,
                        &position_ids,
                        &capacity_tickets,
                        starter_domain,
                    ) {
                        Ok(logits) => WorkerResponse::StationaryContinuationDone {
                            request_id,
                            logits_bytes: logits.map(|values| {
                                values
                                    .iter()
                                    .flat_map(|&v| v.to_le_bytes())
                                    .collect::<Vec<u8>>()
                            }),
                        },
                        Err(message) => WorkerResponse::Error {
                            request_id,
                            message,
                        },
                    };
                    send_response_quic(&mut self.coord_send, &resp, &rt_handle)
                        .map_err(|e| format!("send StationaryContinuationDone failed: {e}"))?;
                }
                WorkerCommand::StationaryDecode {
                    request_id,
                    token,
                    position,
                    capacity_tickets,
                    starter_domain,
                    token_offset,
                    decode_horizon,
                } => {
                    let resp = match self.backend.decode_stationary_step(
                        request_id,
                        token,
                        position,
                        &capacity_tickets,
                        starter_domain,
                        token_offset,
                        decode_horizon,
                    ) {
                        Ok(logits) => WorkerResponse::StationaryContinuationDone {
                            request_id,
                            logits_bytes: logits.map(|values| {
                                values
                                    .iter()
                                    .flat_map(|&v| v.to_le_bytes())
                                    .collect::<Vec<u8>>()
                            }),
                        },
                        Err(message) => WorkerResponse::Error {
                            request_id,
                            message,
                        },
                    };
                    send_response_quic(&mut self.coord_send, &resp, &rt_handle)
                        .map_err(|e| format!("send StationaryDecodeDone failed: {e}"))?;
                }
                WorkerCommand::NixlExchange => {
                    // Report this worker's NIXL metadata + block descriptor over
                    // the coordinator control plane (S3b side channel).
                    #[cfg(feature = "nixl-backend")]
                    let (metadata, block_descs) = {
                        let md = self
                            .nixl_transport
                            .as_ref()
                            .and_then(|t| t.local_metadata().ok())
                            .unwrap_or_default();
                        let descs = self
                            .nixl_block_desc
                            .as_ref()
                            .map(|d| bincode::serialize(d).unwrap_or_default())
                            .unwrap_or_default();
                        (md, descs)
                    };
                    #[cfg(not(feature = "nixl-backend"))]
                    let (metadata, block_descs) = (Vec::new(), Vec::new());
                    let resp = WorkerResponse::NixlMetadata {
                        metadata,
                        block_descs,
                    };
                    send_response_quic(&mut self.coord_send, &resp, &rt_handle)
                        .map_err(|e| format!("send NixlMetadata failed: {e}"))?;
                    println!("[worker {domain_id}] reported NIXL metadata");
                }
                WorkerCommand::NixlPeers { peers } => {
                    #[cfg(feature = "nixl-backend")]
                    if let Some(t) = self.nixl_transport.as_mut() {
                        for (peer_domain, md, _descs) in &peers {
                            // The coordinator broadcasts every peer including
                            // self; an agent cannot load its own metadata, so
                            // skip the self entry.
                            if *peer_domain == domain_id as u64 {
                                continue;
                            }
                            match t.load_remote_metadata(md) {
                                Ok(name) => println!(
                                    "[worker {domain_id}] loaded NIXL metadata from domain {peer_domain} (agent {name})"
                                ),
                                Err(e) => eprintln!(
                                    "[worker {domain_id}] load NIXL metadata from domain {peer_domain} failed: {e}"
                                ),
                            }
                        }
                    }
                    println!(
                        "[worker {domain_id}] processed {} peer NIXL metadata",
                        peers.len()
                    );
                }
                WorkerCommand::StandalonePrefill {
                    request_id,
                    chunk,
                    seq_offset,
                    position_ids,
                    layer_kv_capacities,
                } => {
                    let seq_offset = seq_offset as usize;
                    let pos_slice = position_ids.as_deref();
                    let (logits_vec, global_seq_len) = self
                        .backend
                        .standalone_prefill_request(
                            request_id,
                            &chunk,
                            seq_offset,
                            pos_slice,
                            layer_kv_capacities.as_deref(),
                        )
                        .map_err(|e| format!("standalone prefill failed: {e}"))?;

                    let logits_bytes: Vec<u8> =
                        logits_vec.iter().flat_map(|&v| v.to_le_bytes()).collect();

                    let resp = WorkerResponse::PrefillDone {
                        request_id,
                        last_logits_bytes: logits_bytes,
                        global_seq_len,
                    };
                    send_response_quic(&mut self.coord_send, &resp, &rt_handle)
                        .map_err(|e| format!("send StandalonePrefillDone failed: {e}"))?;
                }
                WorkerCommand::StandaloneDecode { request_id, token } => {
                    let logits_vec = self
                        .backend
                        .standalone_decode_request(request_id, token)
                        .map_err(|e| format!("standalone decode failed: {e}"))?;

                    let logits_bytes: Vec<u8> =
                        logits_vec.iter().flat_map(|&v| v.to_le_bytes()).collect();

                    let resp = WorkerResponse::DecodeDone {
                        request_id,
                        logits_bytes,
                    };
                    send_response_quic(&mut self.coord_send, &resp, &rt_handle)
                        .map_err(|e| format!("send StandaloneDecodeDone failed: {e}"))?;
                }
                WorkerCommand::Shutdown => {
                    println!("[worker {domain_id}] shutting down");
                    break;
                }
            }
        }

        Ok(())
    }

    /// 网络初始化：创建 QUIC endpoint、peer 连接、coordinator 连接、per-layer streams。
    async fn setup_network(
        domain_id: usize,
        _num_domains: usize,
        num_layers: usize,
        device: tch::Device,
        listen_addr: SocketAddr,
        next_peer_addr: SocketAddr,
        coordinator_addr: SocketAddr,
    ) -> Result<(Vec<Box<dyn KvTransport>>, SendStream, RecvStream), String> {
        let endpoint = crate::distributed::transport::quic::create_endpoint(listen_addr)
            .map_err(|e| format!("QUIC endpoint bind failed: {e}"))?;
        let endpoint_for_accept = endpoint.clone();
        println!("[worker {domain_id}] QUIC endpoint bound to {listen_addr}");

        let endpoint_for_dial = endpoint.clone();
        let dial_fut = async move {
            loop {
                match endpoint_for_dial.connect(next_peer_addr, "localhost") {
                    Ok(connecting) => {
                        match tokio::time::timeout(std::time::Duration::from_secs(30), connecting)
                            .await
                        {
                            Ok(Ok(conn)) => break conn,
                            Ok(Err(e)) => {
                                println!("[worker {domain_id}] dial error: {e}, retrying...");
                                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                                continue;
                            }
                            Err(_) => {
                                println!("[worker {domain_id}] dial timeout, retrying...");
                                continue;
                            }
                        }
                    }
                    Err(e) => {
                        println!("[worker {domain_id}] connect setup error: {e}, retrying...");
                        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                        continue;
                    }
                }
            }
        };

        let accept_fut = async move {
            loop {
                match tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    endpoint_for_accept.accept(),
                )
                .await
                {
                    Ok(Some(incoming)) => {
                        break incoming.await.expect("prev peer connection failed")
                    }
                    Ok(None) => panic!("endpoint closed"),
                    Err(_) => {
                        println!("[worker {domain_id}] accept timeout, retrying...");
                        continue;
                    }
                }
            }
        };

        // 【并发 dial + accept】N-domain ring 中每个节点同时连接 next peer 和接受 prev peer。
        // 2-domain 只是 N=2 的特例，不需要特殊处理。
        let dial_handle = tokio::spawn(dial_fut);
        let accept_handle = tokio::spawn(accept_fut);
        let conn = dial_handle
            .await
            .map_err(|e| format!("dial task panicked: {e}"))?;
        println!("[worker {domain_id}] QUIC connection to next peer established");
        let prev_conn = accept_handle
            .await
            .map_err(|e| format!("accept task panicked: {e}"))?;
        println!("[worker {domain_id}] QUIC connection from prev peer established");

        // 为每层创建 bidirectional stream
        let mut outbound = Vec::with_capacity(num_layers);
        let mut inbound = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            let (mut send, recv) = conn
                .open_bi()
                .await
                .map_err(|e| format!("layer {layer_idx} open_bi failed: {e}"))?;
            send.write_all(b"\x00")
                .await
                .map_err(|e| format!("layer {layer_idx} dummy write failed: {e}"))?;
            let (peer_send, peer_recv) = prev_conn
                .accept_bi()
                .await
                .map_err(|e| format!("layer {layer_idx} accept_bi failed: {e}"))?;
            outbound.push((send, recv));
            inbound.push((peer_send, peer_recv));
            if layer_idx % 4 == 0 || layer_idx == num_layers - 1 {
                println!("[worker {domain_id}] opened outbound & accepted inbound streams {layer_idx}/{num_layers}");
            }
        }

        // 连接到 coordinator
        println!("[worker {domain_id}] connecting to coordinator {coordinator_addr}");
        let coord_conn = endpoint
            .connect(coordinator_addr, "localhost")
            .map_err(|e| format!("connect to coordinator failed: {e}"))?
            .await
            .map_err(|e| format!("coordinator connection failed: {e}"))?;
        println!("[worker {domain_id}] QUIC connection to coordinator established");
        let (coord_send, coord_recv) = coord_conn
            .open_bi()
            .await
            .map_err(|e| format!("open_bi to coordinator failed: {e}"))?;

        // 构建 per-layer transports
        let kv_transports: Vec<Box<dyn KvTransport>> = outbound
            .into_iter()
            .zip(inbound.into_iter())
            .map(|((send, _recv), (_peer_send, peer_recv))| {
                let transport = crate::distributed::transport::quic::QuicKvTransport::new(
                    send,
                    peer_recv,
                    tokio::runtime::Handle::current(),
                    device,
                );
                Box::new(transport) as Box<dyn KvTransport>
            })
            .collect();

        Ok((kv_transports, coord_send, coord_recv))
    }
}
