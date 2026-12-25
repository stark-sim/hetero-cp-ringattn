//! Distributed inference coordinator process.
//!
//! Orchestrates prefill and decode across multiple workers.
//! Does NOT load model weights; only needs tokenizer and config.
//!
//! Two serving modes:
//! 1. **Batch mode**: `--prompts-file` (one per line) — process all prompts then exit.
//! 2. **HTTP API mode**: default when no `--prompts-file`/`--prompt-file`/`--prompt` is given.
//!    Starts an OpenAI-compatible HTTP server on `--http-addr` (default 0.0.0.0:8080)
//!    and serves `/v1/completions`, `/health`, `/metrics`.

use crate::api::types::{InferenceJob, InferenceResult, StreamChunk};
use crate::api::{build_router, ApiState};
use crate::capacity::{admit_reserved_kv_bytes, capacity_mb_to_bytes};
use crate::distributed::admission::{
    evaluate_demand, evaluate_standalone_demand, kv_budgets_bytes, standalone_layer_capacities,
    ActiveKvReservation, AdmissionError, KvGeometry, ReservationGuard,
};
use crate::distributed::dispatch::{
    plan_cp1_batch, probe_job_dispatch, Cp1BatchCandidate, DispatchCandidate, DispatchDecision,
    DispatchMode, DispatchProbe, DomainOccupancy,
};
use crate::distributed::groups::GroupRegistry;
use crate::distributed::policy::{
    PendingView, PolicyDecision, SchedulingPolicy, SchedulingView,
};
use crate::distributed::protocol::{
    recv_response_quic, send_command_quic, validate_stationary_continuation, WorkerCommand,
    WorkerResponse,
};
use crate::distributed::registry::WorkerRegistry;
use crate::distributed::scheduler::{
    ActiveRequest, BatchScheduler, ExecutionMode, PendingJob, RequestProfile,
};
use crate::model::attention::strategy::{
    build_assignment, build_domain_positions, RingSchedulingStrategy,
};
#[cfg(feature = "tch-backend")]
use crate::model::sampling::sample_token;
#[cfg(not(feature = "tch-backend"))]
use crate::model::sampling::sample_token_slice;
use crate::model::self_driving::{stationary_layer_starters, FrozenKvAssigneeSchedule};
use crate::model::ModelConfig;
use std::collections::HashMap;
use std::io::Write;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(feature = "tch-backend")]
fn sample_from_logits_vec(logits: &[f32], temperature: f64, top_p: f64) -> Result<i64, String> {
    let tensor = tch::Tensor::from_slice(logits);
    sample_token(&tensor, temperature, top_p)
        .map(|t| t as i64)
        .map_err(|e| format!("{e}"))
}

#[cfg(not(feature = "tch-backend"))]
fn sample_from_logits_vec(logits: &[f32], temperature: f64, top_p: f64) -> Result<i64, String> {
    sample_token_slice(logits, temperature, top_p)
        .map(|t| t as i64)
        .map_err(|e| format!("{e}"))
}

/// Apply a ring scheduling strategy to a prompt and return per-domain inputs.
///
/// Returns a vector of `(chunk, position_ids, seq_offset)` for each domain,
/// where `chunk` holds the token ids in local storage order, `position_ids`
/// holds the corresponding global positions, and `seq_offset` is the first
/// global position (used for KV metadata and guards).
fn apply_ring_strategy(
    prompt_ids: &[i64],
    chunk_sizes: &[usize],
    strategy: RingSchedulingStrategy,
) -> Vec<(Vec<i64>, Vec<i64>, i64)> {
    let assignment = build_assignment(chunk_sizes, strategy);
    let positions = build_domain_positions(&assignment);
    positions
        .iter()
        .map(|pos| {
            let chunk: Vec<i64> = pos.iter().map(|&p| prompt_ids[p]).collect();
            let pos_ids: Vec<i64> = pos.iter().map(|&p| p as i64).collect();
            let seq_offset = pos.first().copied().unwrap_or(0) as i64;
            (chunk, pos_ids, seq_offset)
        })
        .collect()
}

#[derive(Debug)]
struct CoordinatorArgs {
    model_dir: String,
    prompt: String,
    max_tokens: usize,
    temperature: f64,
    top_p: f64,
    num_domains: usize,
    worker_addrs: Vec<String>,
    listen_addr: String,
    /// HTTP API bind address. Default "0.0.0.0:8080" when in HTTP mode.
    http_addr: String,
    /// Optional explicit chunk sizes for uneven sharding.
    chunk_sizes: Option<Vec<usize>>,
    /// Enable capacity-aware automatic chunk sharding.
    capacity_aware: bool,
    /// Read prompt from file instead of inline --prompt.
    prompt_file: Option<String>,
    /// Read multiple prompts from file (one per line) for batch serving.
    prompts_file: Option<String>,
    /// Export raw logits to directory for correctness validation.
    export_logits_dir: Option<String>,
    /// Ring attention scheduling strategy (vanilla/striped/zigzag).
    ring_strategy: RingSchedulingStrategy,
    /// experimental (route-B 2c, test-only): inject one stationary
    /// continuation segment after the first legacy decode step.
    continuation_segment: Option<Vec<i64>>,
    /// experimental (route-B 2c, test-only): raw prompt token ids, bypassing
    /// the tokenizer, so the E2E can reproduce the golden scenario exactly.
    prompt_token_ids: Option<Vec<i64>>,
    /// experimental (route-B observability, test-only): align the frozen
    /// schedule phase with a local golden request.
    continuation_request_id: u64,
    /// experimental (route-B observability, test-only): reproduce a remote
    /// handshake's capacity-weighted frozen schedule in a local golden.
    continuation_capacity_tickets: Option<Vec<u64>>,
    /// Continuation positions a keep_kv service prefill reserves per session
    /// for later append segments (service path; default 64).
    session_continuation_tokens: usize,
    /// Optional JSONL path for per-request structured traces (6c.0). Absent
    /// disables tracing entirely; tracing never changes the inference result.
    trace_jsonl: Option<String>,
    /// HTTP iterative-scheduling batch cap (concurrent requests in flight).
    /// Default 4 preserves the historical behavior; raise it (e.g. for KV
    /// capacity-wall experiments) to let the ring hold more concurrent
    /// sessions when aggregate VRAM allows.
    max_batch_size: usize,
    /// Per-domain activation workspace reserve (MiB) subtracted from each
    /// worker's reported capacity before KV admission accounting.
    /// Rationale: the admission ledger books KV bytes only, but prefill also
    /// needs transient activation memory (attention scores, logits chunks).
    /// Without a reserve, accepted load can OOM the worker before the KV
    /// budget is reached (observed in phase3-10: pearl OOM at mc=16 with
    /// 30k prompts despite admission accepting all 60 requests).
    /// Default 1536 MiB covers one serialized prefill's workspace for the
    /// models in scope; 0 disables the reserve (historical behavior).
    activation_reserve_mb: u64,
    /// S3b: run the NIXL metadata side-channel exchange over the control plane
    /// (NixlExchange/NixlPeers) right after worker handshake, then exit. This
    /// validates that NIXL agent metadata + block descriptors travel through
    /// the coordinator without a separate side-channel port.
    nixl_exchange: bool,
    /// Pending-queue scheduling policy name (003 FR-304):
    /// `fcfs` | `capacity-greedy` | `slo-aware`. Default `fcfs`.
    scheduling_policy: String,
    /// 004 FR-403: execution dispatch mode (`ring` | `cp1` | `adaptive`).
    /// Default `ring` preserves the historical multi-domain behavior.
    dispatch_mode: DispatchMode,
}

fn parse_args() -> CoordinatorArgs {
    let mut model_dir = String::new();
    let mut prompt = String::new();
    let mut max_tokens = 20usize;
    let mut temperature = 0.0f64;
    let mut top_p = 1.0f64;
    let mut num_domains = 2usize;
    let mut worker_addrs = Vec::new();
    let mut listen_addr = String::new();
    let mut http_addr = "0.0.0.0:8080".to_string();
    let mut chunk_sizes: Option<Vec<usize>> = None;
    let mut capacity_aware = false;
    let mut prompt_file = None;
    let mut prompts_file = None;
    let mut export_logits_dir = None;
    let mut ring_strategy = RingSchedulingStrategy::Vanilla;
    let mut continuation_segment = None;
    let mut prompt_token_ids = None;
    let mut continuation_request_id = 1_u64;
    let mut continuation_capacity_tickets = None;
    let mut session_continuation_tokens = 64usize;
    let mut trace_jsonl = None;
    let mut max_batch_size = 4usize;
    let mut activation_reserve_mb = 1536u64;
    let mut nixl_exchange = false;
    let mut scheduling_policy = crate::distributed::policy::DEFAULT_POLICY_NAME.to_string();
    let mut dispatch_mode = DispatchMode::Ring;

    let mut args = std::env::args().skip(1); // skip binary name
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--distributed-role" => {
                let _ = args.next();
            } // consumed by main.rs, skip here
            "--model-dir" => model_dir = args.next().unwrap(),
            "--prompt" => prompt = args.next().unwrap(),
            "--max-tokens" => max_tokens = args.next().unwrap().parse().unwrap(),
            "--temperature" => temperature = args.next().unwrap().parse().unwrap(),
            "--top-p" => top_p = args.next().unwrap().parse().unwrap(),
            "--num-domains" => num_domains = args.next().unwrap().parse().unwrap(),
            "--worker-addrs" => {
                worker_addrs = args
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|s| s.to_string())
                    .collect();
            }
            "--listen-addr" => listen_addr = args.next().unwrap(),
            "--http-addr" => http_addr = args.next().unwrap(),
            "--chunk-sizes" => {
                let s = args.next().unwrap();
                chunk_sizes = Some(s.split(',').map(|x| x.parse().unwrap()).collect());
            }
            "--capacity-aware" => capacity_aware = true,
            "--prompt-file" => prompt_file = Some(args.next().unwrap()),
            "--prompts-file" => prompts_file = Some(args.next().unwrap()),
            "--export-logits" | "--export-logits-dir" => {
                export_logits_dir = Some(args.next().unwrap())
            }
            "--ring-strategy" => {
                let s = args.next().unwrap();
                ring_strategy = RingSchedulingStrategy::from_str(&s)
                    .unwrap_or_else(|| panic!("unknown --ring-strategy: {s}"));
            }
            "--continuation-segment" => {
                let s = args.next().unwrap();
                continuation_segment = Some(s.split(',').map(|x| x.parse().unwrap()).collect());
            }
            "--prompt-token-ids" => {
                let s = args.next().unwrap();
                prompt_token_ids = Some(s.split(',').map(|x| x.parse().unwrap()).collect());
            }
            "--continuation-request-id" => {
                continuation_request_id = args.next().unwrap().parse().unwrap();
            }
            "--continuation-capacity-tickets" => {
                let s = args.next().unwrap();
                continuation_capacity_tickets =
                    Some(s.split(',').map(|x| x.parse().unwrap()).collect());
            }
            "--trace-jsonl" => trace_jsonl = Some(args.next().unwrap()),
            "--max-batch-size" => {
                max_batch_size = args
                    .next()
                    .unwrap()
                    .parse()
                    .expect("invalid --max-batch-size")
            }
            "--activation-reserve-mb" => {
                activation_reserve_mb = args
                    .next()
                    .unwrap()
                    .parse()
                    .expect("invalid --activation-reserve-mb")
            }
            "--nixl-exchange" => {
                nixl_exchange = true;
            }
            "--session-continuation-tokens" => {
                session_continuation_tokens = args.next().unwrap().parse().unwrap();
            }
            "--scheduling-policy" => {
                let s = args.next().unwrap();
                crate::distributed::policy::policy_from_name(&s)
                    .unwrap_or_else(|e| panic!("invalid --scheduling-policy: {e}"));
                scheduling_policy = s;
            }
            "--dispatch-mode" => {
                let s = args.next().unwrap();
                dispatch_mode = DispatchMode::from_str(&s)
                    .unwrap_or_else(|e| panic!("invalid --dispatch-mode: {e}"));
            }
            _ => eprintln!("[coordinator] unknown arg: {arg}"),
        }
    }

    CoordinatorArgs {
        model_dir,
        prompt,
        max_tokens,
        temperature,
        top_p,
        num_domains,
        worker_addrs,
        listen_addr,
        http_addr,
        chunk_sizes,
        capacity_aware,
        prompt_file,
        prompts_file,
        export_logits_dir,
        ring_strategy,
        continuation_segment,
        prompt_token_ids,
        continuation_request_id,
        continuation_capacity_tickets,
        session_continuation_tokens,
        trace_jsonl,
        max_batch_size,
        activation_reserve_mb,
        nixl_exchange,
        scheduling_policy,
        dispatch_mode,
    }
}

/// S3b: exchange NIXL block-transport metadata over the coordinator control
/// plane. Broadcast NixlExchange -> collect each worker's NixlMetadata ->
/// broadcast NixlPeers. The coordinator relays opaque bytes without
/// deserializing, so it stays independent of the nixl-backend feature.
fn exchange_nixl_metadata(
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    rt: &tokio::runtime::Runtime,
) -> Result<(), String> {
    // 1. Request metadata from every worker.
    for (send, _) in worker_streams.iter_mut() {
        send_command_quic(send, &WorkerCommand::NixlExchange, rt.handle())?;
    }
    // 2. Collect each worker's metadata + block descriptors. Domain order ==
    //    stream index (worker_handshakes is sorted by domain_id before the
    //    streams are extracted).
    let mut peers = Vec::with_capacity(worker_streams.len());
    for (domain_id, (_, recv)) in worker_streams.iter_mut().enumerate() {
        let resp = recv_response_quic(recv, rt.handle())?;
        let WorkerResponse::NixlMetadata {
            metadata,
            block_descs,
        } = resp
        else {
            return Err(format!(
                "worker {domain_id}: expected NixlMetadata, got {resp:?}"
            ));
        };
        println!(
            "[coordinator] worker {domain_id} reported NIXL metadata {} bytes, descs {} bytes",
            metadata.len(),
            block_descs.len()
        );
        peers.push((domain_id as u64, metadata, block_descs));
    }
    // 3. Broadcast all peers' metadata to every worker.
    for (send, _) in worker_streams.iter_mut() {
        send_command_quic(
            send,
            &WorkerCommand::NixlPeers {
                peers: peers.clone(),
            },
            rt.handle(),
        )?;
    }
    println!(
        "[coordinator] exchanged NIXL metadata across {} workers",
        peers.len()
    );
    Ok(())
}

/// Write collected logits chunks to a binary file for correctness comparison.
///
/// Format matches single-node export:
///   - Header: [vocab_size: u64 LE][num_chunks: u64 LE]
///   - Body:  contiguous vocab_size f32 LE per chunk
fn write_logits_file(
    path: &std::path::Path,
    vocab_size: usize,
    chunks: &[Vec<f32>],
) -> Result<(), String> {
    let mut file =
        std::fs::File::create(path).map_err(|e| format!("failed to create logits file: {e}"))?;
    let num_chunks = chunks.len() as u64;
    file.write_all(&vocab_size.to_le_bytes())
        .map_err(|e| format!("failed to write header: {e}"))?;
    file.write_all(&num_chunks.to_le_bytes())
        .map_err(|e| format!("failed to write header: {e}"))?;
    for (i, chunk) in chunks.iter().enumerate() {
        if chunk.len() != vocab_size {
            return Err(format!(
                "logits chunk {} size mismatch: expected {}, got {}",
                i,
                vocab_size,
                chunk.len()
            ));
        }
        for &f in chunk {
            file.write_all(&f.to_le_bytes())
                .map_err(|e| format!("failed to write logits: {e}"))?;
        }
    }
    Ok(())
}

/// Write a single logits vector as headerless little-endian f32 values.
/// This matches the route-B dump format consumed by compare_route_b_dumps.py.
fn write_raw_logits_file(path: &Path, logits: &[f32]) -> Result<(), String> {
    let mut file =
        std::fs::File::create(path).map_err(|e| format!("failed to create logits file: {e}"))?;
    for value in logits {
        file.write_all(&value.to_le_bytes())
            .map_err(|e| format!("failed to write logits: {e}"))?;
    }
    Ok(())
}

/// Write a route-B dump directory: one `<name>.f32le` per artifact plus
/// `meta.json`, creating `out_dir` if needed. Shared by the experimental CLI
/// continuation path and the HTTP service path so both produce the layout
/// compare_route_b_dumps.py consumes.
fn export_logits_dump(
    out_dir: &Path,
    artifacts: &[(&str, &[f32])],
    meta: &serde_json::Value,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create logits export dir: {e}"))?;
    for (name, logits) in artifacts {
        write_raw_logits_file(&out_dir.join(format!("{name}.f32le")), logits)?;
    }
    std::fs::write(
        out_dir.join("meta.json"),
        serde_json::to_vec_pretty(meta).map_err(|e| format!("logits meta encode failed: {e}"))?,
    )
    .map_err(|e| format!("logits meta write failed: {e}"))?;
    Ok(())
}

/// Run `cleanup` exactly once when `outcome` is `Err`, then pass the outcome
/// through unchanged. Keeps the G0 error-path release contract unit-testable
/// without real QUIC streams.
fn release_on_error<T, F: FnOnce()>(outcome: Result<T, String>, cleanup: F) -> Result<T, String> {
    if outcome.is_err() {
        cleanup();
    }
    outcome
}

/// Best-effort `ReleaseRequest` to every worker on a request error path so a
/// partially prefilled request cannot leak its `request_contexts`/KV. Workers
/// treat an unknown request id as a no-op, so covering pre-dispatch errors is
/// safe.
fn release_request_on_workers(
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    request_id: u64,
    rt: &tokio::runtime::Runtime,
) {
    for (send, _recv) in worker_streams.iter_mut() {
        let cmd = WorkerCommand::ReleaseRequest { request_id };
        let _ = send_command_quic(send, &cmd, rt.handle());
    }
}

/// 004 FR-403: domains that must receive `ReleaseRequest` for a request
/// executing under `execution`. CP=1 requests only touch their owning domain;
/// ring requests broadcast to every domain (historical behavior).
fn execution_release_domains(execution: ExecutionMode, num_domains: usize) -> Vec<usize> {
    match execution {
        ExecutionMode::Cp1 { domain } => {
            if (domain as usize) < num_domains {
                vec![domain as usize]
            } else {
                Vec::new()
            }
        }
        ExecutionMode::Ring => (0..num_domains).collect(),
    }
}

/// Best-effort `ReleaseRequest` to the single domain that owns a CP=1 request.
fn release_request_on_domain(
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    domain: usize,
    request_id: u64,
    rt: &tokio::runtime::Runtime,
) {
    if let Some((send, _recv)) = worker_streams.get_mut(domain) {
        let cmd = WorkerCommand::ReleaseRequest { request_id };
        let _ = send_command_quic(send, &cmd, rt.handle());
    }
}

/// Process a single inference request against the connected workers.
///
/// Returns `InferenceResult` on success, `String` error message on failure.
///
/// Wrapper contract (G0/FR-101): on any error, a best-effort `ReleaseRequest`
/// is sent to every worker so a partially-prefilled request cannot leave
/// worker-side KV/context allocated.
#[allow(clippy::too_many_arguments)]
fn process_single_request(
    request_id: u64,
    prompt_text: &str,
    max_tokens: usize,
    temperature: f64,
    top_p: f64,
    tokenizer: &tokenizers::Tokenizer,
    config: &ModelConfig,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    chunk_sizes_override: &Option<Vec<usize>>,
    capacity_aware: bool,
    worker_capacities: &[u64],
    rt: &tokio::runtime::Runtime,
    export_logits_dir: Option<&str>,
    strategy: RingSchedulingStrategy,
) -> Result<InferenceResult, String> {
    let outcome = process_single_request_inner(
        request_id,
        prompt_text,
        max_tokens,
        temperature,
        top_p,
        tokenizer,
        config,
        worker_streams,
        chunk_sizes_override,
        capacity_aware,
        worker_capacities,
        rt,
        export_logits_dir,
        strategy,
    );
    release_on_error(outcome, || {
        release_request_on_workers(worker_streams, request_id, rt)
    })
}

#[allow(clippy::too_many_arguments)]
fn process_single_request_inner(
    request_id: u64,
    prompt_text: &str,
    max_tokens: usize,
    temperature: f64,
    top_p: f64,
    tokenizer: &tokenizers::Tokenizer,
    config: &ModelConfig,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    chunk_sizes_override: &Option<Vec<usize>>,
    capacity_aware: bool,
    worker_capacities: &[u64],
    rt: &tokio::runtime::Runtime,
    export_logits_dir: Option<&str>,
    strategy: RingSchedulingStrategy,
) -> Result<InferenceResult, String> {
    let eos_token = config.eos_token_id();
    let vocab_size = config.vocab_size;
    let num_domains = worker_streams.len();

    let encoding = tokenizer
        .encode(prompt_text, true)
        .map_err(|e| format!("encode failed: {e}"))?;
    let prompt_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
    let prompt_tokens = prompt_ids.len();

    let seq_len = prompt_ids.len() as i64;

    // Three-tier allocation priority
    let chunk_sizes: Vec<usize> = if let Some(ref sizes) = chunk_sizes_override {
        if sizes.len() != num_domains {
            return Err(format!(
                "--chunk-sizes length ({}) must match num_domains ({})",
                sizes.len(),
                num_domains
            ));
        }
        let sum: usize = sizes.iter().sum();
        if sum != seq_len as usize {
            return Err(format!(
                "--chunk-sizes sum ({}) must equal prompt length ({})",
                sum, seq_len
            ));
        }
        sizes.clone()
    } else if capacity_aware {
        crate::capacity::allocate_by_capacity(seq_len as usize, worker_capacities)
    } else {
        let chunk_size = (seq_len as usize).div_ceil(num_domains).max(1);
        let mut chunks = Vec::with_capacity(num_domains);
        let mut offset = 0usize;
        for i in 0..num_domains {
            let end = if i == num_domains - 1 {
                seq_len as usize
            } else {
                (offset + chunk_size).min(seq_len as usize)
            };
            chunks.push(end - offset);
            offset = end;
        }
        chunks
    };

    for (i, size) in chunk_sizes.iter().enumerate() {
        if *size == 0 {
            return Err(format!(
                "prompt too short: domain {} received 0 tokens (total {} tokens, {} domains). \
                 Each domain needs at least 1 token.",
                i,
                prompt_ids.len(),
                num_domains
            ));
        }
    }

    // Apply ring scheduling strategy (vanilla/striped/zigzag).
    let domain_inputs = apply_ring_strategy(&prompt_ids, &chunk_sizes, strategy);

    // Prefill
    for (domain_id, (send, _recv)) in worker_streams.iter_mut().enumerate() {
        let (chunk, position_ids, seq_offset) = &domain_inputs[domain_id];
        let cmd = WorkerCommand::Prefill {
            request_id,
            chunk: chunk.clone(),
            seq_offset: *seq_offset,
            position_ids: Some(position_ids.clone()),
            layer_kv_capacities: None,
        };
        send_command_quic(send, &cmd, rt.handle())
            .map_err(|e| format!("send Prefill failed: {e}"))?;
    }

    let mut max_global_seq_len = 0usize;
    let mut last_logits_bytes: Vec<u8> = Vec::new();
    for (domain_id, (_send, recv)) in worker_streams.iter_mut().enumerate() {
        let resp = recv_response_quic(recv, rt.handle())
            .map_err(|e| format!("recv PrefillDone failed: {e}"))?;
        match resp {
            WorkerResponse::PrefillDone {
                last_logits_bytes: bytes,
                global_seq_len,
                ..
            } => {
                if global_seq_len > max_global_seq_len {
                    max_global_seq_len = global_seq_len;
                    last_logits_bytes = bytes;
                }
            }
            WorkerResponse::Error { message, .. } => {
                return Err(format!("worker {domain_id} prefill error: {message}"));
            }
            _ => {
                return Err(format!(
                    "unexpected response from worker {domain_id}: {resp:?}"
                ))
            }
        }
    }

    // Sync global_seq_len
    for (send, _recv) in worker_streams.iter_mut() {
        let cmd = WorkerCommand::SyncGlobalSeqLen {
            request_id,
            len: max_global_seq_len,
        };
        let _ = send_command_quic(send, &cmd, rt.handle());
    }

    // Sample first token from last worker's logits
    let logits_vec: Vec<f32> = last_logits_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if logits_vec.len() != vocab_size {
        return Err(format!(
            "logits size mismatch: expected {}, got {}",
            vocab_size,
            logits_vec.len()
        ));
    }
    let mut next_token = match sample_from_logits_vec(&logits_vec, temperature, top_p) {
        Ok(t) => t,
        Err(e) => return Err(format!("sample_token failed: {e}")),
    };

    let mut generated_ids: Vec<u32> = Vec::new();
    let mut all_logits: Vec<Vec<f32>> = Vec::new();

    // Decode loop: match single-node structure where logits are pushed at the
    // START of each iteration (logits that produce THIS token), and decode
    // is only sent when another token will be generated.
    let mut logits_vec = logits_vec;
    let mut finish_reason = None;
    for step in 0..max_tokens {
        all_logits.push(logits_vec);

        let token = next_token as u32;
        generated_ids.push(token);

        if Some(token) == eos_token {
            finish_reason = Some("stop".to_string());
            break;
        }

        for (send, _recv) in worker_streams.iter_mut() {
            let cmd = WorkerCommand::Decode {
                request_id,
                token: next_token,
            };
            let _ = send_command_quic(send, &cmd, rt.handle());
        }

        let resp = recv_response_quic(&mut worker_streams[0].1, rt.handle())
            .map_err(|e| format!("recv DecodeDone failed: {e}"))?;
        let logits_bytes = match resp {
            WorkerResponse::DecodeDone { logits_bytes, .. } => logits_bytes,
            WorkerResponse::Error { message, .. } => {
                return Err(format!("worker 0 decode error: {message}"));
            }
            _ => return Err(format!("unexpected response from worker 0: {resp:?}")),
        };

        for (_send, recv) in worker_streams.iter_mut().skip(1) {
            let _ = recv_response_quic(recv, rt.handle());
        }

        logits_vec = logits_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        next_token = match sample_from_logits_vec(&logits_vec, temperature, top_p) {
            Ok(t) => t,
            Err(e) => return Err(format!("sample_token failed at step {step}: {e}")),
        };
    }

    if finish_reason.is_none() && !generated_ids.is_empty() {
        finish_reason = Some("length".to_string());
    }

    // Release per-request state on workers to prevent memory leak.
    for (send, _recv) in worker_streams.iter_mut() {
        let cmd = WorkerCommand::ReleaseRequest { request_id };
        let _ = send_command_quic(send, &cmd, rt.handle());
    }

    // Export logits if requested
    if let Some(dir) = export_logits_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("failed to create export dir: {e}"))?;
        let out_path = Path::new(dir).join(format!("logits_{}.bin", request_id));
        write_logits_file(&out_path, vocab_size, &all_logits)
            .map_err(|e| format!("logits export failed: {e}"))?;
        println!("[coordinator] exported logits to {:?}", out_path);
    }

    let text = tokenizer
        .decode(&generated_ids, true)
        .map_err(|e| format!("decode failed: {e}"))?;

    Ok(InferenceResult {
        text,
        prompt_tokens,
        completion_tokens: generated_ids.len(),
        finish_reason,
    })
}

/// Per-request structured trace for the 6c.0 observability plane.
///
/// Records lifecycle timestamps (elapsed ms since coordinator start) and byte
/// accounting per request so a client result can be correlated by `request_id`.
/// Hop counts are derived from the known N/L formulas — prefill runs
/// `layers * (domains - 1)` hops, each decode step the same — so they stay
/// consistent with the ring invariants without per-hop instrumentation.
/// 003 FR-303 adds the request-group lifecycle projection (`cp_degree`,
/// `group_state`, `group_formed_elapsed_ms`, `group_released_elapsed_ms`,
/// `reject_reason`).
#[derive(Clone, Debug, serde::Serialize)]
struct RequestTrace {
    request_id: u64,
    enqueued_elapsed_ms: u64,
    prefill_accepted_elapsed_ms: u64,
    first_token_elapsed_ms: u64,
    completed_elapsed_ms: u64,
    reserved_bytes: Vec<u64>,
    released_bytes: Vec<u64>,
    decode_steps: usize,
    prompt_tokens: usize,
    max_tokens: usize,
    finish_reason: Option<String>,
    error: Option<String>,
    prefill_hops: usize,
    decode_hops: usize,
    cp_degree: usize,
    group_state: String,
    group_formed_elapsed_ms: u64,
    group_released_elapsed_ms: u64,
    reject_reason: Option<String>,
}

/// JSONL sink for per-request traces (6c.0). Disabled when no path is given;
/// enabled it only appends one JSON object per finished request and never
/// changes the inference result.
struct TraceSink {
    writer: Option<std::io::BufWriter<std::fs::File>>,
    start: std::time::Instant,
    in_flight: HashMap<u64, RequestTrace>,
    layers: usize,
    domains: usize,
}

impl TraceSink {
    fn new(path: Option<String>, layers: usize, domains: usize) -> Self {
        let writer = match path {
            Some(path) => match std::fs::File::create(&path) {
                Ok(file) => {
                    println!("[coordinator] tracing per-request traces to {path}");
                    Some(std::io::BufWriter::new(file))
                }
                Err(e) => {
                    eprintln!("[coordinator] cannot open trace file {path}: {e}; tracing disabled");
                    None
                }
            },
            None => None,
        };
        Self {
            writer,
            start: std::time::Instant::now(),
            in_flight: HashMap::new(),
            layers,
            domains,
        }
    }

    fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    fn enqueue(&mut self, request_id: u64) {
        let now = self.elapsed_ms();
        let cp_degree = self.domains.max(1);
        self.in_flight
            .entry(request_id)
            .or_insert_with(|| RequestTrace {
                request_id,
                enqueued_elapsed_ms: now,
                prefill_accepted_elapsed_ms: 0,
                first_token_elapsed_ms: 0,
                completed_elapsed_ms: 0,
                reserved_bytes: Vec::new(),
                released_bytes: Vec::new(),
                decode_steps: 0,
                prompt_tokens: 0,
                max_tokens: 0,
                finish_reason: None,
                error: None,
                prefill_hops: 0,
                decode_hops: 0,
                cp_degree,
                group_state: "pending".to_string(),
                group_formed_elapsed_ms: 0,
                group_released_elapsed_ms: 0,
                reject_reason: None,
            })
            .enqueued_elapsed_ms = now;
    }

    /// Record that the request's group became `Active` (prefill succeeded or
    /// a session append continued the group). `formed_elapsed_ms` is the
    /// coordinator-relative formation time.
    fn group_active(&mut self, request_id: u64, formed_elapsed_ms: u64) {
        if let Some(trace) = self.in_flight.get_mut(&request_id) {
            trace.group_state = "active".to_string();
            trace.group_formed_elapsed_ms = formed_elapsed_ms;
            trace.group_released_elapsed_ms = 0;
            trace.reject_reason = None;
        }
    }

    /// Record that the request's group was released on the completion path.
    fn group_released(&mut self, request_id: u64) {
        let now = self.elapsed_ms();
        if let Some(trace) = self.in_flight.get_mut(&request_id) {
            trace.group_state = "released".to_string();
            trace.group_released_elapsed_ms = now;
        }
    }

    /// Record that the request's group failed (prefill/append/decode error).
    fn group_failed(&mut self, request_id: u64) {
        let now = self.elapsed_ms();
        if let Some(trace) = self.in_flight.get_mut(&request_id) {
            trace.group_state = "failed".to_string();
            trace.group_released_elapsed_ms = now;
        }
    }

    /// Record that the request was rejected before forming an active group.
    fn group_rejected(&mut self, request_id: u64, reason: String) {
        if let Some(trace) = self.in_flight.get_mut(&request_id) {
            trace.group_state = "rejected".to_string();
            trace.reject_reason = Some(reason);
        }
    }

    /// 004 FR-403: stamp the request's actual CP degree. Enqueue defaults to
    /// `self.domains` (ring path); a CP=1 request is stamped to 1 before
    /// `prefill_accepted`, which makes its hop counts naturally zero.
    fn set_request_cp_degree(&mut self, request_id: u64, cp_degree: usize) {
        if let Some(trace) = self.in_flight.get_mut(&request_id) {
            trace.cp_degree = cp_degree;
        }
    }

    fn prefill_accepted(
        &mut self,
        request_id: u64,
        reserved: Vec<u64>,
        prompt_tokens: usize,
        max_tokens: usize,
    ) {
        let now = self.elapsed_ms();
        if let Some(trace) = self.in_flight.get_mut(&request_id) {
            trace.prefill_accepted_elapsed_ms = now;
            trace.reserved_bytes = reserved;
            trace.prompt_tokens = prompt_tokens;
            trace.max_tokens = max_tokens;
            trace.prefill_hops = self.layers * trace.cp_degree.saturating_sub(1);
        }
    }

    fn decode_step(&mut self, request_ids: &[u64]) {
        if self.writer.is_none() {
            return;
        }
        let now = self.elapsed_ms();
        for &request_id in request_ids {
            if let Some(trace) = self.in_flight.get_mut(&request_id) {
                trace.decode_steps += 1;
                if trace.first_token_elapsed_ms == 0 {
                    trace.first_token_elapsed_ms = now;
                }
                trace.decode_hops =
                    trace.decode_steps * self.layers * trace.cp_degree.saturating_sub(1);
            }
        }
    }

    fn complete(
        &mut self,
        request_id: u64,
        finish_reason: Option<String>,
        released_bytes: Vec<u64>,
    ) {
        if let Some(mut trace) = self.in_flight.remove(&request_id) {
            trace.completed_elapsed_ms = self.elapsed_ms();
            trace.finish_reason = finish_reason;
            trace.released_bytes = released_bytes;
            trace.decode_hops =
                trace.decode_steps * self.layers * trace.cp_degree.saturating_sub(1);
            self.emit(&trace);
        }
    }

    fn fail(&mut self, request_id: u64, error: String) {
        if let Some(mut trace) = self.in_flight.remove(&request_id) {
            trace.completed_elapsed_ms = self.elapsed_ms();
            trace.error = Some(error);
            self.emit(&trace);
        }
    }

    fn emit(&mut self, trace: &RequestTrace) {
        let Some(writer) = self.writer.as_mut() else {
            return;
        };
        use std::io::Write;
        if let Ok(line) = serde_json::to_string(trace) {
            let _ = writeln!(writer, "{line}");
            let _ = writer.flush();
        }
    }
}

// ActiveKvReservation and ReservationGuard live in distributed::admission
// (003 FR-302) and are imported above; the ledger stays next to the model.

/// Three-tier per-domain chunk planning shared by the scheduler's admission
/// probe and the prefill path (003 FR-303).
///
/// Tier 1: explicit `--chunk-sizes` override (validated against the domain
/// count and prompt length); tier 2: capacity-aware split; tier 3: even split.
/// Every domain must receive at least one token. On error returns
/// `(short, detailed)`: `short` matches the prefill `Err(...)` text and
/// `detailed` matches the `[error: ...]` result text sent on `job.tx`.
fn plan_chunk_sizes(
    prompt_tokens: usize,
    chunk_sizes_override: &Option<Vec<usize>>,
    capacity_aware: bool,
    worker_capacities: &[u64],
    num_domains: usize,
) -> Result<Vec<usize>, (String, String)> {
    let chunk_sizes: Vec<usize> = if let Some(sizes) = chunk_sizes_override {
        if sizes.len() != num_domains {
            return Err((
                "--chunk-sizes length must match num_domains".to_string(),
                format!(
                    "--chunk-sizes length ({}) must match num_domains ({})",
                    sizes.len(),
                    num_domains
                ),
            ));
        }
        let sum: usize = sizes.iter().sum();
        if sum != prompt_tokens {
            return Err((
                "--chunk-sizes sum must equal prompt length".to_string(),
                format!(
                    "--chunk-sizes sum ({}) must equal prompt length ({})",
                    sum, prompt_tokens
                ),
            ));
        }
        sizes.clone()
    } else if capacity_aware && prompt_tokens >= num_domains {
        crate::capacity::allocate_by_capacity(prompt_tokens, worker_capacities)
    } else {
        let chunk_size = prompt_tokens.div_ceil(num_domains).max(1);
        let mut chunks = Vec::with_capacity(num_domains);
        let mut offset = 0usize;
        for i in 0..num_domains {
            let end = if i == num_domains - 1 {
                prompt_tokens
            } else {
                (offset + chunk_size).min(prompt_tokens)
            };
            chunks.push(end - offset);
            offset = end;
        }
        chunks
    };
    for (i, size) in chunk_sizes.iter().enumerate() {
        if *size == 0 {
            return Err((
                format!("prompt too short for {num_domains} domains"),
                format!(
                    "prompt too short: domain {} received 0 tokens (total {} tokens, {} domains). Each domain needs at least 1 token.",
                    i, prompt_tokens, num_domains
                ),
            ));
        }
    }
    Ok(chunk_sizes)
}

/// Prefill a single request and return an `ActiveRequest` ready for decode batch.
///
/// On prefill failure, sends an error result via `job.tx` and returns `Err`.
///
/// Wrapper contract (G0/FR-101): on any error, a best-effort `ReleaseRequest`
/// is sent to every worker in addition to the `ReservationGuard` ledger
/// release, so both accounting and worker-side KV/context are cleaned up.
#[allow(clippy::too_many_arguments)]
fn prefill_single_request(
    job: InferenceJob,
    tokenizer: &tokenizers::Tokenizer,
    config: &ModelConfig,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    chunk_sizes_override: &Option<Vec<usize>>,
    capacity_aware: bool,
    worker_capacities: &[u64],
    raw_worker_capacities: &[u64],
    workspace_reserve_mb: u64,
    kv_ledger: &mut ActiveKvReservation,
    rt: &tokio::runtime::Runtime,
    strategy: RingSchedulingStrategy,
    continuation_budget: usize,
    export_logits_dir: Option<&str>,
) -> Result<ActiveRequest, String> {
    let request_id = job.request_id;
    let outcome = prefill_single_request_inner(
        job,
        tokenizer,
        config,
        worker_streams,
        chunk_sizes_override,
        capacity_aware,
        worker_capacities,
        raw_worker_capacities,
        workspace_reserve_mb,
        kv_ledger,
        rt,
        strategy,
        continuation_budget,
        export_logits_dir,
    );
    release_on_error(outcome, || {
        release_request_on_workers(worker_streams, request_id, rt)
    })
}

#[allow(clippy::too_many_arguments)]
fn prefill_single_request_inner(
    job: InferenceJob,
    tokenizer: &tokenizers::Tokenizer,
    config: &ModelConfig,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    chunk_sizes_override: &Option<Vec<usize>>,
    capacity_aware: bool,
    worker_capacities: &[u64],
    raw_worker_capacities: &[u64],
    workspace_reserve_mb: u64,
    kv_ledger: &mut ActiveKvReservation,
    rt: &tokio::runtime::Runtime,
    strategy: RingSchedulingStrategy,
    continuation_budget: usize,
    export_logits_dir: Option<&str>,
) -> Result<ActiveRequest, String> {
    let eos_token = config.eos_token_id();
    let vocab_size = config.vocab_size;
    let num_domains = worker_streams.len();

    // Tokenize
    let encoding = tokenizer
        .encode(job.prompt.as_str(), true)
        .map_err(|e| format!("encode failed: {e}"))?;
    let prompt_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
    let prompt_tokens = prompt_ids.len();

    // Chunk allocation shares the scheduler's admission-probe plan so the
    // prefill reservation and the pending-queue probe cannot drift (003 FR-303).
    let chunk_sizes = match plan_chunk_sizes(
        prompt_tokens,
        chunk_sizes_override,
        capacity_aware,
        worker_capacities,
        num_domains,
    ) {
        Ok(sizes) => sizes,
        Err((short, detailed)) => {
            let _ = job.tx.send(InferenceResult {
                text: format!("[error: {detailed}]"),
                prompt_tokens: 0,
                completion_tokens: 0,
                finish_reason: Some("error".to_string()),
            });
            return Err(short);
        }
    };

    // Apply ring scheduling strategy (vanilla/striped/zigzag).
    let domain_inputs = apply_ring_strategy(&prompt_ids, &chunk_sizes, strategy);

    // Byte-level KV admission (003 FR-302): freeze this request's per-domain
    // per-layer reservation and prove active + (P + D) + workspace fits raw
    // worker capacity before any worker sees a Prefill command. Unknown
    // capacity, unit overflow, and one-byte-short all fail closed here.
    // keep_kv requests additionally reserve per-domain continuation headroom
    // for later append segments of the same session.
    let continuation_headroom = if job.keep_kv {
        session_continuation_headroom(worker_capacities, continuation_budget)
    } else {
        Vec::new()
    };
    let reservation = match service_layer_capacities_sd(
        worker_capacities,
        job.request_id,
        &chunk_sizes,
        job.max_tokens,
        config.num_layers,
        &continuation_headroom,
    ) {
        Ok(reservation) => reservation,
        Err(error) => {
            let _ = job.tx.send(InferenceResult {
                text: format!("[error: SD KV byte admission failed: {error}]"),
                prompt_tokens: 0,
                completion_tokens: 0,
                finish_reason: Some("error".to_string()),
            });
            return Err(format!("SD service KV byte admission failed: {error}"));
        }
    };
    let geom = KvGeometry {
        num_kv_heads: config.num_kv_heads(),
        head_dim: config.head_dim(),
        element_size_bytes: config.kv_element_size_bytes(),
    };
    let active_before = kv_ledger.used_bytes().to_vec();
    let estimate = match evaluate_demand(
        raw_worker_capacities,
        &active_before,
        &chunk_sizes,
        &reservation,
        geom,
        workspace_reserve_mb,
    ) {
        Ok(estimate) => estimate,
        Err(error) => {
            let _ = job.tx.send(InferenceResult {
                text: format!("[error: service KV byte admission failed: {error}]"),
                prompt_tokens: 0,
                completion_tokens: 0,
                finish_reason: Some("error".to_string()),
            });
            return Err(format!("service KV byte admission failed: {error}"));
        }
    };

    // Active-request accounting: atomically check active sum + this request
    // against every worker budget before dispatch. A guard releases the
    // reservation on any later prefill error; the caller commits it on success.
    if let Err(error) =
        kv_ledger.try_reserve(job.request_id, &estimate.total_kv_bytes_per_domain)
    {
        let _ = job.tx.send(InferenceResult {
            text: format!("[error: {error}]"),
            prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason: Some("error".to_string()),
        });
        return Err(error);
    }
    let mut reservation_guard = ReservationGuard::new(kv_ledger, job.request_id);
    println!(
        "[coordinator] service request {} KV byte admission: p_kv={:?} d_kv={:?} workspace={:?} active={:?} total_kv={:?} bytes_per_token_per_layer={} status=accepted",
        job.request_id,
        estimate.p_kv_bytes_per_domain,
        estimate.d_kv_bytes_per_domain,
        estimate.workspace_bytes_per_domain,
        active_before,
        estimate.total_kv_bytes_per_domain,
        estimate.bytes_per_token_per_layer
    );

    // Legacy chunk boundaries (only meaningful for vanilla; kept for ActiveRequest compatibility).
    let mut chunk_boundaries = vec![0usize];
    for size in &chunk_sizes {
        chunk_boundaries.push(chunk_boundaries.last().unwrap() + size);
    }

    // Prefill with the frozen per-domain reservations from admission.
    for (domain_id, (send, _recv)) in worker_streams.iter_mut().enumerate() {
        let (chunk, position_ids, seq_offset) = &domain_inputs[domain_id];
        let cmd = WorkerCommand::Prefill {
            request_id: job.request_id,
            chunk: chunk.clone(),
            seq_offset: *seq_offset,
            position_ids: Some(position_ids.clone()),
            layer_kv_capacities: Some(reservation[domain_id].clone()),
        };
        if let Err(e) = send_command_quic(send, &cmd, rt.handle()) {
            let _ = job.tx.send(InferenceResult {
                text: format!("[error: send Prefill failed: {e}]"),
                prompt_tokens: 0,
                completion_tokens: 0,
                finish_reason: Some("error".to_string()),
            });
            return Err(format!("send Prefill failed: {e}"));
        }
    }

    let mut max_global_seq_len = 0usize;
    let mut last_logits_bytes: Vec<u8> = Vec::new();
    for (domain_id, (_send, recv)) in worker_streams.iter_mut().enumerate() {
        let resp = match recv_response_quic(recv, rt.handle()) {
            Ok(r) => r,
            Err(e) => {
                let _ = job.tx.send(InferenceResult {
                    text: format!("[error: recv PrefillDone failed: {e}]"),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    finish_reason: Some("error".to_string()),
                });
                return Err(format!("recv PrefillDone failed: {e}"));
            }
        };
        match resp {
            WorkerResponse::PrefillDone {
                last_logits_bytes: bytes,
                global_seq_len,
                ..
            } => {
                if global_seq_len > max_global_seq_len {
                    max_global_seq_len = global_seq_len;
                    last_logits_bytes = bytes;
                }
            }
            WorkerResponse::Error { message, .. } => {
                let _ = job.tx.send(InferenceResult {
                    text: format!("[error: worker {domain_id} prefill error: {message}]"),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    finish_reason: Some("error".to_string()),
                });
                return Err(format!("worker {domain_id} prefill error: {message}"));
            }
            _ => {
                let _ = job.tx.send(InferenceResult {
                    text: format!("[error: unexpected response from worker {domain_id}: {resp:?}]"),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    finish_reason: Some("error".to_string()),
                });
                return Err(format!(
                    "unexpected response from worker {domain_id}: {resp:?}"
                ));
            }
        }
    }

    // Sync global_seq_len
    for (send, _recv) in worker_streams.iter_mut() {
        let cmd = WorkerCommand::SyncGlobalSeqLen {
            request_id: job.request_id,
            len: max_global_seq_len,
        };
        let _ = send_command_quic(send, &cmd, rt.handle());
    }

    // Sample first token from last worker's logits
    let logits_vec: Vec<f32> = last_logits_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if logits_vec.len() != vocab_size {
        let _ = job.tx.send(InferenceResult {
            text: format!(
                "[error: logits size mismatch: expected {}, got {}]",
                vocab_size,
                logits_vec.len()
            ),
            prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason: Some("error".to_string()),
        });
        return Err(format!(
            "logits size mismatch: expected {}, got {}",
            vocab_size,
            logits_vec.len()
        ));
    }
    let first_token = match sample_from_logits_vec(&logits_vec, job.temperature, job.top_p) {
        Ok(t) => t,
        Err(e) => {
            let _ = job.tx.send(InferenceResult {
                text: format!("[error: sample_token failed: {e}]"),
                prompt_tokens: 0,
                completion_tokens: 0,
                finish_reason: Some("error".to_string()),
            });
            return Err(format!("sample_token failed: {e}"));
        }
    };

    // Optional route-B dump export (test-only observability): same layout the
    // experimental continuation E2E writes, one directory per request. Export
    // failures are logged but never fail the request.
    if let Some(dir) = export_logits_dir {
        let out_dir = Path::new(dir).join(format!("request_{}", job.request_id));
        let meta = serde_json::json!({
            "mode": "service",
            "device": "distributed-workers",
            "request_id": job.request_id,
            "session_id": job.session_id,
            "keep_kv": job.keep_kv,
            "domains": num_domains,
            "layers": config.num_layers,
            "prompt_tokens": prompt_tokens,
            "prefill_argmax": first_token,
        });
        if let Err(e) = export_logits_dump(&out_dir, &[("prefill_last_logits", &logits_vec)], &meta)
        {
            eprintln!(
                "[coordinator] request {} prefill logits export failed: {e}",
                job.request_id
            );
        }
    }

    let mut generated_ids: Vec<u32> = Vec::new();
    let mut finish_reason = None;

    let token = first_token as u32;
    generated_ids.push(token);
    if Some(token) == eos_token {
        finish_reason = Some("stop".to_string());
    }

    // Prefill succeeded and the request is entering the active set: keep the
    // reservation. Drop of the guard then releases nothing.
    reservation_guard.committed = true;

    Ok(ActiveRequest {
        request_id: job.request_id,
        prompt: job.prompt,
        max_tokens: job.max_tokens,
        temperature: job.temperature,
        top_p: job.top_p,
        prompt_ids,
        prompt_tokens,
        chunk_boundaries,
        generated_ids,
        next_token: first_token,
        // Mainline self-driving decode: the first fed decode token sits at
        // prompt_tokens (position right after the prompt); the starter is
        // request-scoped for spread, correctness is starter-agnostic.
        next_position: prompt_tokens as i64,
        next_starter: (job.request_id as usize) % worker_streams.len(),
        finish_reason,
        execution: ExecutionMode::Ring,
        result_tx: job.tx,
        stream_tx: job.stream_tx,
    })
}

/// 004 FR-404: state of one CP=1 prefill whose `StandalonePrefill` command has
/// been sent to its owning domain, awaiting `PrefillDone` in
/// `finish_standalone_prefill`.
struct PreparedStandalonePrefill {
    job: InferenceJob,
    request_id: u64,
    domain: usize,
    prompt_ids: Vec<i64>,
    prompt_tokens: usize,
}

/// Send the terminal error result for a standalone prefill whose job is still
/// owned by the prefill path.
fn send_prepare_error(tx: tokio::sync::oneshot::Sender<InferenceResult>, message: &str) {
    let _ = tx.send(InferenceResult {
        text: format!("[error: {message}]"),
        prompt_tokens: 0,
        completion_tokens: 0,
        finish_reason: Some("error".to_string()),
    });
}

/// 004 FR-403/FR-404: prepare one CP=1 standalone prefill on `domain` —
/// tokenize, run the single-domain KV byte admission, reserve only this
/// domain's slice of the ledger, and send `StandalonePrefill`. Does not wait
/// for `PrefillDone`, so callers can send every command first (send-all) and
/// collect afterwards via `finish_standalone_prefill` (collect). On error the
/// reservation is rolled back and the error result is sent to the job; the
/// caller sends `ReleaseRequest` to the owning domain only.
#[allow(clippy::too_many_arguments)]
fn prepare_standalone_prefill(
    job: InferenceJob,
    tokenizer: &tokenizers::Tokenizer,
    config: &ModelConfig,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    domain: usize,
    raw_worker_capacities: &[u64],
    workspace_reserve_mb: u64,
    kv_ledger: &mut ActiveKvReservation,
    rt: &tokio::runtime::Runtime,
) -> Result<PreparedStandalonePrefill, String> {
    if domain >= worker_streams.len() {
        let message = format!(
            "standalone prefill domain {domain} out of range ({} domains)",
            worker_streams.len()
        );
        send_prepare_error(job.tx, &message);
        return Err(message);
    }

    // Tokenize
    let encoding = match tokenizer.encode(job.prompt.as_str(), true) {
        Ok(encoding) => encoding,
        Err(e) => {
            let message = format!("encode failed: {e}");
            send_prepare_error(job.tx, &message);
            return Err(message);
        }
    };
    let prompt_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
    let prompt_tokens = prompt_ids.len();
    if prompt_tokens == 0 {
        let message = "standalone CP=1 prefill requires a non-empty prompt".to_string();
        send_prepare_error(job.tx, &message);
        return Err(message);
    }

    // Standalone CP=1 admission (004 FR-402): every layer reserves the whole
    // prompt + decode horizon on this single domain; one-byte short fails
    // closed before any worker sees StandalonePrefill.
    let caps = match standalone_layer_capacities(prompt_tokens, job.max_tokens, config.num_layers)
    {
        Ok(caps) => caps,
        Err(error) => {
            let message = format!("standalone KV byte admission failed: {error}");
            send_prepare_error(job.tx, &message);
            return Err(message);
        }
    };
    let geom = KvGeometry {
        num_kv_heads: config.num_kv_heads(),
        head_dim: config.head_dim(),
        element_size_bytes: config.kv_element_size_bytes(),
    };
    let active_before = kv_ledger.used_bytes().to_vec();
    let estimate = match evaluate_standalone_demand(
        raw_worker_capacities,
        &active_before,
        domain,
        prompt_tokens,
        job.max_tokens,
        config.num_layers,
        &geom,
        workspace_reserve_mb,
    ) {
        Ok(estimate) => estimate,
        Err(error) => {
            let message = format!("standalone KV byte admission failed: {error}");
            send_prepare_error(job.tx, &message);
            return Err(message);
        }
    };

    // CP=1 ledger vector: only the owning domain is charged; every other
    // domain reserves 0 bytes so ring admission on the remaining domains sees
    // an unchanged ledger (domain mutual exclusion is enforced by occupancy).
    let mut reserve_vec = vec![0u64; raw_worker_capacities.len()];
    reserve_vec[domain] = estimate.total_kv_bytes_per_domain[0];
    if let Err(error) = kv_ledger.try_reserve(job.request_id, &reserve_vec) {
        send_prepare_error(job.tx, &error);
        return Err(error);
    }
    // From here on the reservation is live: every error path must release it.
    let request_id = job.request_id;
    println!(
        "[coordinator] standalone request {} domain {} KV byte admission: p_kv={:?} d_kv={:?} workspace={:?} active={:?} total_kv={:?} bytes_per_token_per_layer={} status=accepted",
        job.request_id,
        domain,
        estimate.p_kv_bytes_per_domain,
        estimate.d_kv_bytes_per_domain,
        estimate.workspace_bytes_per_domain,
        active_before,
        estimate.total_kv_bytes_per_domain,
        estimate.bytes_per_token_per_layer
    );

    let position_ids: Vec<i64> = (0..prompt_tokens as i64).collect();
    let cmd = WorkerCommand::StandalonePrefill {
        request_id,
        chunk: prompt_ids.clone(),
        seq_offset: 0,
        position_ids: Some(position_ids),
        layer_kv_capacities: Some(caps),
    };
    if let Err(e) = send_command_quic(&mut worker_streams[domain].0, &cmd, rt.handle()) {
        kv_ledger.release(request_id);
        let message = format!("send StandalonePrefill failed: {e}");
        send_prepare_error(job.tx, &message);
        return Err(message);
    }
    Ok(PreparedStandalonePrefill {
        job,
        request_id,
        domain,
        prompt_ids,
        prompt_tokens,
    })
}

/// 004 FR-403/FR-404: collect the `PrefillDone` for one prepared CP=1
/// prefill, sample the first token, optionally export logits, and build the
/// active request. On error the error result is sent to the job and the
/// caller must release the ledger reservation and the worker state exactly
/// once.
fn finish_standalone_prefill(
    prepared: PreparedStandalonePrefill,
    config: &ModelConfig,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    rt: &tokio::runtime::Runtime,
    export_logits_dir: Option<&str>,
) -> Result<ActiveRequest, String> {
    let PreparedStandalonePrefill {
        job,
        request_id: _,
        domain,
        prompt_ids,
        prompt_tokens,
    } = prepared;
    let eos_token = config.eos_token_id();
    let vocab_size = config.vocab_size;
    let resp = match recv_response_quic(&mut worker_streams[domain].1, rt.handle()) {
        Ok(resp) => resp,
        Err(e) => {
            let message = format!("recv StandalonePrefillDone failed: {e}");
            send_prepare_error(job.tx, &message);
            return Err(message);
        }
    };
    let last_logits_bytes = match resp {
        WorkerResponse::PrefillDone {
            last_logits_bytes: bytes,
            ..
        } => bytes,
        WorkerResponse::Error { message, .. } => {
            let message = format!("worker {domain} standalone prefill error: {message}");
            send_prepare_error(job.tx, &message);
            return Err(message);
        }
        other => {
            let message = format!("unexpected response from worker {domain}: {other:?}");
            send_prepare_error(job.tx, &message);
            return Err(message);
        }
    };

    let logits_vec: Vec<f32> = last_logits_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if logits_vec.len() != vocab_size {
        let message = format!(
            "logits size mismatch: expected {}, got {}",
            vocab_size,
            logits_vec.len()
        );
        send_prepare_error(job.tx, &message);
        return Err(message);
    }
    let first_token = match sample_from_logits_vec(&logits_vec, job.temperature, job.top_p) {
        Ok(t) => t,
        Err(e) => {
            let message = format!("sample_token failed: {e}");
            send_prepare_error(job.tx, &message);
            return Err(message);
        }
    };

    if let Some(dir) = export_logits_dir {
        let out_dir = Path::new(dir).join(format!("request_{}", job.request_id));
        let meta = serde_json::json!({
            "mode": "cp1",
            "domain": domain,
            "device": "distributed-workers",
            "request_id": job.request_id,
            "session_id": job.session_id,
            "keep_kv": job.keep_kv,
            "domains": 1,
            "layers": config.num_layers,
            "prompt_tokens": prompt_tokens,
            "prefill_argmax": first_token,
        });
        if let Err(e) = export_logits_dump(&out_dir, &[("prefill_last_logits", &logits_vec)], &meta)
        {
            eprintln!(
                "[coordinator] request {} standalone prefill logits export failed: {e}",
                job.request_id
            );
        }
    }

    let mut generated_ids: Vec<u32> = Vec::new();
    let mut finish_reason = None;
    let token = first_token as u32;
    generated_ids.push(token);
    if Some(token) == eos_token {
        finish_reason = Some("stop".to_string());
    }

    Ok(ActiveRequest {
        request_id: job.request_id,
        prompt: job.prompt,
        max_tokens: job.max_tokens,
        temperature: job.temperature,
        top_p: job.top_p,
        prompt_ids,
        prompt_tokens,
        chunk_boundaries: vec![0, prompt_tokens],
        generated_ids,
        next_token: first_token,
        next_position: prompt_tokens as i64,
        // Standalone decode has no ring starter rotation.
        next_starter: 0,
        finish_reason,
        execution: ExecutionMode::Cp1 {
            domain: domain as u64,
        },
        result_tx: job.tx,
        stream_tx: job.stream_tx,
    })
}

/// Send an error result back to the HTTP client of a job that never entered
/// (or left) the scheduler, following the prefill error-path pattern.
fn send_job_error(job: InferenceJob, message: &str) {
    let _ = job.tx.send(InferenceResult {
        text: format!("[error: {message}]"),
        prompt_tokens: 0,
        completion_tokens: 0,
        finish_reason: Some("error".to_string()),
    });
}

// ===== 003 FR-303 request pool: admission probe, scheduling plan, rejection =====

/// Scheduler-side admission probe result for one pending request.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PendingAdmission {
    /// Fits the current active ledger: eligible to be selected this round.
    Admissible,
    /// Fits an empty ledger but not the current one: stays pending.
    WaitForCapacity,
    /// Cannot fit even with an empty active ledger (or is malformed):
    /// rejected immediately before occupying the pending queue.
    Reject { reason: String },
}

/// Probe one pending request against the capacity model without mutating state.
///
/// Mirrors the exact arithmetic `prefill_single_request_inner` runs:
/// `plan_chunk_sizes` -> `service_layer_capacities_sd` (with keep_kv
/// continuation headroom) -> `evaluate_demand` against the current ledger's
/// active bytes. When the current ledger cannot fit the request, a retry
/// against a zero-active ledger distinguishes "wait for capacity" from
/// "never fits" (`Reject` with a `capacity:` reason).
#[allow(clippy::too_many_arguments)]
fn probe_pending_admission(
    job: &InferenceJob,
    prompt_tokens: usize,
    ledger_used: &[u64],
    config: &ModelConfig,
    worker_capacities: &[u64],
    raw_capacity_mb: &[u64],
    workspace_reserve_mb: u64,
    chunk_sizes_override: &Option<Vec<usize>>,
    capacity_aware: bool,
    continuation_budget: usize,
    num_domains: usize,
) -> PendingAdmission {
    let chunk_sizes = match plan_chunk_sizes(
        prompt_tokens,
        chunk_sizes_override,
        capacity_aware,
        worker_capacities,
        num_domains,
    ) {
        Ok(sizes) => sizes,
        Err((short, detailed)) => {
            let reason = if short.starts_with("prompt too short") {
                format!("prompt_too_short: {detailed}")
            } else {
                format!("admission_invalid: {detailed}")
            };
            return PendingAdmission::Reject { reason };
        }
    };
    let continuation_headroom = if job.keep_kv {
        session_continuation_headroom(worker_capacities, continuation_budget)
    } else {
        Vec::new()
    };
    let reservation = match service_layer_capacities_sd(
        worker_capacities,
        job.request_id,
        &chunk_sizes,
        job.max_tokens,
        config.num_layers,
        &continuation_headroom,
    ) {
        Ok(reservation) => reservation,
        Err(error) => {
            return PendingAdmission::Reject {
                reason: format!("admission_invalid: {error}"),
            }
        }
    };
    let geom = KvGeometry {
        num_kv_heads: config.num_kv_heads(),
        head_dim: config.head_dim(),
        element_size_bytes: config.kv_element_size_bytes(),
    };
    match evaluate_demand(
        raw_capacity_mb,
        ledger_used,
        &chunk_sizes,
        &reservation,
        geom,
        workspace_reserve_mb,
    ) {
        Ok(_) => PendingAdmission::Admissible,
        Err(AdmissionError::CapacityExceeded { .. }) => {
            // Distinguish "wait for active requests to finish" from "this
            // deployment can never fit the request" (empty-ledger retry).
            let empty = vec![0u64; raw_capacity_mb.len()];
            match evaluate_demand(
                raw_capacity_mb,
                &empty,
                &chunk_sizes,
                &reservation,
                geom,
                workspace_reserve_mb,
            ) {
                Ok(_) => PendingAdmission::WaitForCapacity,
                Err(AdmissionError::CapacityExceeded {
                    domain,
                    required_kv_bytes,
                    workspace_bytes,
                    capacity_bytes,
                    ..
                }) => PendingAdmission::Reject {
                    reason: format!(
                        "capacity: domain {domain} required_kv_bytes={required_kv_bytes} workspace_bytes={workspace_bytes} capacity_bytes={capacity_bytes}"
                    ),
                },
                Err(other) => PendingAdmission::Reject {
                    reason: format!("admission_invalid: {other}"),
                },
            }
        }
        Err(other) => PendingAdmission::Reject {
            reason: format!("admission_invalid: {other}"),
        },
    }
}

/// Per-entry scheduling probe fed into [`plan_pending_decisions`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum PendingProbe {
    /// Continuation append: can only run on an otherwise idle service.
    Append,
    /// Normal request that fits the current ledger.
    Admissible,
    /// Normal request that fits an empty ledger but not the current one.
    WaitForCapacity,
    /// Normal request that can never be admitted (or is malformed).
    Reject(String),
}

/// 004 FR-403: snapshot active CP=1 domain owners and ring activity for one
/// scheduling round. Used by the mode-aware pending probe to enforce domain
/// mutual exclusion between ring and CP=1 requests.
fn domain_occupancy(scheduler: &BatchScheduler, domains: usize) -> DomainOccupancy {
    let mut occupancy = DomainOccupancy::for_domains(domains);
    for req in scheduler.active_requests().values() {
        match req.execution {
            ExecutionMode::Ring => occupancy.ring_active += 1,
            ExecutionMode::Cp1 { domain } => {
                if let Some(slot) = occupancy.cp1_owner.get_mut(domain as usize) {
                    *slot = Some(req.request_id);
                }
            }
        }
    }
    occupancy
}

/// 004 FR-403: probe one non-append pending entry under a CP=1-capable mode
/// (`Cp1` / `Adaptive`). Returns the policy-facing probe plus the concrete
/// dispatch decision to execute if the entry is selected this round.
#[allow(clippy::too_many_arguments)]
fn probe_pending_dispatch(
    mode: DispatchMode,
    entry: &PendingJob,
    ledger_used: &[u64],
    occupancy: &DomainOccupancy,
    config: &ModelConfig,
    worker_capacities: &[u64],
    raw_capacity_mb: &[u64],
    workspace_reserve_mb: u64,
    chunk_sizes_override: &Option<Vec<usize>>,
    capacity_aware: bool,
    continuation_budget: usize,
    num_domains: usize,
) -> (PendingProbe, Option<DispatchDecision>) {
    let geom = KvGeometry {
        num_kv_heads: config.num_kv_heads(),
        head_dim: config.head_dim(),
        element_size_bytes: config.kv_element_size_bytes(),
    };
    let cand = DispatchCandidate {
        prompt_tokens: entry.profile.prompt_tokens,
        max_tokens: entry.job.max_tokens,
        keep_kv: entry.job.keep_kv,
        append: entry.job.append,
    };
    let probe = probe_job_dispatch(
        mode,
        &cand,
        raw_capacity_mb,
        ledger_used,
        occupancy,
        config.num_layers,
        &geom,
        workspace_reserve_mb,
        || match probe_pending_admission(
            &entry.job,
            entry.profile.prompt_tokens,
            ledger_used,
            config,
            worker_capacities,
            raw_capacity_mb,
            workspace_reserve_mb,
            chunk_sizes_override,
            capacity_aware,
            continuation_budget,
            num_domains,
        ) {
            PendingAdmission::Admissible => Ok(true),
            PendingAdmission::WaitForCapacity => Ok(false),
            PendingAdmission::Reject { reason } => Err(reason),
        },
    );
    match probe {
        DispatchProbe::Cp1Admissible { domain } => (
            PendingProbe::Admissible,
            Some(DispatchDecision::Cp1 { domain }),
        ),
        DispatchProbe::Cp1Wait | DispatchProbe::RingWait => {
            (PendingProbe::WaitForCapacity, None)
        }
        DispatchProbe::RingAdmissible => (
            PendingProbe::Admissible,
            Some(DispatchDecision::Ring),
        ),
        DispatchProbe::Reject { reason } => (PendingProbe::Reject(reason), None),
    }
}

/// Pure scheduling decision over a pending-queue snapshot.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct PendingPlan {
    /// Indices (into the snapshot) to reject immediately, with reasons.
    rejects: Vec<(usize, String)>,
    /// Index (into the snapshot) selected for execution this round.
    selected: Option<usize>,
}

/// Decide this round's rejects and selected entry from pending profiles and
/// per-entry probes (003 FR-303).
///
/// Rules (plan §1.4):
/// 1. A continuation append on an otherwise idle service
///    (`service_idle && pending.len() == 1`) is selected directly and never
///    enters the policy view; any other append is rejected with the existing
///    idle-service message.
/// 2. `PendingProbe::Reject` entries are rejected immediately and dropped
///    from the policy view (an unadmittable head never blocks a
///    `capacity-greedy` selection).
/// 3. The remaining entries form the [`SchedulingView`] with freshly computed
///    `waited_ms`/`admissible_now`; the policy's `Admit { index }` is honored
///    only when it points at an admissible entry (fail-closed).
/// 4. Missing probes are treated as not admissible (never silently admitted).
fn plan_pending_decisions(
    pending: &[PendingView],
    probes: &[PendingProbe],
    service_idle: bool,
    policy: &dyn SchedulingPolicy,
    now_ms: u64,
) -> PendingPlan {
    let mut plan = PendingPlan::default();
    let mut view_entries: Vec<PendingView> = Vec::with_capacity(pending.len());
    let mut view_indices: Vec<usize> = Vec::with_capacity(pending.len());
    for (index, entry) in pending.iter().enumerate() {
        let admissible = match probes.get(index) {
            Some(PendingProbe::Append) => {
                if service_idle && pending.len() == 1 {
                    plan.selected = Some(index);
                } else {
                    plan.rejects.push((
                        index,
                        "append requires idle service (no other active or pending requests)"
                            .to_string(),
                    ));
                }
                continue;
            }
            Some(PendingProbe::Reject(reason)) => {
                plan.rejects.push((index, reason.clone()));
                continue;
            }
            Some(PendingProbe::Admissible) => true,
            Some(PendingProbe::WaitForCapacity) | None => false,
        };
        let mut view = entry.clone();
        view.waited_ms = now_ms.saturating_sub(entry.enqueue_ms);
        view.admissible_now = admissible;
        view_entries.push(view);
        view_indices.push(index);
    }
    if plan.selected.is_none() && !view_entries.is_empty() {
        let view = SchedulingView::new(now_ms, view_entries);
        if let PolicyDecision::Admit { index } = policy.select(&view) {
            let admissible = view
                .pending
                .get(index)
                .map(|entry| entry.admissible_now)
                .unwrap_or(false);
            if admissible {
                if let Some(&original_index) = view_indices.get(index) {
                    plan.selected = Some(original_index);
                }
            }
        }
    }
    plan
}

/// Apply a [`PendingPlan`] to the scheduler's pending queue: remove the
/// selected entry (if any) and all rejected entries. Returns the selected
/// entry and the rejected `(entry, reason)` pairs in original queue order.
fn apply_pending_plan(
    scheduler: &mut BatchScheduler,
    plan: &PendingPlan,
) -> (Option<PendingJob>, Vec<(PendingJob, String)>) {
    let selected = plan
        .selected
        .and_then(|index| scheduler.remove_pending(index));
    let mut rejects = plan.rejects.clone();
    rejects.sort_by(|a, b| b.0.cmp(&a.0));
    let mut rejected: Vec<(PendingJob, String)> = Vec::with_capacity(rejects.len());
    for (index, reason) in rejects {
        let adjusted = if plan.selected.map(|s| index > s).unwrap_or(false) {
            index.saturating_sub(1)
        } else {
            index
        };
        if let Some(entry) = scheduler.remove_pending(adjusted) {
            rejected.push((entry, reason));
        }
    }
    rejected.reverse();
    (selected, rejected)
}

/// Reject a request before any active group forms (003 FR-303): record the
/// terminal `Rejected` group, stamp the trace (`group_state=rejected` +
/// `reject_reason`), send the error result, bump `rejected_requests` and
/// `groups_rejected`, and log.
#[allow(clippy::too_many_arguments)]
fn reject_request(
    job: InferenceJob,
    reason: String,
    groups: &mut GroupRegistry,
    trace_sink: &mut TraceSink,
    rejected_counter: &AtomicU64,
    groups_rejected_counter: &AtomicU64,
    now_ms: u64,
) {
    let request_id = job.request_id;
    if let Err(error) = groups.reject(request_id, reason.clone(), now_ms) {
        eprintln!("[coordinator] request {request_id} group reject record failed: {error}");
    }
    trace_sink.group_rejected(request_id, reason.clone());
    trace_sink.fail(request_id, reason.clone());
    send_job_error(job, &reason);
    rejected_counter.fetch_add(1, Ordering::SeqCst);
    groups_rejected_counter.fetch_add(1, Ordering::SeqCst);
    eprintln!("[coordinator] request {request_id} rejected: {reason}");
}

/// Enqueue one HTTP job into the pending pool with its tokenized profile and
/// reject statically-unadmittable requests immediately (003 FR-303).
///
/// Runs in the dequeue loop (Phase 1/4) after `queued_counter.fetch_sub`:
/// tokenize failure -> reject `tokenize: ...`; a request that cannot fit even
/// an empty active ledger (or has a malformed prompt/chunk plan) -> reject
/// with the probe reason; everything else enters the pending queue with its
/// [`RequestProfile`] stamped by the scheduler. Appends keep their phase-1
/// profile placeholder (prompt_tokens 0); their capacity is enforced by
/// `append_continuation_request`.
///
/// 004 FR-403: under non-ring dispatch modes `keep_kv`/`append` requests are
/// rejected with `keep_kv_requires_ring`, and static admission is probed under
/// the configured mode (CP=1 empty-ledger domain fit; adaptive falls back to
/// the ring probe).
#[allow(clippy::too_many_arguments)]
fn enqueue_job_with_probe(
    job: InferenceJob,
    scheduler: &mut BatchScheduler,
    groups: &mut GroupRegistry,
    trace_sink: &mut TraceSink,
    tokenizer: &tokenizers::Tokenizer,
    config: &ModelConfig,
    worker_capacities: &[u64],
    raw_capacity_mb: &[u64],
    workspace_reserve_mb: u64,
    chunk_sizes_override: &Option<Vec<usize>>,
    capacity_aware: bool,
    continuation_budget: usize,
    num_domains: usize,
    dispatch_mode: DispatchMode,
    rejected_counter: &AtomicU64,
    groups_rejected_counter: &AtomicU64,
    now_ms: u64,
) {
    let request_id = job.request_id;
    trace_sink.enqueue(request_id);
    if job.append {
        if dispatch_mode != DispatchMode::Ring {
            reject_request(
                job,
                "keep_kv_requires_ring".to_string(),
                groups,
                trace_sink,
                rejected_counter,
                groups_rejected_counter,
                now_ms,
            );
            return;
        }
        let profile = RequestProfile::for_job(&job, 0);
        scheduler.enqueue_with_profile(job, profile, now_ms);
        return;
    }
    if job.keep_kv && dispatch_mode != DispatchMode::Ring {
        reject_request(
            job,
            "keep_kv_requires_ring".to_string(),
            groups,
            trace_sink,
            rejected_counter,
            groups_rejected_counter,
            now_ms,
        );
        return;
    }
    let prompt_tokens = match tokenizer.encode(job.prompt.as_str(), true) {
        Ok(encoding) => encoding.get_ids().len(),
        Err(e) => {
            let reason = format!("tokenize: encode failed: {e}");
            reject_request(
                job,
                reason,
                groups,
                trace_sink,
                rejected_counter,
                groups_rejected_counter,
                now_ms,
            );
            return;
        }
    };
    // Static (empty-ledger) admission probe under the configured dispatch mode.
    let empty_ledger = vec![0u64; raw_capacity_mb.len()];
    let empty_occupancy = DomainOccupancy::for_domains(raw_capacity_mb.len());
    let geom = KvGeometry {
        num_kv_heads: config.num_kv_heads(),
        head_dim: config.head_dim(),
        element_size_bytes: config.kv_element_size_bytes(),
    };
    let cand = DispatchCandidate {
        prompt_tokens,
        max_tokens: job.max_tokens,
        keep_kv: job.keep_kv,
        append: false,
    };
    let probe = probe_job_dispatch(
        dispatch_mode,
        &cand,
        raw_capacity_mb,
        &empty_ledger,
        &empty_occupancy,
        config.num_layers,
        &geom,
        workspace_reserve_mb,
        || match probe_pending_admission(
            &job,
            prompt_tokens,
            &empty_ledger,
            config,
            worker_capacities,
            raw_capacity_mb,
            workspace_reserve_mb,
            chunk_sizes_override,
            capacity_aware,
            continuation_budget,
            num_domains,
        ) {
            PendingAdmission::Admissible => Ok(true),
            PendingAdmission::WaitForCapacity => Ok(false),
            PendingAdmission::Reject { reason } => Err(reason),
        },
    );
    if let DispatchProbe::Reject { reason } = probe {
        reject_request(
            job,
            reason,
            groups,
            trace_sink,
            rejected_counter,
            groups_rejected_counter,
            now_ms,
        );
        return;
    }
    let profile = RequestProfile::for_job(&job, prompt_tokens);
    scheduler.enqueue_with_profile(job, profile, now_ms);
}

/// Run one stationary continuation append for a live session and return an
/// `ActiveRequest` (seeded with the first append token) that re-enters the
/// regular decode batch under the session's original `request_id`, so the
/// workers keep using the frozen KV context of that id.
///
/// On any failure the error result is sent via `job.tx` and `Err` is
/// returned; the caller then releases the session KV and drops the session.
#[allow(clippy::too_many_arguments)]
fn append_continuation_request(
    job: InferenceJob,
    session: &SessionState,
    tokenizer: &tokenizers::Tokenizer,
    config: &ModelConfig,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    capacity_tickets: &[u64],
    rt: &tokio::runtime::Runtime,
    export_logits_dir: Option<&str>,
) -> Result<ActiveRequest, String> {
    let eos_token = config.eos_token_id();

    // Tokenize the append segment.
    let encoding = match tokenizer.encode(job.prompt.as_str(), true) {
        Ok(encoding) => encoding,
        Err(e) => {
            let message = format!("encode failed: {e}");
            send_job_error(job, &message);
            return Err(message);
        }
    };
    let segment_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
    let m = segment_ids.len();

    // Fail closed when the segment plus its decode horizon exceeds the
    // continuation headroom the keep_kv prefill reserved.
    if !append_fits_capacity(session.continuation_capacity_remaining, m, job.max_tokens) {
        let message = format!(
            "append segment of {m} tokens with max_tokens {} exceeds session continuation capacity {}",
            job.max_tokens, session.continuation_capacity_remaining
        );
        send_job_error(job, &message);
        return Err(message);
    }

    // Frozen assignee schedule from the worker handshake tickets, identical
    // derivation to the experimental continuation E2E.
    let cont_schedule = match FrozenKvAssigneeSchedule::new(capacity_tickets, session.request_id, m)
    {
        Ok(schedule) => schedule,
        Err(message) => {
            send_job_error(job, &message);
            return Err(message);
        }
    };
    let starter_domain = match cont_schedule.assignee_for(m - 1, 0, 1) {
        Some(domain) => domain,
        None => {
            let message = "continuation schedule has no starter".to_string();
            send_job_error(job, &message);
            return Err(message);
        }
    };
    let position_ids = continuation_position_ids(session.global_seq_len, m);

    let continuation_logits = match stationary_continuation(
        session.request_id,
        &segment_ids,
        &position_ids,
        capacity_tickets,
        starter_domain,
        config.num_layers,
        worker_streams,
        rt,
    ) {
        Ok(logits) => logits,
        Err(e) => {
            let message = format!("stationary continuation failed: {e}");
            send_job_error(job, &message);
            return Err(message);
        }
    };

    let first_token = match sample_from_logits_vec(&continuation_logits, job.temperature, job.top_p)
    {
        Ok(t) => t,
        Err(e) => {
            let message = format!("sample_token failed: {e}");
            send_job_error(job, &message);
            return Err(message);
        }
    };

    println!(
        "[coordinator] stationary continuation done: request_id={} segment_tokens={} base_position={} starter_domain={} first_token={}",
        session.request_id, m, session.global_seq_len, starter_domain, first_token
    );

    // Optional route-B dump export into the same per-request directory the
    // session's prefill phase used; failures are logged, never fatal.
    if let Some(dir) = export_logits_dir {
        let out_dir = Path::new(dir).join(format!("request_{}", session.request_id));
        let mut continuation_offsets = vec![Vec::new(); worker_streams.len()];
        for offset in 0..m {
            let domain = cont_schedule.assignee_for(offset, 0, 1).unwrap();
            continuation_offsets[domain].push(offset);
        }
        let meta = serde_json::json!({
            "mode": "service",
            "device": "distributed-workers",
            "request_id": session.request_id,
            "append_request_id": job.request_id,
            "session_id": job.session_id,
            "domains": worker_streams.len(),
            "layers": config.num_layers,
            "tickets": capacity_tickets,
            "capacity_tickets": capacity_tickets,
            "starter_domain": starter_domain,
            "continuation_offsets_by_domain": &continuation_offsets,
            "continuation_base_position": session.global_seq_len,
            "continuation_tokens": m,
            "continuation_argmax": first_token,
        });
        if let Err(e) = export_logits_dump(
            &out_dir,
            &[("continuation_last_logits", &continuation_logits)],
            &meta,
        ) {
            eprintln!(
                "[coordinator] request {} continuation logits export failed: {e}",
                session.request_id
            );
        }
    }

    let token = first_token as u32;
    let finish_reason = if Some(token) == eos_token {
        Some("stop".to_string())
    } else {
        None
    };

    // The appended request continues decode under the session's request id:
    // the next fed decode token sits right after the continuation segment, and
    // the next self-driving starter is the continuation's final finisher.
    let next_finisher =
        continuation_final_finisher(starter_domain, config.num_layers, worker_streams.len())?;
    Ok(ActiveRequest {
        request_id: session.request_id,
        prompt: job.prompt,
        max_tokens: job.max_tokens,
        temperature: job.temperature,
        top_p: job.top_p,
        prompt_ids: segment_ids,
        prompt_tokens: m,
        chunk_boundaries: vec![0, m],
        generated_ids: vec![token],
        next_token: first_token,
        next_position: (session.global_seq_len + m) as i64,
        next_starter: next_finisher,
        finish_reason,
        execution: ExecutionMode::Ring,
        result_tx: job.tx,
        stream_tx: job.stream_tx,
    })
}

/// Deterministic decode batch for all active requests.
///
/// Orders by `request_id` so the vector is stable across iterations and
/// platforms. The coordinator builds this exactly once per iteration and
/// broadcasts the same vector verbatim to every worker — that is the FIFO
/// contract the multi-request Q-ring relies on, because `RingPacket` carries
/// no request identifier and workers must decode in the same per-layer order.
fn batch_request_tokens(scheduler: &BatchScheduler) -> Vec<(u64, i64)> {
    let mut request_tokens: Vec<(u64, i64)> = scheduler
        .active_requests()
        .values()
        .map(|req| (req.request_id, req.next_token))
        .collect();
    request_tokens.sort_unstable_by_key(|&(request_id, _)| request_id);
    request_tokens
}

/// Result of one decode iteration (004 FR-403).
///
/// `completed` are requests that hit EOS or `max_tokens`. `failed_cp1` are
/// CP=1 requests that failed individually (send/recv/worker error): they are
/// isolated from the rest of the batch, unlike ring failures which surface as
/// `Err` and fail every active request.
struct DecodeIterationOutcome {
    completed: Vec<u64>,
    failed_cp1: Vec<(u64, String)>,
}

/// 004 FR-404: decode context snapshotted for one active request before the
/// send-all / collect phases of one decode iteration.
struct DecodeSnapshot {
    request_id: u64,
    token: i64,
    position: i64,
    token_offset: usize,
    decode_horizon: usize,
    starter_domain: usize,
    execution: ExecutionMode,
}

/// Execute one decode iteration for all active requests in the scheduler,
/// driving each request through the mainline self-driving decode ring
/// (merged 2026-08-16). Every active ring request takes one StationaryDecode
/// step (single packet, N-1 hops per layer) with its frozen per-(token,layer)
/// assignee schedule; CP=1 active requests (004 FR-403) instead take one
/// StandaloneDecode step on their owning domain (no ring exchange). The
/// coordinator collects the finisher's logits and samples the next token per
/// request.
///
/// Returns the completed request IDs and the CP=1 requests that failed
/// individually.
#[allow(clippy::too_many_arguments)]
fn decode_iteration(
    scheduler: &mut BatchScheduler,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    capacity_tickets: &[u64],
    layers: usize,
    eos_token: Option<u32>,
    vocab_size: usize,
    rt: &tokio::runtime::Runtime,
) -> Result<DecodeIterationOutcome, String> {
    let domains = worker_streams.len();
    let mut request_ids: Vec<u64> = scheduler.active_request_ids();
    request_ids.sort_unstable();

    let mut completed = Vec::new();
    let mut failed_cp1: Vec<(u64, String)> = Vec::new();

    // Snapshot every active request's decode context before sending commands.
    let mut snapshots: Vec<DecodeSnapshot> = Vec::with_capacity(request_ids.len());
    for request_id in request_ids {
        let req = match scheduler.get_active_mut(request_id) {
            Some(r) => r,
            None => continue, // request may have already been removed
        };
        // generated_ids already contains the first sampled token, so the
        // 0-based decode step offset is len - 1 (0 for the first fed token).
        let token_offset = req.generated_ids.len().saturating_sub(1);
        snapshots.push(DecodeSnapshot {
            request_id,
            token: req.next_token,
            position: req.next_position,
            token_offset,
            decode_horizon: req.max_tokens,
            starter_domain: req.next_starter,
            execution: req.execution,
        });
    }

    // 004 FR-404: send-all phase. Every CP=1 request gets its
    // `StandaloneDecode` before any response is collected, so CP=1 requests
    // on different domains decode concurrently within one iteration. Send
    // failures are isolated to the failing request. Ring requests take their
    // StationaryDecode step in the collect loop below (single packet, N-1
    // hops per layer), so their command order is unchanged.
    let mut cp1_sent: Vec<bool> = vec![false; snapshots.len()];
    for (index, snapshot) in snapshots.iter().enumerate() {
        if let ExecutionMode::Cp1 { domain } = snapshot.execution {
            let domain = domain as usize;
            if domain >= domains {
                failed_cp1.push((
                    snapshot.request_id,
                    format!("owning domain {domain} out of range ({domains} domains)"),
                ));
                continue;
            }
            let cmd = WorkerCommand::StandaloneDecode {
                request_id: snapshot.request_id,
                token: snapshot.token,
            };
            if let Err(e) = send_command_quic(&mut worker_streams[domain].0, &cmd, rt.handle()) {
                failed_cp1.push((
                    snapshot.request_id,
                    format!("send StandaloneDecode failed: {e}"),
                ));
                continue;
            }
            cp1_sent[index] = true;
        }
    }

    // Collect phase: CP=1 responses on their owning domains and ring steps
    // in deterministic request_id order.
    for (index, snapshot) in snapshots.iter().enumerate() {
        let request_id = snapshot.request_id;
        let token = snapshot.token;
        let position = snapshot.position;
        let token_offset = snapshot.token_offset;
        let decode_horizon = snapshot.decode_horizon;
        let starter_domain = snapshot.starter_domain;
        let execution = snapshot.execution;

        let logits_vec = match execution {
            ExecutionMode::Cp1 { domain } => {
                if !cp1_sent[index] {
                    // The send already failed and is recorded in failed_cp1.
                    continue;
                }
                // Single-domain standalone decode: no ring exchange. Errors
                // are isolated to this request (S5).
                let domain = domain as usize;
                let resp = match recv_response_quic(&mut worker_streams[domain].1, rt.handle()) {
                    Ok(resp) => resp,
                    Err(e) => {
                        failed_cp1.push((
                            request_id,
                            format!("recv StandaloneDecodeDone failed: {e}"),
                        ));
                        continue;
                    }
                };
                match resp {
                    WorkerResponse::DecodeDone { logits_bytes, .. } => logits_bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect::<Vec<f32>>(),
                    WorkerResponse::Error { message, .. } => {
                        failed_cp1.push((
                            request_id,
                            format!("worker {domain} standalone decode error: {message}"),
                        ));
                        continue;
                    }
                    other => {
                        failed_cp1.push((
                            request_id,
                            format!("unexpected response from worker {domain}: {other:?}"),
                        ));
                        continue;
                    }
                }
            }
            ExecutionMode::Ring => stationary_decode(
                request_id,
                token,
                position,
                capacity_tickets,
                starter_domain,
                token_offset,
                decode_horizon,
                layers,
                worker_streams,
                rt,
            )?,
        };
        if logits_vec.len() != vocab_size {
            eprintln!(
                "[coordinator] request {request_id} logits size mismatch: expected {vocab_size}, got {}",
                logits_vec.len()
            );
            if matches!(execution, ExecutionMode::Cp1 { .. }) {
                failed_cp1.push((
                    request_id,
                    format!(
                        "logits size mismatch: expected {vocab_size}, got {}",
                        logits_vec.len()
                    ),
                ));
            }
            continue;
        }

        let req = match scheduler.get_active_mut(request_id) {
            Some(r) => r,
            None => continue,
        };
        let next_token = match sample_from_logits_vec(&logits_vec, req.temperature, req.top_p) {
            Ok(t) => t as u32,
            Err(e) => {
                eprintln!("[coordinator] request {request_id} sample_token failed: {e}");
                if matches!(execution, ExecutionMode::Cp1 { .. }) {
                    failed_cp1.push((request_id, format!("sample_token failed: {e}")));
                }
                continue;
            }
        };

        req.generated_ids.push(next_token);
        req.next_token = next_token as i64;
        req.next_position = position + 1;
        match execution {
            ExecutionMode::Ring => {
                // The next step starts at this step's final finisher
                // (producer rotation), matching the golden self-driving
                // decode reference.
                req.next_starter = continuation_final_finisher(starter_domain, layers, domains)?;
            }
            ExecutionMode::Cp1 { .. } => {
                // Standalone decode has no ring starter rotation.
                req.next_starter = 0;
            }
        }

        if Some(next_token) == eos_token {
            req.finish_reason = Some("stop".to_string());
            completed.push(request_id);
        } else if req.generated_ids.len() >= req.max_tokens {
            req.finish_reason = Some("length".to_string());
            completed.push(request_id);
        }
    }

    Ok(DecodeIterationOutcome {
        completed,
        failed_cp1,
    })
}

/// Legacy Q-ring decode iteration (pre-merge mainline decode): broadcasts one
/// DecodeBatch to every worker and adopts worker 0's logits. Kept as a
/// historical fallback only; the mainline serving loop uses the self-driving
/// ring (StationaryDecode) above.
#[allow(clippy::too_many_arguments)]
fn decode_iteration_legacy(
    scheduler: &mut BatchScheduler,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    eos_token: Option<u32>,
    vocab_size: usize,
    rt: &tokio::runtime::Runtime,
) -> Result<Vec<u64>, String> {
    let _num_domains = worker_streams.len();

    // Collect next tokens from all active requests, exactly once. The same
    // vector is broadcast verbatim to every worker (FIFO decode contract).
    let request_tokens = batch_request_tokens(scheduler);

    if request_tokens.is_empty() {
        return Ok(Vec::new());
    }

    // Send DecodeBatch to all workers
    for (send, _recv) in worker_streams.iter_mut() {
        let cmd = WorkerCommand::DecodeBatch {
            request_tokens: request_tokens.clone(),
        };
        send_command_quic(send, &cmd, rt.handle())
            .map_err(|e| format!("send DecodeBatch failed: {e}"))?;
    }

    // Receive DecodeBatchDone from worker 0 (it has the logits)
    let resp = recv_response_quic(&mut worker_streams[0].1, rt.handle())
        .map_err(|e| format!("recv DecodeBatchDone failed: {e}"))?;
    let request_logits = match resp {
        WorkerResponse::DecodeBatchDone { request_logits } => request_logits,
        WorkerResponse::Error { message, .. } => {
            return Err(format!("worker 0 decode batch error: {message}"));
        }
        _ => return Err(format!("unexpected response from worker 0: {resp:?}")),
    };

    // Drain responses from other workers (they participate in KV ring but logits come from worker 0)
    for (_send, recv) in worker_streams.iter_mut().skip(1) {
        let _ = recv_response_quic(recv, rt.handle());
    }

    // Sample next tokens and update states
    let mut completed = Vec::new();
    for (request_id, logits_bytes) in request_logits {
        let req = match scheduler.get_active_mut(request_id) {
            Some(r) => r,
            None => continue, // request may have already been removed
        };

        let logits_vec: Vec<f32> = logits_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if logits_vec.len() != vocab_size {
            eprintln!("[coordinator] request {request_id} logits size mismatch: expected {vocab_size}, got {}", logits_vec.len());
            continue;
        }
        let next_token = match sample_from_logits_vec(&logits_vec, req.temperature, req.top_p) {
            Ok(t) => t as u32,
            Err(e) => {
                eprintln!("[coordinator] request {request_id} sample_token failed: {e}");
                continue;
            }
        };

        req.generated_ids.push(next_token);
        req.next_token = next_token as i64;

        if Some(next_token) == eos_token {
            req.finish_reason = Some("stop".to_string());
            completed.push(request_id);
        } else if req.generated_ids.len() >= req.max_tokens {
            req.finish_reason = Some("length".to_string());
            completed.push(request_id);
        }
    }

    Ok(completed)
}

// ===== experimental route-B stationary continuation E2E (phase-2 node 2c) =====

/// Production legacy decode-ring KV growth rule (attention/ring.rs
/// `update_sharded` keep rule): position `p` is persisted only by domain
/// `p % domains`; every other domain drops it. Reserved-capacity planning and
/// tests share this single derivation.
fn legacy_decode_owner(position: i64, domains: usize) -> usize {
    (position as usize) % domains
}

/// Per-domain per-layer reserved capacities for the continuation E2E:
/// prefix split + this domain's owned legacy decode positions + this domain's
/// frozen continuation offsets (identical for every layer).
fn reserved_layer_capacities(
    prefix_splits: &[usize],
    decode_positions: &[i64],
    continuation_offsets: &[Vec<usize>],
    layers: usize,
    domains: usize,
) -> Vec<Vec<usize>> {
    (0..domains)
        .map(|domain| {
            let owned = decode_positions
                .iter()
                .filter(|&&p| legacy_decode_owner(p, domains) == domain)
                .count();
            let capacity = prefix_splits[domain] + owned + continuation_offsets[domain].len();
            vec![capacity; layers]
        })
        .collect()
}

/// Per-domain per-layer reserved KV capacities for a plain service prefill.
///
/// The request reserves its full decode horizon up front: the `prompt_len`
/// prefix split by `chunk_sizes` plus every decode position in
/// `[prompt_len, prompt_len + max_tokens)`, each owned by `position % domains`
/// (the same keep rule the ring decode applies at attention/ring.rs).
/// `continuation_headroom[d]` adds that many per-domain positions for later
/// session append segments (keep_kv requests); pass an empty slice for the
/// plain stateless path.
fn service_layer_capacities(
    chunk_sizes: &[usize],
    prompt_len: usize,
    max_tokens: usize,
    layers: usize,
    continuation_headroom: &[usize],
) -> Vec<Vec<usize>> {
    let domains = chunk_sizes.len();
    let decode_positions: Vec<i64> =
        (prompt_len as i64..(prompt_len + max_tokens) as i64).collect();
    let continuation_offsets: Vec<Vec<usize>> = if continuation_headroom.is_empty() {
        vec![Vec::new(); domains]
    } else {
        debug_assert_eq!(continuation_headroom.len(), domains);
        continuation_headroom
            .iter()
            .map(|&headroom| (0..headroom).collect())
            .collect()
    };
    reserved_layer_capacities(
        chunk_sizes,
        &decode_positions,
        &continuation_offsets,
        layers,
        domains,
    )
}

/// Per-domain per-layer reserved KV capacities for the mainline self-driving
/// decode route (merged 2026-08-16).
///
/// Decode growth KV is owned by the request's frozen decode schedule spanning
/// `max_tokens * layers` units: for decode step `t` at layer `l`, the owner
/// is `schedule.assignee_for(t, l, layers)`. Each domain reserves, per layer,
/// its prefix split plus the number of (token_offset, layer) pairs assigned to
/// it over the whole decode horizon (plus continuation headroom for keep_kv
/// sessions). This is the same derivation the golden decode reference uses
/// (per-(token,layer) assignees), so the worker's reserved positioned slab
/// exactly covers every decode step's growth.
fn service_layer_capacities_sd(
    capacity_tickets: &[u64],
    request_id: u64,
    chunk_sizes: &[usize],
    max_tokens: usize,
    layers: usize,
    continuation_headroom: &[usize],
) -> Result<Vec<Vec<usize>>, String> {
    let domains = chunk_sizes.len();
    if capacity_tickets.len() != domains {
        return Err(format!(
            "SD decode reservation tickets/domains mismatch: {} vs {}",
            capacity_tickets.len(),
            domains
        ));
    }
    let schedule =
        FrozenKvAssigneeSchedule::new(capacity_tickets, request_id, max_tokens * layers)?;
    Ok((0..domains)
        .map(|domain| {
            (0..layers)
                .map(|layer_idx| {
                    let owned = (0..max_tokens)
                        .filter(|&token_offset| {
                            schedule.assignee_for(token_offset, layer_idx, layers) == Some(domain)
                        })
                        .count();
                    let headroom = continuation_headroom.get(domain).copied().unwrap_or(0);
                    chunk_sizes[domain] + owned + headroom
                })
                .collect()
        })
        .collect())
}

/// Conservative per-domain continuation headroom (in KV positions) reserved
/// by a keep_kv prefill: for any append segment of `m <= budget` tokens, the
/// frozen assignee schedule places at most `floor(budget * tickets_d / W) + 1`
/// offsets on domain d, so this over-reserves by at most one position per
/// domain. The tickets are the worker handshake capacity values, matching the
/// schedule derivation the append path uses.
fn session_continuation_headroom(capacity_tickets: &[u64], budget: usize) -> Vec<usize> {
    let total: u128 = capacity_tickets.iter().map(|&t| t as u128).sum();
    if total == 0 || budget == 0 {
        return vec![0; capacity_tickets.len()];
    }
    capacity_tickets
        .iter()
        .map(|&tickets| ((budget as u128 * tickets as u128) / total) as usize + 1)
        .collect()
}

/// Global position ids of an append segment: it continues right after the
/// session's occupied KV positions (`global_seq_len .. global_seq_len + m`).
fn continuation_position_ids(global_seq_len: usize, segment_len: usize) -> Vec<i64> {
    (global_seq_len as i64..(global_seq_len + segment_len) as i64).collect()
}

/// An append fits the session's remaining continuation capacity when the
/// segment plus its decode horizon (`max_tokens - 1` fed tokens) stays within
/// the positions the keep_kv prefill reserved.
fn append_fits_capacity(remaining: usize, segment_len: usize, max_tokens: usize) -> bool {
    segment_len >= 1 && segment_len + max_tokens.saturating_sub(1) <= remaining
}

/// Live continuation session in the HTTP service loop: a completed keep_kv
/// request whose KV is still resident on the workers under `request_id`.
#[derive(Clone, Copy, Debug)]
struct SessionState {
    /// Worker-side request id the frozen KV is registered under.
    request_id: u64,
    /// KV positions occupied on the workers (prompt/segments + fed decode
    /// tokens; the last sampled token is returned but never fed back).
    global_seq_len: usize,
    /// Last sampled token of the most recent phase.
    last_token: i64,
    /// Remaining continuation positions the reservation still covers.
    continuation_capacity_remaining: usize,
}

/// Register a session after a keep_kv phase-1 request completes, or advance
/// it after a keep_kv append completes. `consumed` is the completed phase's
/// prompt/segment tokens plus its fed decode tokens
/// (`prompt_tokens + generated_ids.len() - 1`).
fn session_register_or_advance(
    sessions: &mut HashMap<String, SessionState>,
    session_id: &str,
    request_id: u64,
    consumed: usize,
    last_token: i64,
    continuation_budget: usize,
) {
    match sessions.get_mut(session_id) {
        Some(session) => {
            session.global_seq_len += consumed;
            session.last_token = last_token;
            session.continuation_capacity_remaining = session
                .continuation_capacity_remaining
                .saturating_sub(consumed);
        }
        None => {
            sessions.insert(
                session_id.to_string(),
                SessionState {
                    request_id,
                    global_seq_len: consumed,
                    last_token,
                    continuation_capacity_remaining: continuation_budget,
                },
            );
        }
    }
}

/// Drop the session backed by `request_id` (append finished without keep_kv,
/// or the append failed). Returns true if a session was removed.
fn session_remove_by_request(
    sessions: &mut HashMap<String, SessionState>,
    request_id: u64,
) -> bool {
    let session_id = sessions
        .iter()
        .find(|(_, session)| session.request_id == request_id)
        .map(|(id, _)| id.clone());
    match session_id {
        Some(id) => sessions.remove(&id).is_some(),
        None => false,
    }
}

/// Final finisher of a stationary continuation ring run: the finisher of the
/// last layer (starter rotated `layers` times by `domains - 1`).
fn continuation_final_finisher(
    starter: usize,
    layers: usize,
    domains: usize,
) -> Result<usize, String> {
    let starters = stationary_layer_starters(starter, layers, domains)?;
    let last_starter = *starters.last().expect("non-empty starters");
    Ok((last_starter + domains - 1) % domains)
}

/// Broadcast one StationaryContinuation command and collect the finisher's
/// logits; every non-finisher worker must acknowledge with `None`.
#[allow(clippy::too_many_arguments)]
fn stationary_continuation(
    request_id: u64,
    tokens: &[i64],
    position_ids: &[i64],
    capacity_tickets: &[u64],
    starter_domain: usize,
    layers: usize,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    rt: &tokio::runtime::Runtime,
) -> Result<Vec<f32>, String> {
    let domains = worker_streams.len();
    validate_stationary_continuation(
        domains,
        tokens,
        position_ids,
        capacity_tickets,
        starter_domain,
    )?;
    let cmd = WorkerCommand::StationaryContinuation {
        request_id,
        tokens: tokens.to_vec(),
        position_ids: position_ids.to_vec(),
        capacity_tickets: capacity_tickets.to_vec(),
        starter_domain,
    };
    for (send, _recv) in worker_streams.iter_mut() {
        send_command_quic(send, &cmd, rt.handle())
            .map_err(|e| format!("send StationaryContinuation failed: {e}"))?;
    }
    let finisher = continuation_final_finisher(starter_domain, layers, domains)?;
    let mut logits = None;
    for (domain, (_send, recv)) in worker_streams.iter_mut().enumerate() {
        let resp = recv_response_quic(recv, rt.handle())
            .map_err(|e| format!("recv StationaryContinuationDone failed: {e}"))?;
        match resp {
            WorkerResponse::StationaryContinuationDone { logits_bytes, .. } => {
                if domain == finisher {
                    let bytes = logits_bytes.ok_or_else(|| {
                        format!("finisher domain {domain} returned no continuation logits")
                    })?;
                    logits = Some(
                        bytes
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect::<Vec<f32>>(),
                    );
                } else if logits_bytes.is_some() {
                    return Err(format!(
                        "non-finisher domain {domain} returned continuation logits"
                    ));
                }
            }
            WorkerResponse::Error { message, .. } => {
                return Err(format!(
                    "worker {domain} stationary continuation error: {message}"
                ));
            }
            _ => {
                return Err(format!(
                    "unexpected response from worker {domain}: {resp:?}"
                ));
            }
        }
    }
    logits.ok_or_else(|| "finisher continuation logits missing".to_string())
}

/// Broadcast one StationaryDecode command and collect the finisher's logits;
/// every non-finisher worker must acknowledge with `None`. This is the
/// mainline per-token self-driving decode driver (merged 2026-08-16).
#[allow(clippy::too_many_arguments)]
fn stationary_decode(
    request_id: u64,
    token: i64,
    position: i64,
    capacity_tickets: &[u64],
    starter_domain: usize,
    token_offset: usize,
    decode_horizon: usize,
    layers: usize,
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    rt: &tokio::runtime::Runtime,
) -> Result<Vec<f32>, String> {
    let domains = worker_streams.len();
    crate::distributed::protocol::validate_stationary_decode(
        domains,
        capacity_tickets,
        starter_domain,
        token_offset,
        decode_horizon,
    )?;
    let cmd = WorkerCommand::StationaryDecode {
        request_id,
        token,
        position,
        capacity_tickets: capacity_tickets.to_vec(),
        starter_domain,
        token_offset,
        decode_horizon,
    };
    for (send, _recv) in worker_streams.iter_mut() {
        send_command_quic(send, &cmd, rt.handle())
            .map_err(|e| format!("send StationaryDecode failed: {e}"))?;
    }
    let finisher = continuation_final_finisher(starter_domain, layers, domains)?;
    let mut logits = None;
    for (domain, (_send, recv)) in worker_streams.iter_mut().enumerate() {
        let resp = recv_response_quic(recv, rt.handle())
            .map_err(|e| format!("recv StationaryDecodeDone failed: {e}"))?;
        match resp {
            WorkerResponse::StationaryContinuationDone { logits_bytes, .. } => {
                if domain == finisher {
                    let bytes = logits_bytes.ok_or_else(|| {
                        format!("finisher domain {domain} returned no decode logits")
                    })?;
                    logits = Some(
                        bytes
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect::<Vec<f32>>(),
                    );
                } else if logits_bytes.is_some() {
                    return Err(format!(
                        "non-finisher domain {domain} returned decode logits"
                    ));
                }
            }
            WorkerResponse::Error { message, .. } => {
                return Err(format!(
                    "worker {domain} stationary decode error: {message}"
                ));
            }
            _ => {
                return Err(format!(
                    "unexpected response from worker {domain}: {resp:?}"
                ));
            }
        }
    }
    logits.ok_or_else(|| "finisher decode logits missing".to_string())
}

/// experimental (route-B 2c, test-only) E2E: reserved prefill -> one legacy
/// decode step -> one injected StationaryContinuation -> remaining legacy
/// decode steps. Reproduces the route_b_cross_node_smoke golden scenario when
/// invoked with --prompt-token-ids 151644,9707,0,16 --chunk-sizes 1,3
/// --continuation-segment 11,13,17,19 --continuation-request-id 75. A local
/// production-path golden can also pass --continuation-capacity-tickets with
/// the remote workers' handshake values to reproduce the same frozen schedule.
#[allow(clippy::too_many_arguments)]
fn run_continuation_e2e(
    request_id: u64,
    prompt_ids: &[i64],
    continuation_tokens: &[i64],
    max_tokens: usize,
    chunk_sizes_override: &Option<Vec<usize>>,
    config: &ModelConfig,
    capacity_tickets: &[u64],
    worker_capacity_mb: &[u64],
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    rt: &tokio::runtime::Runtime,
    export_logits_dir: Option<&str>,
) -> Result<(), String> {
    let domains = worker_streams.len();
    let layers = config.num_layers;
    let prompt_len = prompt_ids.len();
    let m = continuation_tokens.len();
    if max_tokens < 2 {
        return Err("continuation E2E needs --max-tokens >= 2".to_string());
    }

    let chunk_sizes: Vec<usize> = if let Some(ref sizes) = chunk_sizes_override {
        if sizes.len() != domains || sizes.iter().sum::<usize>() != prompt_len {
            return Err(format!(
                "--chunk-sizes {sizes:?} must match domains {domains} and prompt length {prompt_len}"
            ));
        }
        sizes.clone()
    } else {
        let chunk_size = prompt_len.div_ceil(domains).max(1);
        let mut chunks = Vec::with_capacity(domains);
        let mut offset = 0usize;
        for i in 0..domains {
            let end = if i == domains - 1 {
                prompt_len
            } else {
                (offset + chunk_size).min(prompt_len)
            };
            chunks.push(end - offset);
            offset = end;
        }
        chunks
    };
    if chunk_sizes.contains(&0) {
        return Err("continuation E2E requires a non-zero chunk per domain".to_string());
    }
    let domain_inputs =
        apply_ring_strategy(prompt_ids, &chunk_sizes, RingSchedulingStrategy::Vanilla);

    // Tickets only select the frozen assignment. They may be overridden to
    // reproduce an experiment and are intentionally separate from budgets.
    let capacity_tickets = capacity_tickets.to_vec();
    let cont_schedule = FrozenKvAssigneeSchedule::new(&capacity_tickets, request_id, m)?;
    let mut continuation_offsets = vec![Vec::new(); domains];
    for offset in 0..m {
        let domain = cont_schedule.assignee_for(offset, 0, 1).unwrap();
        continuation_offsets[domain].push(offset);
    }
    let starter_domain = cont_schedule.assignee_for(m - 1, 0, 1).unwrap();

    // Legacy decode growth positions: step 0 sits at prompt_len; the
    // post-continuation steps resume after the continuation segment.
    let mut decode_positions = vec![prompt_len as i64];
    for step in 0..(max_tokens - 2) {
        decode_positions.push((prompt_len + 1 + m + step) as i64);
    }
    let capacities = reserved_layer_capacities(
        &chunk_sizes,
        &decode_positions,
        &continuation_offsets,
        layers,
        domains,
    );
    let budget_bytes = capacity_mb_to_bytes(worker_capacity_mb)
        .map_err(|error| format!("continuation KV byte admission failed: {error}"))?;
    let admission = admit_reserved_kv_bytes(
        &capacities,
        &budget_bytes,
        config.num_kv_heads(),
        config.head_dim(),
        config.kv_element_size_bytes(),
    )
    .map_err(|error| format!("continuation KV byte admission failed: {error}"))?;
    println!(
        "[coordinator] experimental continuation E2E: tickets={capacity_tickets:?} splits={chunk_sizes:?} starter={starter_domain} offsets={continuation_offsets:?} capacities={capacities:?}"
    );
    println!(
        "[coordinator] continuation KV byte admission: required={:?} budget={budget_bytes:?} bytes_per_token_per_layer={} status=accepted",
        admission.required_bytes_per_domain, admission.bytes_per_token_per_layer
    );

    // Prefill with per-domain reservations.
    for (domain_id, (send, _recv)) in worker_streams.iter_mut().enumerate() {
        let (chunk, position_ids, seq_offset) = &domain_inputs[domain_id];
        let cmd = WorkerCommand::Prefill {
            request_id,
            chunk: chunk.clone(),
            seq_offset: *seq_offset,
            position_ids: Some(position_ids.clone()),
            layer_kv_capacities: Some(capacities[domain_id].clone()),
        };
        send_command_quic(send, &cmd, rt.handle())
            .map_err(|e| format!("send Prefill failed: {e}"))?;
    }
    let mut max_global_seq_len = 0usize;
    let mut last_logits_bytes: Vec<u8> = Vec::new();
    for (domain_id, (_send, recv)) in worker_streams.iter_mut().enumerate() {
        let resp = recv_response_quic(recv, rt.handle())
            .map_err(|e| format!("recv PrefillDone failed: {e}"))?;
        match resp {
            WorkerResponse::PrefillDone {
                last_logits_bytes: bytes,
                global_seq_len,
                ..
            } => {
                if global_seq_len > max_global_seq_len {
                    max_global_seq_len = global_seq_len;
                    last_logits_bytes = bytes;
                }
            }
            WorkerResponse::Error { message, .. } => {
                return Err(format!("worker {domain_id} prefill error: {message}"));
            }
            _ => {
                return Err(format!(
                    "unexpected response from worker {domain_id}: {resp:?}"
                ))
            }
        }
    }
    for (send, _recv) in worker_streams.iter_mut() {
        let cmd = WorkerCommand::SyncGlobalSeqLen {
            request_id,
            len: max_global_seq_len,
        };
        let _ = send_command_quic(send, &cmd, rt.handle());
    }

    let prefill_logits: Vec<f32> = last_logits_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut next_token = sample_from_logits_vec(&prefill_logits, 0.0, 1.0)?;
    let decode_token = next_token;
    let mut generated_ids: Vec<i64> = vec![next_token];

    // One legacy decode step (decode-ring growth rule: position p persists on
    // domain p % domains).
    for (send, _recv) in worker_streams.iter_mut() {
        let cmd = WorkerCommand::Decode {
            request_id,
            token: next_token,
        };
        let _ = send_command_quic(send, &cmd, rt.handle());
    }
    let decode_response = recv_response_quic(&mut worker_streams[0].1, rt.handle())
        .map_err(|e| format!("recv DecodeDone failed: {e}"))?;
    let decode_logits = match decode_response {
        WorkerResponse::DecodeDone { logits_bytes, .. } => logits_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect::<Vec<f32>>(),
        WorkerResponse::Error { message, .. } => {
            return Err(format!("worker 0 decode error: {message}"));
        }
        response => {
            return Err(format!("unexpected response from worker 0: {response:?}"));
        }
    };
    let (decode_argmax, _) = decode_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((0, &0.0));
    for (_send, recv) in worker_streams.iter_mut().skip(1) {
        let _ = recv_response_quic(recv, rt.handle());
    }

    // Injected stationary continuation.
    let continuation_positions: Vec<i64> =
        (prompt_len as i64 + 1..prompt_len as i64 + 1 + m as i64).collect();
    let continuation_logits = stationary_continuation(
        request_id,
        continuation_tokens,
        &continuation_positions,
        &capacity_tickets,
        starter_domain,
        layers,
        worker_streams,
        rt,
    )?;
    let (continuation_argmax, _) = continuation_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((0, &0.0));
    next_token = sample_from_logits_vec(&continuation_logits, 0.0, 1.0)?;
    generated_ids.push(next_token);
    println!(
        "[coordinator] experimental stationary continuation: decode_token={decode_token} continuation_argmax={continuation_argmax} sampled_next={next_token}"
    );

    // Remaining legacy decode steps.
    for _ in 0..(max_tokens - 2) {
        for (send, _recv) in worker_streams.iter_mut() {
            let cmd = WorkerCommand::Decode {
                request_id,
                token: next_token,
            };
            let _ = send_command_quic(send, &cmd, rt.handle());
        }
        let resp = recv_response_quic(&mut worker_streams[0].1, rt.handle())
            .map_err(|e| format!("recv DecodeDone failed: {e}"))?;
        let logits_bytes = match resp {
            WorkerResponse::DecodeDone { logits_bytes, .. } => logits_bytes,
            WorkerResponse::Error { message, .. } => {
                return Err(format!("worker 0 decode error: {message}"));
            }
            _ => return Err(format!("unexpected response from worker 0: {resp:?}")),
        };
        for (_send, recv) in worker_streams.iter_mut().skip(1) {
            let _ = recv_response_quic(recv, rt.handle());
        }
        let logits_vec: Vec<f32> = logits_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        next_token = sample_from_logits_vec(&logits_vec, 0.0, 1.0)?;
        generated_ids.push(next_token);
    }

    for (send, _recv) in worker_streams.iter_mut() {
        let cmd = WorkerCommand::ReleaseRequest { request_id };
        let _ = send_command_quic(send, &cmd, rt.handle());
    }
    if let Some(dir) = export_logits_dir {
        let out_dir = Path::new(dir);
        let meta = serde_json::json!({
            "mode": "production-quic",
            "device": "distributed-workers",
            "request_id": request_id,
            "domains": domains,
            "layers": layers,
            "tickets": capacity_tickets,
            "capacity_tickets": capacity_tickets,
            "prefix_splits": chunk_sizes,
            "starter_domain": starter_domain,
            "continuation_offsets_by_domain": &continuation_offsets,
            "layer_kv_capacities": &capacities,
            "decode_token": decode_token,
            "prefill_argmax": decode_token,
            "decode_argmax": decode_argmax,
            "continuation_argmax": continuation_argmax,
            "generated_ids": &generated_ids,
        });
        export_logits_dump(
            out_dir,
            &[
                ("prefill_last_logits", &prefill_logits),
                ("decode_logits", &decode_logits),
                ("continuation_last_logits", &continuation_logits),
            ],
            &meta,
        )?;
        println!(
            "[coordinator] exported experimental continuation logits to {}",
            out_dir.display()
        );
    }
    println!("[coordinator] experimental continuation E2E generated ids: {generated_ids:?}");
    Ok(())
}

/// Coordinator 主入口。
pub fn run() {
    let _ = rustls::crypto::ring::default_provider().install_default();

    let args = parse_args();
    println!(
        "[coordinator] starting, num_domains={}, workers={:?}, listen={}",
        args.num_domains, args.worker_addrs, args.listen_addr
    );
    // 003 FR-304: resolve the pending-queue scheduling policy once at startup.
    // The boxed policy stays alive for the HTTP scheduling loop; printing the
    // resolved name up front makes experiment logs self-describing.
    let scheduling_policy: Box<dyn crate::distributed::policy::SchedulingPolicy> =
        crate::distributed::policy::policy_from_name(&args.scheduling_policy)
            .unwrap_or_else(|e| panic!("invalid --scheduling-policy: {e}"));
    println!(
        "[coordinator] scheduling policy: {}",
        scheduling_policy.name()
    );
    println!(
        "[coordinator] dispatch mode: {}",
        args.dispatch_mode.as_str()
    );

    // Load tokenizer and config
    let config_path = Path::new(&args.model_dir).join("config.json");
    let config = ModelConfig::from_file(&config_path).expect("load config failed");
    let tokenizer_path = Path::new(&args.model_dir).join("tokenizer.json");
    let tokenizer =
        tokenizers::Tokenizer::from_file(&tokenizer_path).expect("load tokenizer failed");

    // Determine serving mode
    let has_cli_prompts =
        args.prompts_file.is_some() || args.prompt_file.is_some() || !args.prompt.is_empty();

    let cli_prompts: Vec<String> = if let Some(ref path) = args.prompts_file {
        let content = std::fs::read_to_string(path).expect("read prompts-file failed");
        content
            .lines()
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
            .collect()
    } else if let Some(ref path) = args.prompt_file {
        vec![std::fs::read_to_string(path).expect("read prompt-file failed")]
    } else {
        vec![args.prompt.clone()]
    };

    // Create QUIC endpoint and wait for workers
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime failed");
    let listen_addr: SocketAddr = args.listen_addr.parse().expect("invalid listen_addr");

    let endpoint = rt
        .block_on(async { crate::distributed::transport::quic::create_endpoint(listen_addr) })
        .expect("create_endpoint failed");
    println!(
        "[coordinator] QUIC endpoint listening on {}",
        args.listen_addr
    );

    let mut worker_handshakes: Vec<(u64, quinn::SendStream, quinn::RecvStream)> =
        Vec::with_capacity(args.num_domains);
    // 003 FR-301: workers speak handshake v2 (capability report) or legacy v1;
    // both normalize into WorkerCapabilities and feed the single registry.
    let mut worker_capabilities: Vec<crate::distributed::registry::WorkerCapabilities> =
        Vec::with_capacity(args.num_domains);
    for i in 0..args.num_domains {
        let (send, mut recv) = rt
            .block_on(async {
                let incoming = match tokio::time::timeout(
                    std::time::Duration::from_secs(
                        crate::distributed::protocol::default_quic_timeout_secs(),
                    ),
                    endpoint.accept(),
                )
                .await
                {
                    Ok(Some(incoming)) => incoming,
                    Ok(None) => return Err("endpoint closed".to_string()),
                    Err(_) => return Err("accept timeout after 600s".to_string()),
                };
                let conn = incoming
                    .await
                    .map_err(|e| format!("connection failed: {e}"))?;
                println!("[coordinator] worker connection established (accept order {i})");
                let (send, recv) = conn
                    .accept_bi()
                    .await
                    .map_err(|e| format!("accept_bi failed: {e}"))?;
                Ok::<_, String>((send, recv))
            })
            .unwrap_or_else(|e| panic!("accept worker {i} failed: {e}"));

        let payload = crate::distributed::protocol::read_handshake_quic_payload(
            &mut recv,
            rt.handle(),
        )
        .expect("handshake read failed");
        let caps = payload.into_capabilities();
        println!(
            "[coordinator] worker {} connected (accept order {i}), capacity={} MB, backend={}, link={}",
            caps.domain_id,
            caps.capacity_mb,
            caps.backend.as_str(),
            caps.link_hint.as_str()
        );
        worker_handshakes.push((caps.domain_id, send, recv));
        worker_capabilities.push(caps);
    }
    // The registry is the single source of worker capacity (sorted, dedup-checked,
    // empty-rejected). Never fall back to per-handshake bookkeeping downstream.
    let registry = WorkerRegistry::from_capabilities(worker_capabilities)
        .unwrap_or_else(|e| panic!("invalid worker registry: {e}"));
    println!("[coordinator] worker registry: {}", registry.summary_line());
    // Subtract the per-domain activation reserve at the single source so that
    // EVERY downstream accounting path (KV admission ledger, capacity-aware
    // sharding, continuation tickets) sees reserve-adjusted capacities.
    // Rationale: admission books KV bytes only, but prefill needs transient
    // activation workspace — without the reserve, accepted load OOMs the
    // worker before the KV budget is reached (phase3-10 wall-scan evidence:
    // pearl OOM at mc=16 with 30k prompts despite all 60 requests admitted).
    let worker_capacities: Vec<u64> = registry.effective_capacities_mb(args.activation_reserve_mb);
    println!(
        "[coordinator] worker capacities after {} MiB activation reserve: {:?} MiB",
        args.activation_reserve_mb, worker_capacities
    );
    // Order worker streams by domain_id (same order as the registry).
    let mut streams_by_domain: HashMap<u64, (quinn::SendStream, quinn::RecvStream)> =
        worker_handshakes
            .into_iter()
            .map(|(domain_id, send, recv)| (domain_id, (send, recv)))
            .collect();
    let worker_streams: Vec<(quinn::SendStream, quinn::RecvStream)> = registry
        .domains()
        .into_iter()
        .map(|domain_id| {
            streams_by_domain
                .remove(&domain_id)
                .unwrap_or_else(|| panic!("missing stream for registered domain {domain_id}"))
        })
        .collect();

    // Wrap worker_streams in Arc<Mutex> for shared access between concurrent requests.
    let worker_streams = Arc::new(std::sync::Mutex::new(worker_streams));

    // S3b: NIXL metadata side-channel exchange over the control plane, then exit.
    if args.nixl_exchange {
        let result = {
            let mut guard = worker_streams.lock().unwrap_or_else(|e| e.into_inner());
            exchange_nixl_metadata(&mut guard, &rt)
        };
        let mut worker_streams = match Arc::try_unwrap(worker_streams) {
            Ok(mutex) => mutex.into_inner().unwrap_or_else(|e| e.into_inner()),
            Err(_) => {
                eprintln!("[coordinator] warning: worker_streams still shared, cannot shutdown");
                return;
            }
        };
        shutdown_workers(&mut worker_streams, &endpoint, &rt);
        match result {
            Ok(()) => {
                println!("[coordinator] NIXL metadata exchange done");
                return;
            }
            Err(e) => {
                eprintln!("[coordinator] NIXL metadata exchange failed: {e}");
                std::process::exit(1);
            }
        }
    }

    // experimental (route-B 2c, test-only): stationary continuation E2E entry.
    // Default off — without --continuation-segment the behavior is unchanged.
    if let Some(ref segment) = args.continuation_segment {
        if args.ring_strategy != RingSchedulingStrategy::Vanilla {
            eprintln!("[coordinator] --continuation-segment requires the vanilla ring strategy");
            std::process::exit(1);
        }
        let prompt_ids: Vec<i64> = if let Some(ref ids) = args.prompt_token_ids {
            ids.clone()
        } else {
            tokenizer
                .encode(args.prompt.as_str(), true)
                .expect("encode failed")
                .get_ids()
                .iter()
                .map(|&id| id as i64)
                .collect()
        };
        let result = {
            let mut guard = worker_streams.lock().unwrap_or_else(|e| e.into_inner());
            let capacity_tickets = args
                .continuation_capacity_tickets
                .as_deref()
                .unwrap_or(&worker_capacities);
            run_continuation_e2e(
                args.continuation_request_id,
                &prompt_ids,
                segment,
                args.max_tokens,
                &args.chunk_sizes,
                &config,
                capacity_tickets,
                &worker_capacities,
                &mut guard,
                &rt,
                args.export_logits_dir.as_deref(),
            )
        };
        let mut worker_streams = match Arc::try_unwrap(worker_streams) {
            Ok(mutex) => mutex.into_inner().unwrap_or_else(|e| e.into_inner()),
            Err(_) => {
                eprintln!(
                    "[coordinator] warning: worker_streams still shared, cannot shutdown cleanly"
                );
                return;
            }
        };
        shutdown_workers(&mut worker_streams, &endpoint, &rt);
        match result {
            Ok(()) => {
                println!("[coordinator] experimental continuation E2E done");
                return;
            }
            Err(e) => {
                eprintln!("[coordinator] experimental continuation E2E failed: {e}");
                std::process::exit(1);
            }
        }
    }

    if has_cli_prompts && !cli_prompts.is_empty() {
        // Batch mode: process CLI prompts then exit (serial, no concurrency needed)
        println!("[coordinator] loaded {} prompt(s)", cli_prompts.len());
        for (req_idx, prompt_text) in cli_prompts.iter().enumerate() {
            let request_id = (req_idx + 1) as u64;
            println!(
                "\n[coordinator] === Request {} / {} ===",
                request_id,
                cli_prompts.len()
            );
            let mut guard = worker_streams.lock().unwrap_or_else(|e| e.into_inner());
            match process_single_request(
                request_id,
                prompt_text,
                args.max_tokens,
                args.temperature,
                args.top_p,
                &tokenizer,
                &config,
                &mut guard,
                &args.chunk_sizes,
                args.capacity_aware,
                &worker_capacities,
                &rt,
                args.export_logits_dir.as_deref(),
                args.ring_strategy,
            ) {
                Ok(result) => {
                    println!("[coordinator] generated: {}", result.text);
                }
                Err(e) => {
                    eprintln!("[coordinator] request {request_id} failed: {e}");
                }
            }
        }
        println!("\n[coordinator] all requests done, shutting down workers");
        let mut worker_streams = match Arc::try_unwrap(worker_streams) {
            Ok(mutex) => mutex.into_inner().unwrap_or_else(|e| e.into_inner()),
            Err(_) => {
                eprintln!(
                    "[coordinator] warning: worker_streams still shared, cannot shutdown cleanly"
                );
                return;
            }
        };
        shutdown_workers(&mut worker_streams, &endpoint, &rt);
        return;
    }

    // HTTP API mode
    let (job_tx, mut job_rx) = tokio::sync::mpsc::unbounded_channel::<InferenceJob>();

    let queued_counter = Arc::new(AtomicU64::new(0));
    let active_counter = Arc::new(AtomicU64::new(0));
    // 003 FR-303: request-pool / group-lifecycle counters shared with /metrics.
    let rejected_counter = Arc::new(AtomicU64::new(0));
    let groups_formed_counter = Arc::new(AtomicU64::new(0));
    let groups_released_counter = Arc::new(AtomicU64::new(0));
    let groups_rejected_counter = Arc::new(AtomicU64::new(0));

    let api_state = ApiState {
        job_tx,
        request_counter: Arc::new(AtomicU64::new(0)),
        completed_counter: Arc::new(AtomicU64::new(0)),
        failed_counter: Arc::new(AtomicU64::new(0)),
        workers_connected: Arc::new(AtomicU64::new(args.num_domains as u64)),
        num_domains: args.num_domains,
        model_name: "qwen2-0.5b".to_string(), // TODO: derive from config
        queued_counter: queued_counter.clone(),
        active_counter: active_counter.clone(),
        rejected_counter: rejected_counter.clone(),
        groups_formed_counter: groups_formed_counter.clone(),
        groups_released_counter: groups_released_counter.clone(),
        groups_rejected_counter: groups_rejected_counter.clone(),
        workers: Arc::new(registry.workers().to_vec()),
        activation_reserve_mb: args.activation_reserve_mb,
    };

    let http_addr = args.http_addr.clone();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().expect("http tokio runtime failed");
        rt.block_on(async {
            let app = build_router(api_state);
            let listener = match tokio::net::TcpListener::bind(&http_addr).await {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("[coordinator] failed to bind HTTP server on {http_addr}: {e}");
                    return;
                }
            };
            println!("[coordinator] HTTP API listening on {http_addr}");
            if let Err(e) = axum::serve(listener, app).await {
                eprintln!("[coordinator] HTTP server error: {e}");
            }
        });
    });

    let max_batch_size = args.max_batch_size;
    let mut scheduler = BatchScheduler::new(max_batch_size);
    println!("[coordinator] entering HTTP iterative scheduling mode (max_batch_size={max_batch_size}). Press Ctrl+C to exit.");

    // Active-request KV byte ledger for the whole HTTP service lifetime
    // (003 FR-302): budget = raw worker capacity minus the per-domain
    // activation workspace reserve; evaluate_demand checks active + total_kv
    // + workspace against raw capacity. `worker_capacities` stays
    // reserve-adjusted for sharding and frozen-schedule tickets.
    let raw_capacity_mb: Vec<u64> = registry.capacities_mb();
    let kv_budgets = kv_budgets_bytes(&raw_capacity_mb, args.activation_reserve_mb)
        .expect("raw worker capacities must be convertible to byte budgets");
    let mut kv_ledger = ActiveKvReservation::new(kv_budgets);

    // 6c.0 observability: optional per-request JSONL trace sink. Disabled when
    // --trace-jsonl is absent; enabled it never changes the inference result.
    let mut trace_sink = TraceSink::new(
        args.trace_jsonl.clone(),
        config.num_layers,
        args.num_domains,
    );

    // 003 FR-303: request-group lifecycle registry. v1 groups always span the
    // registered domains (`cp_degree = num_domains`, or 1 for single-domain).
    let group_domains: Vec<u64> = registry.domains();
    let cp_degree = args.num_domains.max(1);
    let mut groups = GroupRegistry::new(trace_sink.elapsed_ms());

    // Continuation session registry (route-B service path): session_id ->
    // state of a completed keep_kv request whose KV stays resident on the
    // workers. `session_bindings` maps a live worker-side request_id to its
    // session_id while the request is in flight, so the completion path knows
    // whether to release the KV or keep it for the session.
    let mut sessions: HashMap<String, SessionState> = HashMap::new();
    let mut session_bindings: HashMap<u64, String> = HashMap::new();

    // Iterative scheduling loop: each iteration may prefill new requests and/or
    // decode all active requests.  This replaces the request-level spawn_blocking
    // model with an iteration-level scheduler.
    let eos_token = config.eos_token_id();
    let vocab_size = config.vocab_size as usize;

    loop {
        // Phase 1: Receive new jobs (non-blocking)
        let mut channel_closed = false;
        loop {
            match job_rx.try_recv() {
                Ok(job) => {
                    queued_counter.fetch_sub(1, Ordering::SeqCst);
                    let now_ms = trace_sink.elapsed_ms();
                    enqueue_job_with_probe(
                        job,
                        &mut scheduler,
                        &mut groups,
                        &mut trace_sink,
                        &tokenizer,
                        &config,
                        &worker_capacities,
                        &raw_capacity_mb,
                        args.activation_reserve_mb,
                        &args.chunk_sizes,
                        args.capacity_aware,
                        args.session_continuation_tokens,
                        args.num_domains,
                        args.dispatch_mode,
                        &rejected_counter,
                        &groups_rejected_counter,
                        now_ms,
                    );
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                    channel_closed = true;
                    break;
                }
            }
        }

        // Phase 2: Execute one scheduling iteration
        {
            let mut guard = worker_streams.lock().unwrap_or_else(|e| e.into_inner());

            // 2a: Prefill pending requests if batch has room.
            // 003 FR-303: probe every pending entry against the capacity model
            // and let the configured scheduling policy pick; statically-
            // unadmittable entries are rejected immediately instead of
            // blocking the queue. 004 FR-404: under CP=1-capable modes the
            // policy picks an ordered batch of CP=1 requests, one per free
            // domain, prefilled send-all-then-collect so domains run
            // concurrently; ring and CP=1 never mix within one round.
            if scheduler.can_admit() && !scheduler.pending_is_empty() {
                let now_ms = trace_sink.elapsed_ms();
                let ledger_used: Vec<u64> = kv_ledger.used_bytes().to_vec();
                let mut ring_selected_entry: Option<PendingJob> = None;
                let mut cp1_batch: Vec<(PendingJob, usize)> = Vec::new();
                if args.dispatch_mode == DispatchMode::Ring {
                    // Legacy ring path: the policy picks at most one entry.
                    let pending_view: Vec<PendingView> = scheduler
                        .pending_entries()
                        .iter()
                        .map(|entry| entry.profile.to_view(now_ms, false))
                        .collect();
                    let probes: Vec<PendingProbe> = scheduler
                        .pending_entries()
                        .iter()
                        .map(|entry| {
                            if entry.job.append {
                                PendingProbe::Append
                            } else {
                                match probe_pending_admission(
                                    &entry.job,
                                    entry.profile.prompt_tokens,
                                    &ledger_used,
                                    &config,
                                    &worker_capacities,
                                    &raw_capacity_mb,
                                    args.activation_reserve_mb,
                                    &args.chunk_sizes,
                                    args.capacity_aware,
                                    args.session_continuation_tokens,
                                    args.num_domains,
                                ) {
                                    PendingAdmission::Admissible => PendingProbe::Admissible,
                                    PendingAdmission::WaitForCapacity => {
                                        PendingProbe::WaitForCapacity
                                    }
                                    PendingAdmission::Reject { reason } => {
                                        PendingProbe::Reject(reason)
                                    }
                                }
                            }
                        })
                        .collect();
                    let plan = plan_pending_decisions(
                        &pending_view,
                        &probes,
                        scheduler.active_is_empty(),
                        scheduling_policy.as_ref(),
                        now_ms,
                    );
                    let (selected, rejected_entries) = apply_pending_plan(&mut scheduler, &plan);
                    for (entry, reason) in rejected_entries {
                        reject_request(
                            entry.job,
                            reason,
                            &mut groups,
                            &mut trace_sink,
                            &rejected_counter,
                            &groups_rejected_counter,
                            now_ms,
                        );
                    }
                    ring_selected_entry = selected;
                } else {
                    // 004 FR-404: CP=1 / Adaptive multi-domain batch planning.
                    // Reject reasons under non-ring modes are static (they do
                    // not depend on the ledger or occupancy), so they are
                    // collected once at the head of the pending queue.
                    let occupancy = domain_occupancy(&scheduler, raw_capacity_mb.len());
                    let ledger_budget = kv_ledger.budgets().to_vec();
                    let mut reject_reasons: Vec<(usize, String)> = Vec::new();
                    let mut candidates: Vec<Cp1BatchCandidate> = Vec::new();
                    let mut candidate_pending_indices: Vec<usize> = Vec::new();
                    let mut views: Vec<PendingView> = Vec::new();
                    for (pending_index, entry) in scheduler.pending_entries().iter().enumerate() {
                        if entry.job.append || entry.job.keep_kv {
                            reject_reasons
                                .push((pending_index, "keep_kv_requires_ring".to_string()));
                            continue;
                        }
                        let (probe, _kind) = probe_pending_dispatch(
                            args.dispatch_mode,
                            entry,
                            &ledger_used,
                            &occupancy,
                            &config,
                            &worker_capacities,
                            &raw_capacity_mb,
                            args.activation_reserve_mb,
                            &args.chunk_sizes,
                            args.capacity_aware,
                            args.session_continuation_tokens,
                            args.num_domains,
                        );
                        if let PendingProbe::Reject(reason) = probe {
                            reject_reasons.push((pending_index, reason));
                            continue;
                        }
                        candidates.push(Cp1BatchCandidate {
                            request_id: entry.job.request_id,
                            prompt_tokens: entry.profile.prompt_tokens,
                            max_tokens: entry.job.max_tokens,
                            keep_kv: entry.job.keep_kv,
                            append: entry.job.append,
                        });
                        candidate_pending_indices.push(pending_index);
                        views.push(entry.profile.to_view(now_ms, false));
                    }
                    let geom = KvGeometry {
                        num_kv_heads: config.num_kv_heads(),
                        head_dim: config.head_dim(),
                        element_size_bytes: config.kv_element_size_bytes(),
                    };
                    let service_idle = scheduler.active_is_empty();
                    let mut ring_candidate: Option<usize> = None;
                    let batch_plan = plan_cp1_batch(
                        &candidates,
                        args.dispatch_mode,
                        &raw_capacity_mb,
                        &ledger_budget,
                        &ledger_used,
                        &occupancy,
                        config.num_layers,
                        &geom,
                        args.activation_reserve_mb,
                        scheduler.remaining_capacity(),
                        |candidate_index, active_ledger| {
                            let pending_index = candidate_pending_indices[candidate_index];
                            let entry = &scheduler.pending_entries()[pending_index];
                            match probe_pending_admission(
                                &entry.job,
                                entry.profile.prompt_tokens,
                                active_ledger,
                                &config,
                                &worker_capacities,
                                &raw_capacity_mb,
                                args.activation_reserve_mb,
                                &args.chunk_sizes,
                                args.capacity_aware,
                                args.session_continuation_tokens,
                                args.num_domains,
                            ) {
                                PendingAdmission::Admissible => Ok(true),
                                PendingAdmission::WaitForCapacity => Ok(false),
                                PendingAdmission::Reject { reason } => Err(reason),
                            }
                        },
                        |remaining, probes| {
                            let view_entries: Vec<PendingView> =
                                remaining.iter().map(|&ci| views[ci].clone()).collect();
                            let pending_probes: Vec<PendingProbe> = probes
                                .iter()
                                .map(|probe| match probe {
                                    DispatchProbe::Cp1Admissible { .. }
                                    | DispatchProbe::RingAdmissible => PendingProbe::Admissible,
                                    DispatchProbe::Cp1Wait | DispatchProbe::RingWait => {
                                        PendingProbe::WaitForCapacity
                                    }
                                    DispatchProbe::Reject { reason } => {
                                        PendingProbe::Reject(reason.clone())
                                    }
                                })
                                .collect();
                            let decision = plan_pending_decisions(
                                &view_entries,
                                &pending_probes,
                                service_idle,
                                scheduling_policy.as_ref(),
                                now_ms,
                            );
                            let position = decision.selected?;
                            let candidate_index = *remaining.get(position)?;
                            match probes.get(position) {
                                Some(DispatchProbe::Cp1Admissible { .. }) => {
                                    Some(candidate_index)
                                }
                                Some(DispatchProbe::RingAdmissible) => {
                                    // Adaptive ring fallback: remember the pick
                                    // and stop the CP=1 batch (never mix).
                                    ring_candidate = Some(candidate_index);
                                    None
                                }
                                _ => None,
                            }
                        },
                    );

                    // Remove rejected / selected entries from the pending queue
                    // in descending index order so earlier indices stay valid.
                    let mut removal_indices: Vec<usize> =
                        reject_reasons.iter().map(|(index, _)| *index).collect();
                    for selection in &batch_plan.selections {
                        removal_indices.push(candidate_pending_indices[selection.index]);
                    }
                    if batch_plan.selections.is_empty() {
                        if let Some(candidate_index) = ring_candidate {
                            removal_indices.push(candidate_pending_indices[candidate_index]);
                        }
                    }
                    removal_indices.sort_unstable();
                    removal_indices.dedup();
                    let mut removed: HashMap<usize, PendingJob> = HashMap::new();
                    for index in removal_indices.into_iter().rev() {
                        if let Some(entry) = scheduler.remove_pending(index) {
                            removed.insert(index, entry);
                        }
                    }
                    for (pending_index, reason) in reject_reasons {
                        if let Some(entry) = removed.remove(&pending_index) {
                            reject_request(
                                entry.job,
                                reason,
                                &mut groups,
                                &mut trace_sink,
                                &rejected_counter,
                                &groups_rejected_counter,
                                now_ms,
                            );
                        }
                    }
                    for selection in &batch_plan.selections {
                        let pending_index = candidate_pending_indices[selection.index];
                        if let Some(entry) = removed.remove(&pending_index) {
                            cp1_batch.push((entry, selection.domain));
                        }
                    }
                    if batch_plan.selections.is_empty() {
                        if let Some(candidate_index) = ring_candidate {
                            let pending_index = candidate_pending_indices[candidate_index];
                            ring_selected_entry = removed.remove(&pending_index);
                        }
                    }
                }
                if let Some(entry) = ring_selected_entry {
                    let job = entry.job;
                    let job_request_id = job.request_id;
                    if job.append {
                        // Session continuation append (route-B service path).
                        // plan_pending_decisions only selects an append when
                        // the service is otherwise idle (no active request and
                        // no other pending entry).
                        let session_id = job.session_id.clone().unwrap_or_default();
                        if let Some(session) = sessions.get(&session_id).copied() {
                            let keep_kv = job.keep_kv;
                            match append_continuation_request(
                                job,
                                &session,
                                &tokenizer,
                                &config,
                                &mut guard,
                                &worker_capacities,
                                &rt,
                                args.export_logits_dir.as_deref(),
                            ) {
                                Ok(active_req) => {
                                    active_counter.fetch_add(1, Ordering::SeqCst);
                                    if keep_kv {
                                        session_bindings
                                            .insert(active_req.request_id, session_id.clone());
                                    }
                                    // Trace the append phase under the
                                    // session's worker-side request id:
                                    // decode steps and completion are keyed by
                                    // that id, and the phase-1 record was
                                    // already emitted. The append's own job id
                                    // entry is dropped (it would otherwise
                                    // never complete).
                                    trace_sink.in_flight.remove(&job_request_id);
                                    trace_sink.enqueue(active_req.request_id);
                                    let formed_ms = groups
                                        .record(active_req.request_id)
                                        .and_then(|record| record.formed_ms)
                                        .unwrap_or(now_ms);
                                    trace_sink.group_active(active_req.request_id, formed_ms);
                                    trace_sink.prefill_accepted(
                                        active_req.request_id,
                                        kv_ledger
                                            .reserved_bytes(active_req.request_id)
                                            .unwrap_or_default()
                                            .to_vec(),
                                        active_req.prompt_tokens,
                                        active_req.max_tokens,
                                    );
                                    scheduler.add_active(active_req);
                                }
                                Err(e) => {
                                    eprintln!("[coordinator] append failed: {e}");
                                    // Failure path: leave no half-live KV.
                                    // Release the session's worker state and
                                    // ledger reservation, drop the session.
                                    for (send, _recv) in guard.iter_mut() {
                                        let cmd = WorkerCommand::ReleaseRequest {
                                            request_id: session.request_id,
                                        };
                                        let _ = send_command_quic(send, &cmd, rt.handle());
                                    }
                                    kv_ledger.release(session.request_id);
                                    session_remove_by_request(&mut sessions, session.request_id);
                                    if let Err(error) = groups.fail(
                                        session.request_id,
                                        format!("append failed: {e}"),
                                        now_ms,
                                    ) {
                                        eprintln!(
                                            "[coordinator] session group fail record failed: {error}"
                                        );
                                    }
                                    trace_sink.group_failed(job_request_id);
                                    trace_sink.fail(job_request_id, e);
                                    // Error result already sent via job.tx in
                                    // append_continuation_request.
                                }
                            }
                        } else {
                            let reason = format!("unknown or expired session_id '{session_id}'");
                            reject_request(
                                job,
                                reason,
                                &mut groups,
                                &mut trace_sink,
                                &rejected_counter,
                                &groups_rejected_counter,
                                now_ms,
                            );
                        }
                    } else {
                        let keep_kv = job.keep_kv;
                        let session_id = job.session_id.clone();
                        let duplicate_session = keep_kv
                            && session_id
                                .as_deref()
                                .map(|id| sessions.contains_key(id))
                                .unwrap_or(false);
                        if duplicate_session {
                            let reason = format!(
                                "session_id '{}' already has resident KV",
                                session_id.as_deref().unwrap_or_default()
                            );
                            reject_request(
                                job,
                                reason,
                                &mut groups,
                                &mut trace_sink,
                                &rejected_counter,
                                &groups_rejected_counter,
                                now_ms,
                            );
                        } else if let Err(error) = groups
                            .create(job_request_id, cp_degree, group_domains.clone(), now_ms)
                            .and_then(|_| groups.begin_forming(job_request_id, now_ms))
                        {
                            // Fail closed: a group-record anomaly must never
                            // let prefill run untracked.
                            let reason = format!("group_formation_failed: {error}");
                            reject_request(
                                job,
                                reason,
                                &mut groups,
                                &mut trace_sink,
                                &rejected_counter,
                                &groups_rejected_counter,
                                now_ms,
                            );
                        } else {
                            match prefill_single_request(
                                job,
                                &tokenizer,
                                &config,
                                &mut guard,
                                &args.chunk_sizes,
                                args.capacity_aware,
                                &worker_capacities,
                                &raw_capacity_mb,
                                args.activation_reserve_mb,
                                &mut kv_ledger,
                                &rt,
                                args.ring_strategy,
                                args.session_continuation_tokens,
                                args.export_logits_dir.as_deref(),
                            ) {
                                Ok(active_req) => {
                                    active_counter.fetch_add(1, Ordering::SeqCst);
                                    match groups.activate(job_request_id, now_ms) {
                                        Ok(()) => {
                                            groups_formed_counter.fetch_add(1, Ordering::SeqCst);
                                            trace_sink.group_active(job_request_id, now_ms);
                                        }
                                        Err(error) => {
                                            eprintln!(
                                                "[coordinator] request {job_request_id} group activate failed: {error}"
                                            );
                                        }
                                    }
                                    trace_sink.prefill_accepted(
                                        active_req.request_id,
                                        kv_ledger
                                            .reserved_bytes(active_req.request_id)
                                            .unwrap_or_default()
                                            .to_vec(),
                                        active_req.prompt_tokens,
                                        active_req.max_tokens,
                                    );
                                    if keep_kv {
                                        if let Some(id) = session_id {
                                            session_bindings.insert(active_req.request_id, id);
                                        }
                                    }
                                    scheduler.add_active(active_req);
                                }
                                Err(e) => {
                                    eprintln!("[coordinator] prefill failed: {e}");
                                    if let Err(error) = groups.fail(
                                        job_request_id,
                                        e.clone(),
                                        now_ms,
                                    ) {
                                        eprintln!(
                                            "[coordinator] request {job_request_id} group fail record failed: {error}"
                                        );
                                    }
                                    trace_sink.group_failed(job_request_id);
                                    trace_sink.fail(job_request_id, e);
                                    // Error result already sent via job.tx in prefill_single_request
                                }
                            }
                        }
                    }
                }
                if !cp1_batch.is_empty() {
                    // 004 FR-404: send-all phase. Create the group record and
                    // send every StandalonePrefill first so the selected
                    // domains prefill concurrently; failures are isolated to
                    // the failing request and never affect the other slots.
                    let mut prepared_list: Vec<PreparedStandalonePrefill> = Vec::new();
                    for (entry, domain) in cp1_batch {
                        let job = entry.job;
                        let job_request_id = job.request_id;
                        let group_domain =
                            group_domains.get(domain).copied().unwrap_or(domain as u64);
                        if let Err(error) = groups
                            .create(job_request_id, 1, vec![group_domain], now_ms)
                            .and_then(|_| groups.begin_forming(job_request_id, now_ms))
                        {
                            // Fail closed: a group-record anomaly must never
                            // let prefill run untracked.
                            let reason = format!("group_formation_failed: {error}");
                            reject_request(
                                job,
                                reason,
                                &mut groups,
                                &mut trace_sink,
                                &rejected_counter,
                                &groups_rejected_counter,
                                now_ms,
                            );
                            continue;
                        }
                        match prepare_standalone_prefill(
                            job,
                            &tokenizer,
                            &config,
                            &mut guard,
                            domain,
                            &raw_capacity_mb,
                            args.activation_reserve_mb,
                            &mut kv_ledger,
                            &rt,
                        ) {
                            Ok(prepared) => prepared_list.push(prepared),
                            Err(e) => {
                                eprintln!(
                                    "[coordinator] standalone prefill prepare failed: {e}"
                                );
                                kv_ledger.release(job_request_id);
                                release_request_on_domain(&mut guard, domain, job_request_id, &rt);
                                if let Err(error) = groups.fail(job_request_id, e.clone(), now_ms) {
                                    eprintln!(
                                        "[coordinator] request {job_request_id} group fail record failed: {error}"
                                    );
                                }
                                trace_sink.group_failed(job_request_id);
                                trace_sink.fail(job_request_id, e);
                                // Error result already sent via job.tx in
                                // prepare_standalone_prefill.
                            }
                        }
                    }
                    // collect phase: wait for each PrefillDone and promote.
                    for prepared in prepared_list {
                        let job_request_id = prepared.request_id;
                        let domain = prepared.domain;
                        match finish_standalone_prefill(
                            prepared,
                            &config,
                            &mut guard,
                            &rt,
                            args.export_logits_dir.as_deref(),
                        ) {
                            Ok(active_req) => {
                                active_counter.fetch_add(1, Ordering::SeqCst);
                                trace_sink.set_request_cp_degree(job_request_id, 1);
                                match groups.activate(job_request_id, now_ms) {
                                    Ok(()) => {
                                        groups_formed_counter.fetch_add(1, Ordering::SeqCst);
                                        trace_sink.group_active(job_request_id, now_ms);
                                    }
                                    Err(error) => {
                                        eprintln!(
                                            "[coordinator] request {job_request_id} group activate failed: {error}"
                                        );
                                    }
                                }
                                trace_sink.prefill_accepted(
                                    active_req.request_id,
                                    kv_ledger
                                        .reserved_bytes(active_req.request_id)
                                        .unwrap_or_default()
                                        .to_vec(),
                                    active_req.prompt_tokens,
                                    active_req.max_tokens,
                                );
                                scheduler.add_active(active_req);
                            }
                            Err(e) => {
                                eprintln!("[coordinator] standalone prefill failed: {e}");
                                kv_ledger.release(job_request_id);
                                release_request_on_domain(&mut guard, domain, job_request_id, &rt);
                                if let Err(error) = groups.fail(job_request_id, e.clone(), now_ms) {
                                    eprintln!(
                                        "[coordinator] request {job_request_id} group fail record failed: {error}"
                                    );
                                }
                                trace_sink.group_failed(job_request_id);
                                trace_sink.fail(job_request_id, e);
                                // Error result already sent via job.tx in
                                // finish_standalone_prefill.
                            }
                        }
                    }
                }
            }

            // 2b: Decode all active requests
            if !scheduler.active_is_empty() {
                // The batch is exactly the deterministic FIFO vector; every id
                // in it takes one decode step this iteration (observability).
                let batch_ids: Vec<u64> = batch_request_tokens(&scheduler)
                    .into_iter()
                    .map(|(request_id, _)| request_id)
                    .collect();
                // Mainline decode route (merged 2026-08-16): self-driving ring
                // by default; set HCP_RING_DECODE_SD=0 to restore the legacy
                // Q-ring DecodeBatch path (historical fallback only).
                let sd_decode = std::env::var("HCP_RING_DECODE_SD")
                    .map(|v| v != "0")
                    .unwrap_or(true);
                let decode_result: Result<DecodeIterationOutcome, String> = if sd_decode {
                    decode_iteration(
                        &mut scheduler,
                        &mut guard,
                        &worker_capacities,
                        config.num_layers,
                        eos_token,
                        vocab_size,
                        &rt,
                    )
                } else {
                    decode_iteration_legacy(&mut scheduler, &mut guard, eos_token, vocab_size, &rt)
                        .map(|completed| DecodeIterationOutcome {
                            completed,
                            failed_cp1: Vec::new(),
                        })
                };
                match decode_result {
                    Ok(outcome) => {
                        trace_sink.decode_step(&batch_ids);
                        // 004 FR-403: CP=1 per-request failure isolation. Only
                        // the failed request is torn down; its KV lives on the
                        // owning domain only.
                        for (request_id, e) in outcome.failed_cp1 {
                            if let Some(req) = scheduler.remove_active(request_id) {
                                active_counter.fetch_sub(1, Ordering::SeqCst);
                                kv_ledger.release(request_id);
                                session_bindings.remove(&request_id);
                                session_remove_by_request(&mut sessions, request_id);
                                let reason = format!("standalone decode failed: {e}");
                                let now_ms = trace_sink.elapsed_ms();
                                if let Err(error) =
                                    groups.fail(request_id, reason.clone(), now_ms)
                                {
                                    eprintln!(
                                        "[coordinator] request {request_id} group fail record failed: {error}"
                                    );
                                }
                                trace_sink.group_failed(request_id);
                                trace_sink.fail(request_id, reason);
                                if let ExecutionMode::Cp1 { domain } = req.execution {
                                    release_request_on_domain(
                                        &mut guard,
                                        domain as usize,
                                        request_id,
                                        &rt,
                                    );
                                }
                                let _ = req.result_tx.send(InferenceResult {
                                    text: format!("[error: standalone decode failed: {e}]"),
                                    prompt_tokens: req.prompt_tokens,
                                    completion_tokens: req.generated_ids.len(),
                                    finish_reason: Some("error".to_string()),
                                });
                            }
                        }
                        let completed = outcome.completed;
                        // Emit streaming chunks for all active requests.
                        for req in scheduler.active_requests_mut().values_mut() {
                            if let Some(ref chunk_tx) = req.stream_tx {
                                if let Some(&token_id) = req.generated_ids.last() {
                                    let delta = tokenizer.decode(&[token_id], false)
                                        .unwrap_or_else(|e| {
                                            eprintln!("[coordinator] token decode failed for request {}: {e}", req.request_id);
                                            String::new()
                                        });
                                    let _ = chunk_tx.send(StreamChunk {
                                        delta,
                                        token_id,
                                        finish_reason: None,
                                    });
                                }
                            }
                        }

                        // Release per-request state on workers for completed
                        // requests — except session-bound ones, whose KV stays
                        // resident for later append segments of the session.
                        for request_id in &completed {
                            if session_bindings.contains_key(request_id) {
                                continue;
                            }
                            // 004 FR-403: CP=1 releases only its owning domain;
                            // ring releases broadcast to every domain.
                            let execution = scheduler
                                .active_requests()
                                .get(request_id)
                                .map(|req| req.execution)
                                .unwrap_or(ExecutionMode::Ring);
                            for domain in execution_release_domains(execution, guard.len()) {
                                let (send, _recv) = &mut guard[domain];
                                let cmd = WorkerCommand::ReleaseRequest {
                                    request_id: *request_id,
                                };
                                let _ = send_command_quic(send, &cmd, rt.handle());
                            }
                        }
                        for request_id in completed {
                            if let Some(req) = scheduler.remove_active(request_id) {
                                active_counter.fetch_sub(1, Ordering::SeqCst);
                                if let Some(session_id) = session_bindings.remove(&request_id) {
                                    // Session-bound completion: keep the
                                    // worker KV and the ledger reservation;
                                    // register the session (phase 1) or
                                    // advance it (keep_kv append).
                                    let consumed = req.prompt_tokens
                                        + req.generated_ids.len().saturating_sub(1);
                                    let last_token =
                                        req.generated_ids.last().copied().unwrap_or(0) as i64;
                                    session_register_or_advance(
                                        &mut sessions,
                                        &session_id,
                                        request_id,
                                        consumed,
                                        last_token,
                                        args.session_continuation_tokens,
                                    );
                                    trace_sink.complete(
                                        request_id,
                                        req.finish_reason.clone(),
                                        Vec::new(),
                                    );
                                } else {
                                    let released_bytes = kv_ledger
                                        .reserved_bytes(request_id)
                                        .unwrap_or_default()
                                        .to_vec();
                                    // Free this request's KV byte reservation.
                                    kv_ledger.release(request_id);
                                    // 003 FR-303: release the request group on
                                    // the same completion path as the ledger
                                    // and worker release (exactly-once).
                                    let now_ms = trace_sink.elapsed_ms();
                                    match groups.release(request_id, now_ms) {
                                        Ok(true) => {
                                            groups_released_counter.fetch_add(1, Ordering::SeqCst);
                                            trace_sink.group_released(request_id);
                                        }
                                        Ok(false) => {}
                                        Err(error) => {
                                            eprintln!(
                                                "[coordinator] request {request_id} group release failed: {error}"
                                            );
                                        }
                                    }
                                    trace_sink.complete(
                                        request_id,
                                        req.finish_reason.clone(),
                                        released_bytes,
                                    );
                                    // A completed append without keep_kv ends
                                    // the session it was riding on; for plain
                                    // requests this is a no-op.
                                    session_remove_by_request(&mut sessions, request_id);
                                }

                                if let Some(ref chunk_tx) = req.stream_tx {
                                    // Streaming: send final chunk with finish_reason.
                                    let _ = chunk_tx.send(StreamChunk {
                                        delta: "".to_string(),
                                        token_id: 0,
                                        finish_reason: req.finish_reason.clone(),
                                    });
                                } else {
                                    // Non-streaming: send full result via oneshot.
                                    let text = tokenizer.decode(&req.generated_ids, true)
                                        .unwrap_or_else(|e| {
                                            eprintln!("[coordinator] decode failed for request {request_id}: {e}");
                                            String::new()
                                        });
                                    let result = InferenceResult {
                                        text,
                                        prompt_tokens: req.prompt_tokens,
                                        completion_tokens: req.generated_ids.len(),
                                        finish_reason: req.finish_reason,
                                    };
                                    let _ = req.result_tx.send(result);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[coordinator] decode iteration failed: {e}");
                        // All active requests fail
                        for request_id in scheduler.active_request_ids() {
                            if let Some(req) = scheduler.remove_active(request_id) {
                                active_counter.fetch_sub(1, Ordering::SeqCst);
                                // Free each failed request's KV byte reservation.
                                kv_ledger.release(request_id);
                                // Drop any session binding/state the failed
                                // request was carrying.
                                session_bindings.remove(&request_id);
                                session_remove_by_request(&mut sessions, request_id);
                                // 003 FR-303: fail the request group with the
                                // same reason as the trace/decode result.
                                let reason = format!("decode batch failed: {e}");
                                let now_ms = trace_sink.elapsed_ms();
                                if let Err(error) = groups.fail(request_id, reason.clone(), now_ms) {
                                    eprintln!(
                                        "[coordinator] request {request_id} group fail record failed: {error}"
                                    );
                                }
                                trace_sink.group_failed(request_id);
                                trace_sink.fail(request_id, reason);
                                let _ = req.result_tx.send(InferenceResult {
                                    text: format!("[error: decode batch failed: {e}]"),
                                    prompt_tokens: req.prompt_tokens,
                                    completion_tokens: req.generated_ids.len(),
                                    finish_reason: Some("error".to_string()),
                                });
                            }
                        }
                    }
                }
            }
        } // drop guard

        // Phase 3: If channel closed and no work remains, exit
        if channel_closed && !scheduler.has_work() {
            println!("[coordinator] job channel closed and all requests done, exiting");
            break;
        }

        // Phase 4: If no active or pending work, block until new job arrives
        if !scheduler.has_work() {
            match rt.block_on(job_rx.recv()) {
                Some(job) => {
                    queued_counter.fetch_sub(1, Ordering::SeqCst);
                    let now_ms = trace_sink.elapsed_ms();
                    enqueue_job_with_probe(
                        job,
                        &mut scheduler,
                        &mut groups,
                        &mut trace_sink,
                        &tokenizer,
                        &config,
                        &worker_capacities,
                        &raw_capacity_mb,
                        args.activation_reserve_mb,
                        &args.chunk_sizes,
                        args.capacity_aware,
                        args.session_continuation_tokens,
                        args.num_domains,
                        args.dispatch_mode,
                        &rejected_counter,
                        &groups_rejected_counter,
                        now_ms,
                    );
                }
                None => {
                    println!("[coordinator] job channel closed, exiting");
                    break;
                }
            }
        }
    }

    println!("[coordinator] scheduler exited, shutting down workers");

    let mut worker_streams = match Arc::try_unwrap(worker_streams) {
        Ok(mutex) => mutex.into_inner().unwrap_or_else(|e| e.into_inner()),
        Err(_) => {
            eprintln!(
                "[coordinator] warning: worker_streams still shared, using best-effort shutdown"
            );
            return;
        }
    };
    println!("\n[coordinator] shutting down workers");
    shutdown_workers(&mut worker_streams, &endpoint, &rt);
}

/// RAII guard that decrements the active request counter on drop.
struct ActiveRequestGuard(Arc<AtomicU64>);

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Gracefully shutdown all workers with timeout protection.
///
/// 1. Try to send Shutdown command to each worker with a short timeout.
/// 2. Finish send streams so workers see EOF.
/// 3. Close the QUIC endpoint explicitly.
/// 4. Sleep briefly to let connections clean up before runtime drop.
fn shutdown_workers(
    worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)],
    endpoint: &quinn::Endpoint,
    rt: &tokio::runtime::Runtime,
) {
    for (send, _recv) in worker_streams.iter_mut() {
        let _ = crate::distributed::protocol::send_command_quic_timeout(
            send,
            &WorkerCommand::Shutdown,
            rt.handle(),
            10,
        );
        let _ = send.finish();
    }
    endpoint.close(0u32.into(), b"coordinator shutdown");
    rt.block_on(async {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    });
    println!("[coordinator] shutdown complete");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_on_error_runs_cleanup_once_on_err() {
        let mut calls = 0;
        let outcome: Result<u32, String> = release_on_error(Err("boom".to_string()), || calls += 1);
        assert_eq!(outcome, Err("boom".to_string()));
        assert_eq!(calls, 1);
    }

    #[test]
    fn release_on_error_skips_cleanup_on_ok() {
        let mut calls = 0;
        let outcome: Result<u32, String> = release_on_error(Ok(7), || calls += 1);
        assert_eq!(outcome, Ok(7));
        assert_eq!(calls, 0);
    }

    #[test]
    fn legacy_decode_owner_is_position_mod_domains() {
        assert_eq!(legacy_decode_owner(4, 2), 0);
        assert_eq!(legacy_decode_owner(5, 2), 1);
        assert_eq!(legacy_decode_owner(9, 2), 1);
        assert_eq!(legacy_decode_owner(4, 3), 1);
        assert_eq!(legacy_decode_owner(9, 3), 0);
    }

    #[test]
    fn reserved_layer_capacities_cover_golden_e2e_scenario() {
        // Golden E2E shape: prompt 4 tokens split [1,3], one pre-continuation
        // decode at position 4, continuation m=4, then 2 more decode steps at
        // positions 9 and 10 (max_tokens = 4), continuation offsets [0] / [1,2,3].
        let decode_positions = [4_i64, 9, 10];
        let continuation_offsets = vec![vec![0_usize], vec![1_usize, 2, 3]];
        let capacities =
            reserved_layer_capacities(&[1, 3], &decode_positions, &continuation_offsets, 24, 2);
        assert_eq!(capacities.len(), 2);
        // domain 0: 1 prefix + {4, 10} decode + 1 continuation offset
        assert!(capacities[0].iter().all(|&c| c == 4));
        // domain 1: 3 prefix + {9} decode + 3 continuation offsets
        assert!(capacities[1].iter().all(|&c| c == 7));
        assert_eq!(capacities[0].len(), 24);
    }

    #[test]
    fn continuation_final_finisher_matches_starter_rotation() {
        // N=2 golden: starter 1, 24 layers -> finisher 1.
        assert_eq!(continuation_final_finisher(1, 24, 2).unwrap(), 1);
        // N=3 smoke scenario: starter 2, 24 layers -> finisher 2.
        assert_eq!(continuation_final_finisher(2, 24, 3).unwrap(), 2);
        // Single layer: finisher is one hop before the starter.
        assert_eq!(continuation_final_finisher(0, 1, 3).unwrap(), 2);
        assert!(continuation_final_finisher(3, 24, 3).is_err());
    }

    fn active_request_for_test(
        scheduler: &mut BatchScheduler,
        request_id: u64,
        next_token: i64,
        max_tokens: usize,
    ) {
        let (tx, _rx) = tokio::sync::oneshot::channel();
        scheduler.add_active(ActiveRequest {
            request_id,
            prompt: format!("prompt-{request_id}"),
            max_tokens,
            temperature: 0.0,
            top_p: 1.0,
            prompt_ids: vec![1],
            prompt_tokens: 1,
            chunk_boundaries: vec![0, 1],
            generated_ids: vec![10],
            next_token,
            next_position: 0,
            next_starter: 0,
            finish_reason: None,
            execution: ExecutionMode::Ring,
            result_tx: tx,
            stream_tx: None,
        });
    }

    #[test]
    fn batch_request_tokens_is_sorted_by_request_id() {
        // Insert active requests in an order that would be non-deterministic if
        // taken from the backing HashMap; the batch contract must be sorted.
        let mut scheduler = BatchScheduler::new(4);
        active_request_for_test(&mut scheduler, 30, 7, 3);
        active_request_for_test(&mut scheduler, 10, 5, 3);
        active_request_for_test(&mut scheduler, 20, 6, 3);

        let tokens = batch_request_tokens(&scheduler);
        assert_eq!(tokens, vec![(10, 5), (20, 6), (30, 7)]);
    }

    #[test]
    fn batch_request_tokens_empty_when_no_active_requests() {
        let scheduler = BatchScheduler::new(4);
        assert!(batch_request_tokens(&scheduler).is_empty());
    }

    #[test]
    fn trace_sink_disabled_never_writes_and_emits_nothing() {
        // No --trace-jsonl: the sink keeps no writer, and lifecycle calls are
        // no-ops that must not panic or change any inference-visible state.
        let mut sink = TraceSink::new(None, 24, 2);
        sink.enqueue(1);
        sink.group_active(1, 5);
        sink.prefill_accepted(1, vec![100, 200], 4, 5);
        sink.decode_step(&[1]);
        sink.group_released(1);
        sink.complete(1, Some("length".to_string()), vec![100, 200]);
        sink.enqueue(2);
        sink.group_rejected(2, "capacity: no".to_string());
        sink.fail(2, "capacity: no".to_string());
        sink.enqueue(3);
        sink.group_failed(3);
        sink.fail(3, "boom".to_string());
        assert!(sink.writer.is_none());
        assert!(sink.in_flight.is_empty());
    }

    #[test]
    fn trace_sink_hop_counts_follow_n_l_formula() {
        // N=3, L=24: prefill hops = 24*2 = 48, each decode step = 48.
        // Trace a request through enqueue -> accepted -> 2 decode steps -> complete.
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hcp_trace_test_{}.jsonl", std::process::id()));
        let mut sink = TraceSink::new(Some(path.to_string_lossy().to_string()), 24, 3);
        sink.enqueue(7);
        sink.group_active(7, 12);
        sink.prefill_accepted(7, vec![36864, 49152, 36864], 4, 5);
        sink.decode_step(&[7]);
        sink.decode_step(&[7]);
        sink.group_released(7);
        sink.complete(7, Some("length".to_string()), vec![36864, 49152, 36864]);

        let line = std::fs::read_to_string(&path).unwrap();
        let record: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(record["request_id"], 7);
        assert_eq!(record["prompt_tokens"], 4);
        assert_eq!(record["max_tokens"], 5);
        assert_eq!(record["decode_steps"], 2);
        assert_eq!(record["prefill_hops"], 48);
        assert_eq!(record["decode_hops"], 96);
        assert_eq!(record["finish_reason"], "length");
        assert!(record["error"].is_null());
        assert_eq!(
            record["reserved_bytes"],
            serde_json::json!([36864, 49152, 36864])
        );
        assert_eq!(
            record["released_bytes"],
            serde_json::json!([36864, 49152, 36864])
        );
        assert!(record["enqueued_elapsed_ms"].as_u64().is_some());
        assert!(record["completed_elapsed_ms"].as_u64().is_some());
        assert_eq!(record["cp_degree"], 3);
        assert_eq!(record["group_state"], "released");
        assert_eq!(record["group_formed_elapsed_ms"], 12);
        assert!(record["group_released_elapsed_ms"].as_u64().is_some());
        assert!(record["reject_reason"].is_null());
        // cleanup
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn service_layer_capacities_cover_full_decode_horizon() {
        // 2 domains, prompt 4 split [1,3], max_tokens=3 -> decode positions
        // 4,5,6 owned by p%2 = {0,1,0}. Per-layer capacities must match the
        // golden E2E shape minus the continuation offsets.
        let capacities = service_layer_capacities(&[1, 3], 4, 3, 24, &[]);
        assert_eq!(capacities.len(), 2);
        // domain 0: 1 prefix + {4,6} decode = 3; domain 1: 3 prefix + {5} = 4.
        assert!(capacities[0].iter().all(|&c| c == 3));
        assert!(capacities[1].iter().all(|&c| c == 4));
        assert_eq!(capacities[0].len(), 24);
        assert_eq!(capacities[1].len(), 24);
    }

    #[test]
    fn service_layer_capacities_with_zero_max_tokens_reserve_prefix_only() {
        // No decode steps -> reservation is just the prompt prefix split.
        let capacities = service_layer_capacities(&[1, 3], 4, 0, 24, &[]);
        assert!(capacities[0].iter().all(|&c| c == 1));
        assert!(capacities[1].iter().all(|&c| c == 3));
    }

    #[test]
    fn service_layer_capacities_three_domains_cover_each_owner() {
        // 3 domains, prompt 6 split [2,2,2], max_tokens=4 -> decode positions
        // 6,7,8,9 owned by {0,1,2,0}.
        let capacities = service_layer_capacities(&[2, 2, 2], 6, 4, 2, &[]);
        // domain 0: 2 + {6,9} = 4; domain 1: 2 + {7} = 3; domain 2: 2 + {8} = 3.
        assert!(capacities[0].iter().all(|&c| c == 4));
        assert!(capacities[1].iter().all(|&c| c == 3));
        assert!(capacities[2].iter().all(|&c| c == 3));
    }

    #[test]
    fn service_layer_capacities_with_continuation_headroom_adds_per_domain_positions() {
        // Same shape as the plain case plus headroom [2, 1]: each domain's
        // per-layer capacity grows by exactly its headroom.
        let plain = service_layer_capacities(&[1, 3], 4, 3, 24, &[]);
        let with_headroom = service_layer_capacities(&[1, 3], 4, 3, 24, &[2, 1]);
        assert!(with_headroom[0].iter().all(|&c| c == plain[0][0] + 2));
        assert!(with_headroom[1].iter().all(|&c| c == plain[1][0] + 1));
    }

    #[test]
    fn service_layer_capacities_sd_covers_frozen_decode_assignees() {
        // Golden shape: tickets [1,3], request 82, 2 decode tokens, 24 layers.
        // Per-(token, layer) assignees from the horizon schedule decide each
        // domain's per-layer growth; every layer's capacity must be exactly
        // prefix + owned (token, layer) pairs.
        let tickets = [1_u64, 3];
        let request_id = 82_u64;
        let chunk_sizes = [1_usize, 3];
        let max_tokens = 2_usize;
        let layers = 24_usize;
        let capacities = service_layer_capacities_sd(
            &tickets,
            request_id,
            &chunk_sizes,
            max_tokens,
            layers,
            &[],
        )
        .unwrap();
        assert_eq!(capacities.len(), 2);
        assert_eq!(capacities[0].len(), layers);
        assert_eq!(capacities[1].len(), layers);

        let schedule =
            FrozenKvAssigneeSchedule::new(&tickets, request_id, max_tokens * layers).unwrap();
        for layer_idx in 0..layers {
            let owned0 = (0..max_tokens)
                .filter(|&t| schedule.assignee_for(t, layer_idx, layers) == Some(0))
                .count();
            let owned1 = (0..max_tokens)
                .filter(|&t| schedule.assignee_for(t, layer_idx, layers) == Some(1))
                .count();
            assert_eq!(capacities[0][layer_idx], chunk_sizes[0] + owned0);
            assert_eq!(capacities[1][layer_idx], chunk_sizes[1] + owned1);
            assert_eq!(owned0 + owned1, max_tokens);
        }
        // Sum over layers: total reserved = prefix per layer + horizon units.
        let total0: usize = capacities[0].iter().sum();
        let total1: usize = capacities[1].iter().sum();
        assert_eq!(
            total0 + total1,
            layers * (chunk_sizes[0] + chunk_sizes[1]) + max_tokens * layers
        );

        // Headroom adds per-domain per-layer positions (keep_kv sessions).
        let with_headroom = service_layer_capacities_sd(
            &tickets,
            request_id,
            &chunk_sizes,
            max_tokens,
            layers,
            &[2, 1],
        )
        .unwrap();
        for layer_idx in 0..layers {
            assert_eq!(with_headroom[0][layer_idx], capacities[0][layer_idx] + 2);
            assert_eq!(with_headroom[1][layer_idx], capacities[1][layer_idx] + 1);
        }

        // Validation: tickets/domains mismatch rejected.
        assert!(service_layer_capacities_sd(
            &[1],
            request_id,
            &chunk_sizes,
            max_tokens,
            layers,
            &[]
        )
        .is_err());
    }

    #[test]
    fn session_continuation_headroom_covers_frozen_schedule_counts() {
        // The headroom must upper-bound the per-domain offset counts of the
        // frozen assignee schedule for every append segment m <= budget.
        let tickets = [1_u64, 3];
        let budget = 8;
        let headroom = session_continuation_headroom(&tickets, budget);
        assert_eq!(headroom.len(), 2);
        for m in 1..=budget {
            let schedule = FrozenKvAssigneeSchedule::new(&tickets, 75, m).unwrap();
            for (domain, &count) in schedule.counts().iter().enumerate() {
                assert!(
                    count <= headroom[domain],
                    "m={m} domain {domain}: count {count} exceeds headroom {}",
                    headroom[domain]
                );
            }
        }
        // Degenerate inputs reserve nothing.
        assert_eq!(session_continuation_headroom(&tickets, 0), vec![0, 0]);
        assert_eq!(session_continuation_headroom(&[0, 0], budget), vec![0, 0]);
    }

    #[test]
    fn continuation_position_ids_start_at_global_seq_len() {
        assert_eq!(continuation_position_ids(10, 4), vec![10, 11, 12, 13]);
        assert!(continuation_position_ids(7, 0).is_empty());
    }

    #[test]
    fn append_fits_capacity_checks_segment_plus_decode_horizon() {
        // 10-token segment + 19 fed decode tokens = 29 <= 64.
        assert!(append_fits_capacity(64, 10, 20));
        // Exact fit is accepted.
        assert!(append_fits_capacity(29, 10, 20));
        // One position over is rejected.
        assert!(!append_fits_capacity(28, 10, 20));
        // Empty segments are rejected outright.
        assert!(!append_fits_capacity(64, 0, 20));
        // max_tokens = 1 consumes only the segment itself.
        assert!(append_fits_capacity(10, 10, 1));
        assert!(!append_fits_capacity(9, 10, 1));
    }

    #[test]
    fn session_registry_register_advance_and_remove() {
        let mut sessions: HashMap<String, SessionState> = HashMap::new();
        // Phase 1 completes: prompt 4 tokens + 3 generated (2 fed) = 6.
        session_register_or_advance(&mut sessions, "s1", 42, 6, 99, 64);
        let session = sessions.get("s1").unwrap();
        assert_eq!(session.request_id, 42);
        assert_eq!(session.global_seq_len, 6);
        assert_eq!(session.last_token, 99);
        assert_eq!(session.continuation_capacity_remaining, 64);

        // keep_kv append completes: segment 4 + 3 generated (2 fed) = 6 more.
        session_register_or_advance(&mut sessions, "s1", 42, 6, 100, 64);
        let session = sessions.get("s1").unwrap();
        assert_eq!(session.global_seq_len, 12);
        assert_eq!(session.last_token, 100);
        assert_eq!(session.continuation_capacity_remaining, 58);

        // Removal is keyed by the worker-side request id.
        assert!(!session_remove_by_request(&mut sessions, 7));
        assert!(session_remove_by_request(&mut sessions, 42));
        assert!(sessions.is_empty());
        // Repeated removal is a no-op.
        assert!(!session_remove_by_request(&mut sessions, 42));
    }

    #[test]
    fn frozen_continuation_offsets_cover_segment() {
        // 97ca355 tickets [1,3], request 75, m=4 -> counts [1,3], full cover.
        let schedule = FrozenKvAssigneeSchedule::new(&[1, 3], 75, 4).unwrap();
        let mut offsets = vec![Vec::new(); 2];
        for offset in 0..4 {
            let domain = schedule.assignee_for(offset, 0, 1).unwrap();
            offsets[domain].push(offset);
        }
        assert_eq!(offsets[0].len(), 1);
        assert_eq!(offsets[1].len(), 3);
        let mut union = offsets.concat();
        union.sort_unstable();
        assert_eq!(union, vec![0, 1, 2, 3]);
        // starter = owner of the last continuation position.
        assert_eq!(schedule.assignee_for(3, 0, 1).unwrap(), 1);
    }

    // ===== 003 FR-303 request pool / group lifecycle tests =====

    use crate::distributed::groups::GroupState;
    use crate::distributed::policy::{CapacityGreedyPolicy, FcfsPolicy, SloAwarePolicy};

    fn job_for_test(request_id: u64) -> InferenceJob {
        let (tx, _rx) = tokio::sync::oneshot::channel();
        InferenceJob {
            request_id,
            prompt: format!("prompt-{request_id}"),
            max_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            session_id: None,
            keep_kv: false,
            append: false,
            slo_ttft_ms: None,
            slo_tpot_ms: None,
            tx,
            stream_tx: None,
        }
    }

    fn pending_view_for_test(
        request_id: u64,
        prompt_tokens: usize,
        max_tokens: usize,
        enqueue_seq: u64,
        enqueue_ms: u64,
    ) -> PendingView {
        PendingView {
            request_id,
            prompt_tokens,
            max_tokens,
            slo_ttft_ms: None,
            slo_tpot_ms: None,
            enqueue_seq,
            enqueue_ms,
            waited_ms: 0,
            admissible_now: false,
        }
    }

    fn test_model_config() -> ModelConfig {
        ModelConfig {
            architectures: Some(vec!["Qwen2ForCausalLM".to_string()]),
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: Some(1),
            intermediate_size: 64,
            vocab_size: 100,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            torch_dtype: Some("float32".to_string()),
            hidden_act: "silu".to_string(),
            max_position_embeddings: Some(128),
            attention_dropout: 0.0,
            bos_token_id: None,
            eos_token_id: None,
            use_cache: true,
            sliding_window: None,
            use_sliding_window: None,
            partial_rotary_factor: 1.0,
        }
    }

    #[test]
    fn plan_chunk_sizes_three_tiers_and_validation() {
        // Even split across 2 domains for a 5-token prompt: [3, 2].
        let chunks = plan_chunk_sizes(5, &None, false, &[100, 100], 2).unwrap();
        assert_eq!(chunks, vec![3, 2]);
        // Explicit override is used verbatim when length and sum match.
        let chunks = plan_chunk_sizes(4, &Some(vec![1, 3]), false, &[100, 100], 2).unwrap();
        assert_eq!(chunks, vec![1, 3]);
        // Length mismatch / sum mismatch keep their short error labels.
        let err = plan_chunk_sizes(4, &Some(vec![4]), false, &[100, 100], 2).unwrap_err();
        assert_eq!(err.0, "--chunk-sizes length must match num_domains");
        assert!(err.1.starts_with("--chunk-sizes length (1) must match num_domains (2)"));
        let err = plan_chunk_sizes(4, &Some(vec![1, 1]), false, &[100, 100], 2).unwrap_err();
        assert_eq!(err.0, "--chunk-sizes sum must equal prompt length");
        // Prompt shorter than domain count is a prompt_too_short error (not a
        // panic in the capacity-aware branch either).
        let err = plan_chunk_sizes(1, &None, false, &[100, 100], 2).unwrap_err();
        assert_eq!(err.0, "prompt too short for 2 domains");
        assert!(err
            .1
            .starts_with("prompt too short: domain 1 received 0 tokens"));
        let err = plan_chunk_sizes(1, &None, true, &[100, 100], 2).unwrap_err();
        assert_eq!(err.0, "prompt too short for 2 domains");
    }

    #[test]
    fn model_level_30k_qwen_prompts_fit_m03_two_domain_capacities() {
        // G2 model-level evidence (NOT a physical 30k run): M0.3 handshake
        // capacities (Mac 8192 MiB, laptop 6633 MiB), 1536 MiB workspace
        // reserve, effective tickets [6656, 5097] MiB, capacity-aware split
        // over a 30k prompt, max_tokens 20. Physical 30k is blocked by the
        // measured Tailscale relay bandwidth (0.1-0.2 MB/s, M0.3
        // aborted-seq4096).
        let raw_capacity_mb = [8192u64, 6633];
        let reserve_mb = 1536u64;
        let tickets: Vec<u64> = raw_capacity_mb
            .iter()
            .map(|c| c - reserve_mb)
            .collect();
        assert_eq!(tickets, vec![6656, 5097]);
        let prompt_tokens = 30_000usize;
        let max_tokens = 20usize;
        let chunks = plan_chunk_sizes(prompt_tokens, &None, true, &tickets, 2).unwrap();
        assert_eq!(chunks, vec![16990, 13010]);

        let scenarios = [
            // (name, layers, num_kv_heads, head_dim), bf16 element size.
            ("Qwen2-0.5B", 24usize, 2usize, 64usize),
            ("Qwen2.5-7B", 28, 4, 128),
        ];
        for (name, layers, kv_heads, head_dim) in scenarios {
            let geom = KvGeometry {
                num_kv_heads: kv_heads,
                head_dim,
                element_size_bytes: 2,
            };
            let layer_caps = service_layer_capacities_sd(
                &tickets,
                1,
                &chunks,
                max_tokens,
                layers,
                &[],
            )
            .unwrap();
            let estimate = evaluate_demand(
                &raw_capacity_mb,
                &[0, 0],
                &chunks,
                &layer_caps,
                geom,
                reserve_mb,
            )
            .unwrap_or_else(|e| panic!("{name} 30k should fit: {e}"));
            // P = layers * chunk * bytes_per_token_per_layer; D is the frozen
            // decode schedule share; total = P + D (independent cross-check).
            let bptpl = estimate.bytes_per_token_per_layer;
            assert_eq!(bptpl, 2 * kv_heads as u64 * head_dim as u64 * 2);
            for d in 0..2 {
                let p_expected = layers as u64 * chunks[d] as u64 * bptpl;
                assert_eq!(estimate.p_kv_bytes_per_domain[d], p_expected);
                assert_eq!(
                    estimate.total_kv_bytes_per_domain[d],
                    estimate.p_kv_bytes_per_domain[d] + estimate.d_kv_bytes_per_domain[d]
                );
                assert_eq!(
                    estimate.workspace_bytes_per_domain[d],
                    reserve_mb * 1024 * 1024
                );
                assert!(
                    estimate.total_kv_bytes_per_domain[d]
                        + estimate.workspace_bytes_per_domain[d]
                        <= raw_capacity_mb[d] * 1024 * 1024
                );
            }
            println!(
                "[g2 model-level] {name} prompt={prompt_tokens} chunks={chunks:?} bptpl={bptpl} p_kv={:?} d_kv={:?} total_kv={:?} workspace={:?}",
                estimate.p_kv_bytes_per_domain,
                estimate.d_kv_bytes_per_domain,
                estimate.total_kv_bytes_per_domain,
                estimate.workspace_bytes_per_domain,
            );
        }
    }

    #[test]
    fn plan_pending_decisions_rejects_unadmittable_entries_immediately() {
        let pending = vec![
            pending_view_for_test(1, 10, 5, 0, 100),
            pending_view_for_test(2, 4, 2, 1, 110),
        ];
        let probes = vec![
            PendingProbe::Reject("capacity: domain 1 too big".to_string()),
            PendingProbe::Admissible,
        ];
        let plan = plan_pending_decisions(&pending, &probes, true, &FcfsPolicy, 200);
        assert_eq!(
            plan.rejects,
            vec![(0, "capacity: domain 1 too big".to_string())]
        );
        assert_eq!(plan.selected, Some(1));
    }

    #[test]
    fn plan_pending_decisions_capacity_greedy_skips_waiting_head() {
        let pending = vec![
            pending_view_for_test(1, 100, 50, 0, 100),
            pending_view_for_test(2, 4, 2, 1, 110),
        ];
        let probes = vec![PendingProbe::WaitForCapacity, PendingProbe::Admissible];
        // Baseline FCFS blocks behind the unadmittable head.
        let fcfs = plan_pending_decisions(&pending, &probes, false, &FcfsPolicy, 200);
        assert!(fcfs.rejects.is_empty());
        assert_eq!(fcfs.selected, None);
        // Capacity-greedy picks the admissible short request behind it.
        let greedy = plan_pending_decisions(&pending, &probes, false, &CapacityGreedyPolicy, 200);
        assert!(greedy.rejects.is_empty());
        assert_eq!(greedy.selected, Some(1));
    }

    #[test]
    fn plan_pending_decisions_capacity_greedy_picks_largest_demand() {
        let pending = vec![
            pending_view_for_test(1, 4, 2, 0, 100),
            pending_view_for_test(2, 30, 10, 1, 110),
            pending_view_for_test(3, 8, 2, 2, 120),
        ];
        let probes = vec![
            PendingProbe::Admissible,
            PendingProbe::Admissible,
            PendingProbe::Admissible,
        ];
        let plan = plan_pending_decisions(&pending, &probes, true, &CapacityGreedyPolicy, 200);
        assert_eq!(plan.selected, Some(1));
    }

    #[test]
    fn plan_pending_decisions_slo_aware_orders_by_deadline() {
        let mut early = pending_view_for_test(1, 4, 2, 0, 1_000);
        early.slo_ttft_ms = Some(500); // deadline 1500
        let mut late = pending_view_for_test(2, 4, 2, 1, 1_000);
        late.slo_ttft_ms = Some(100); // deadline 1100 -> picked first
        let probes = vec![PendingProbe::Admissible, PendingProbe::Admissible];
        let plan = plan_pending_decisions(&[early.clone(), late], &probes, true, &SloAwarePolicy, 2_000);
        assert_eq!(plan.selected, Some(1));
        // A no-SLO request stays behind an SLO-bearing one even when older.
        let plain = pending_view_for_test(3, 4, 2, 0, 0);
        let plan = plan_pending_decisions(&[plain, early], &probes, true, &SloAwarePolicy, 2_000);
        assert_eq!(plan.selected, Some(1));
    }

    #[test]
    fn plan_pending_decisions_append_selected_only_when_service_idle() {
        let pending = vec![pending_view_for_test(9, 0, 2, 0, 100)];
        let probes = vec![PendingProbe::Append];
        let idle = plan_pending_decisions(&pending, &probes, true, &FcfsPolicy, 200);
        assert!(idle.rejects.is_empty());
        assert_eq!(idle.selected, Some(0));

        let busy = plan_pending_decisions(&pending, &probes, false, &FcfsPolicy, 200);
        assert_eq!(busy.selected, None);
        assert_eq!(
            busy.rejects,
            vec![(
                0,
                "append requires idle service (no other active or pending requests)".to_string()
            )]
        );

        // Idle service with another pending entry: append is still rejected
        // and the regular entry remains selectable.
        let pending_two = vec![
            pending_view_for_test(8, 4, 2, 0, 100),
            pending_view_for_test(9, 0, 2, 1, 110),
        ];
        let probes_two = vec![PendingProbe::Admissible, PendingProbe::Append];
        let plan = plan_pending_decisions(&pending_two, &probes_two, true, &FcfsPolicy, 200);
        assert_eq!(plan.rejects.len(), 1);
        assert_eq!(plan.rejects[0].0, 1);
        assert_eq!(plan.selected, Some(0));
    }

    #[test]
    fn plan_pending_decisions_missing_probe_and_empty_queue_are_safe() {
        let empty: Vec<PendingView> = Vec::new();
        let plan = plan_pending_decisions(&empty, &[], true, &FcfsPolicy, 0);
        assert_eq!(plan, PendingPlan::default());

        let pending = vec![pending_view_for_test(1, 4, 2, 0, 10)];
        let plan = plan_pending_decisions(&pending, &[], true, &FcfsPolicy, 20);
        assert!(plan.rejects.is_empty());
        assert_eq!(plan.selected, None);
    }

    #[test]
    fn apply_pending_plan_removes_selected_and_rejected_with_index_adjustment() {
        let mut scheduler = BatchScheduler::new(4);
        for id in 1..=4 {
            let job = job_for_test(id);
            let profile = RequestProfile::for_job(&job, 10);
            scheduler.enqueue_with_profile(job, profile, 100);
        }
        let plan = PendingPlan {
            rejects: vec![
                (0, "r0".to_string()),
                (2, "r2".to_string()),
                (3, "r3".to_string()),
            ],
            selected: Some(1),
        };
        let (selected, rejected) = apply_pending_plan(&mut scheduler, &plan);
        assert_eq!(selected.unwrap().job.request_id, 2);
        let rejected_ids: Vec<(u64, String)> = rejected
            .into_iter()
            .map(|(entry, reason)| (entry.job.request_id, reason))
            .collect();
        assert_eq!(
            rejected_ids,
            vec![
                (1, "r0".to_string()),
                (3, "r2".to_string()),
                (4, "r3".to_string()),
            ]
        );
        assert!(scheduler.pending_is_empty());
    }

    #[test]
    fn probe_pending_admission_classifies_admissible_wait_and_reject() {
        let config = test_model_config();
        let job = job_for_test(1);
        let raw = vec![1u64, 1];
        let worker_caps = vec![1u64, 1];
        let no_override = None;
        // Fits with an empty ledger.
        assert_eq!(
            probe_pending_admission(
                &job, 4, &[0, 0], &config, &worker_caps, &raw, 0, &no_override, false, 0, 2,
            ),
            PendingAdmission::Admissible
        );
        // Fits an empty ledger but not a saturated one -> wait.
        let capacity_bytes = 1024 * 1024;
        assert_eq!(
            probe_pending_admission(
                &job,
                4,
                &[capacity_bytes, capacity_bytes],
                &config,
                &worker_caps,
                &raw,
                0,
                &no_override,
                false,
                0,
                2,
            ),
            PendingAdmission::WaitForCapacity
        );
        // Never fits even with an empty ledger -> capacity reject.
        match probe_pending_admission(
            &job,
            4,
            &[0, 0],
            &config,
            &worker_caps,
            &[0, 0],
            0,
            &no_override,
            false,
            0,
            2,
        ) {
            PendingAdmission::Reject { reason } => {
                assert!(reason.starts_with("capacity: domain "));
                assert!(reason.contains("required_kv_bytes="));
                assert!(reason.contains("capacity_bytes="));
            }
            other => panic!("expected capacity reject, got {other:?}"),
        }
        // Prompt too short for the domain count -> prompt_too_short reject.
        match probe_pending_admission(
            &job, 1, &[0, 0], &config, &worker_caps, &raw, 0, &no_override, false, 0, 2,
        ) {
            PendingAdmission::Reject { reason } => {
                assert!(reason.starts_with("prompt_too_short: prompt too short: domain 1"))
            }
            other => panic!("expected prompt_too_short reject, got {other:?}"),
        }
        // Malformed chunk override -> admission_invalid reject.
        let bad_override = Some(vec![1usize]);
        match probe_pending_admission(
            &job, 4, &[0, 0], &config, &worker_caps, &raw, 0, &bad_override, false, 0, 2,
        ) {
            PendingAdmission::Reject { reason } => {
                assert!(reason.starts_with("admission_invalid: --chunk-sizes length"))
            }
            other => panic!("expected admission_invalid reject, got {other:?}"),
        }
        // Unknown capacity sentinel fails closed.
        match probe_pending_admission(
            &job,
            4,
            &[0, 0],
            &config,
            &worker_caps,
            &[u64::MAX, u64::MAX],
            0,
            &no_override,
            false,
            0,
            2,
        ) {
            PendingAdmission::Reject { reason } => {
                assert!(reason.starts_with("admission_invalid: KV admission domain 0"))
            }
            other => panic!("expected admission_invalid reject, got {other:?}"),
        }
    }

    #[test]
    fn reject_request_records_group_trace_and_counters() {
        let mut groups = GroupRegistry::new(0);
        let mut trace_sink = TraceSink::new(None, 24, 2);
        trace_sink.enqueue(5);
        let rejected = AtomicU64::new(0);
        let groups_rejected = AtomicU64::new(0);
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        let mut job = job_for_test(5);
        job.tx = tx;
        reject_request(
            job,
            "capacity: domain 0 required_kv_bytes=1".to_string(),
            &mut groups,
            &mut trace_sink,
            &rejected,
            &groups_rejected,
            42,
        );
        assert_eq!(rejected.load(Ordering::SeqCst), 1);
        assert_eq!(groups_rejected.load(Ordering::SeqCst), 1);
        let record = groups.record(5).unwrap();
        assert_eq!(record.state, GroupState::Rejected);
        assert_eq!(record.created_ms, 42);
        assert_eq!(
            record.reject_reason.as_deref(),
            Some("capacity: domain 0 required_kv_bytes=1")
        );
        assert_eq!(groups.counts().rejected, 1);
        assert_eq!(groups.counts().created, 0);
        let result = rx.try_recv().unwrap();
        assert_eq!(
            result.text,
            "[error: capacity: domain 0 required_kv_bytes=1]"
        );
        assert_eq!(result.finish_reason.as_deref(), Some("error"));
        assert!(trace_sink.in_flight.is_empty());
    }

    #[test]
    fn trace_sink_records_group_lifecycle_fields() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hcp_trace_group_test_{}.jsonl", std::process::id()));
        let mut sink = TraceSink::new(Some(path.to_string_lossy().to_string()), 24, 2);

        // 11: active -> released -> completed normally.
        sink.enqueue(11);
        sink.group_active(11, 42);
        sink.decode_step(&[11]);
        sink.group_released(11);
        sink.complete(11, Some("stop".to_string()), vec![1, 2]);
        // 12: rejected before any group formed.
        sink.enqueue(12);
        sink.group_rejected(12, "capacity: too big".to_string());
        sink.fail(12, "capacity: too big".to_string());
        // 13: group failed during active decode.
        sink.enqueue(13);
        sink.group_active(13, 7);
        sink.group_failed(13);
        sink.fail(13, "decode batch failed".to_string());

        let content = std::fs::read_to_string(&path).unwrap();
        let records: Vec<serde_json::Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(records.len(), 3);

        let released = &records[0];
        assert_eq!(released["request_id"], 11);
        assert_eq!(released["cp_degree"], 2);
        assert_eq!(released["group_state"], "released");
        assert_eq!(released["group_formed_elapsed_ms"], 42);
        assert!(released["group_released_elapsed_ms"].as_u64().is_some());
        assert!(released["reject_reason"].is_null());

        let rejected = &records[1];
        assert_eq!(rejected["request_id"], 12);
        assert_eq!(rejected["group_state"], "rejected");
        assert_eq!(rejected["reject_reason"], "capacity: too big");
        assert_eq!(rejected["group_formed_elapsed_ms"], 0);
        assert_eq!(rejected["group_released_elapsed_ms"], 0);

        let failed = &records[2];
        assert_eq!(failed["request_id"], 13);
        assert_eq!(failed["group_state"], "failed");
        assert_eq!(failed["group_formed_elapsed_ms"], 7);
        assert!(failed["group_released_elapsed_ms"].as_u64().is_some());
        assert!(failed["reject_reason"].is_null());
        let _ = std::fs::remove_file(&path);
    }

    // ===== 004 FR-403 CP=1 dispatch / decode / trace tests =====

    fn active_request_with_execution(request_id: u64, execution: ExecutionMode) -> ActiveRequest {
        let (tx, _rx) = tokio::sync::oneshot::channel();
        ActiveRequest {
            request_id,
            prompt: format!("prompt-{request_id}"),
            max_tokens: 4,
            temperature: 0.0,
            top_p: 1.0,
            prompt_ids: vec![1],
            prompt_tokens: 1,
            chunk_boundaries: vec![0, 1],
            generated_ids: vec![10],
            next_token: 10,
            next_position: 1,
            next_starter: 0,
            finish_reason: None,
            execution,
            result_tx: tx,
            stream_tx: None,
        }
    }

    #[test]
    fn execution_release_domains_ring_broadcasts_cp1_releases_only_owner() {
        assert_eq!(execution_release_domains(ExecutionMode::Ring, 3), vec![0, 1, 2]);
        assert_eq!(
            execution_release_domains(ExecutionMode::Cp1 { domain: 1 }, 3),
            vec![1]
        );
        assert!(execution_release_domains(ExecutionMode::Cp1 { domain: 5 }, 3).is_empty());
    }

    #[test]
    fn cp1_ledger_vector_charges_only_target_domain_and_releases_once() {
        let mut ledger = ActiveKvReservation::new(vec![1024, 1024]);
        let mut reserve_vec = vec![0u64; 2];
        reserve_vec[1] = 320;
        ledger.try_reserve(7, &reserve_vec).unwrap();
        // Only the owning domain's used bytes change.
        assert_eq!(ledger.used_bytes(), &[0u64, 320][..]);
        assert_eq!(ledger.reserved_bytes(7), Some(&[0u64, 320][..]));
        ledger.release(7);
        assert_eq!(ledger.used_bytes(), &[0u64, 0][..]);
        // Release is exactly-once / idempotent.
        ledger.release(7);
        assert_eq!(ledger.used_bytes(), &[0u64, 0][..]);
    }

    #[test]
    fn domain_occupancy_collects_cp1_owners_and_ring_activity() {
        let mut scheduler = BatchScheduler::new(4);
        scheduler.add_active(active_request_with_execution(
            5,
            ExecutionMode::Cp1 { domain: 1 },
        ));
        scheduler.add_active(active_request_with_execution(
            6,
            ExecutionMode::Cp1 { domain: 0 },
        ));
        let occupancy = domain_occupancy(&scheduler, 2);
        assert_eq!(occupancy.cp1_owner, vec![Some(6), Some(5)]);
        assert_eq!(occupancy.ring_active, 0);
        assert_eq!(occupancy.cp1_domains(), vec![0, 1]);
        assert!(!occupancy.ring_allowed());
        assert!(!occupancy.free_for_cp1(0));

        let mut scheduler = BatchScheduler::new(4);
        scheduler.add_active(active_request_with_execution(9, ExecutionMode::Ring));
        let occupancy = domain_occupancy(&scheduler, 2);
        assert_eq!(occupancy.cp1_owner, vec![None, None]);
        assert_eq!(occupancy.ring_active, 1);
        assert!(occupancy.ring_allowed());
        assert!(!occupancy.free_for_cp1(0));
        assert!(!occupancy.free_for_cp1(1));
    }

    #[test]
    fn trace_sink_cp1_cp_degree_zeroes_hops_and_ring_is_unchanged() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hcp_trace_cp1_test_{}.jsonl", std::process::id()));
        let mut sink = TraceSink::new(Some(path.to_string_lossy().to_string()), 24, 2);

        // CP=1 request: 1 domain, so prefill/decode hops are zero.
        sink.enqueue(21);
        sink.set_request_cp_degree(21, 1);
        sink.group_active(21, 5);
        sink.prefill_accepted(21, vec![0, 36864], 4, 3);
        sink.decode_step(&[21]);
        sink.decode_step(&[21]);
        sink.group_released(21);
        sink.complete(21, Some("length".to_string()), vec![0, 36864]);

        // Ring request in the same sink keeps layers * (domains - 1).
        sink.enqueue(22);
        sink.group_active(22, 6);
        sink.prefill_accepted(22, vec![36864, 36864], 4, 3);
        sink.decode_step(&[22]);
        sink.group_released(22);
        sink.complete(22, Some("length".to_string()), vec![36864, 36864]);

        let content = std::fs::read_to_string(&path).unwrap();
        let records: Vec<serde_json::Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["request_id"], 21);
        assert_eq!(records[0]["cp_degree"], 1);
        assert_eq!(records[0]["prefill_hops"], 0);
        assert_eq!(records[0]["decode_hops"], 0);
        assert_eq!(records[1]["request_id"], 22);
        assert_eq!(records[1]["cp_degree"], 2);
        assert_eq!(records[1]["prefill_hops"], 24);
        assert_eq!(records[1]["decode_hops"], 24);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn probe_pending_dispatch_returns_cp1_kinds_and_ring_fallback() {
        let config = test_model_config();
        let raw = [1u64, 1];
        let ledger_used = [0u64, 0];
        let worker_caps = [1u64, 1];
        let empty = DomainOccupancy::for_domains(2);
        let job = job_for_test(1);
        let profile = RequestProfile::for_job(&job, 8);
        let entry = PendingJob { job, profile };

        // CP=1 mode with an empty ledger: admissible on the lowest free domain.
        let (probe, kind) = probe_pending_dispatch(
            DispatchMode::Cp1,
            &entry,
            &ledger_used,
            &empty,
            &config,
            &worker_caps,
            &raw,
            0,
            &None,
            false,
            0,
            2,
        );
        assert_eq!(probe, PendingProbe::Admissible);
        assert_eq!(kind, Some(DispatchDecision::Cp1 { domain: 0 }));

        // An occupied domain 0 is skipped for CP=1.
        let occupied = DomainOccupancy {
            cp1_owner: vec![Some(3), None],
            ring_active: 0,
        };
        let (probe, kind) = probe_pending_dispatch(
            DispatchMode::Cp1,
            &entry,
            &[0, 0],
            &occupied,
            &config,
            &worker_caps,
            &raw,
            0,
            &None,
            false,
            0,
            2,
        );
        assert_eq!(probe, PendingProbe::Admissible);
        assert_eq!(kind, Some(DispatchDecision::Cp1 { domain: 1 }));

        // Workspace reserve alone exceeds capacity: CP=1 mode rejects with a
        // `capacity:` reason and no dispatch kind.
        let (probe, kind) = probe_pending_dispatch(
            DispatchMode::Cp1,
            &entry,
            &[0, 0],
            &empty,
            &config,
            &worker_caps,
            &raw,
            1,
            &None,
            false,
            0,
            2,
        );
        match probe {
            PendingProbe::Reject(reason) => assert!(reason.starts_with("capacity:")),
            other => panic!("expected capacity reject, got {other:?}"),
        }
        assert_eq!(kind, None);

        // Adaptive with both paths impossible: ring reason wins.
        let (probe, kind) = probe_pending_dispatch(
            DispatchMode::Adaptive,
            &entry,
            &[0, 0],
            &empty,
            &config,
            &worker_caps,
            &raw,
            1,
            &None,
            false,
            0,
            2,
        );
        match probe {
            PendingProbe::Reject(reason) => assert!(reason.starts_with("capacity:")),
            other => panic!("expected capacity reject, got {other:?}"),
        }
        assert_eq!(kind, None);

        // keep_kv is rejected under every non-ring mode before any probe.
        let mut keep_job = job_for_test(2);
        keep_job.keep_kv = true;
        let keep_profile = RequestProfile::for_job(&keep_job, 8);
        let keep_entry = PendingJob {
            job: keep_job,
            profile: keep_profile,
        };
        for mode in [DispatchMode::Cp1, DispatchMode::Adaptive] {
            let (probe, kind) = probe_pending_dispatch(
                mode,
                &keep_entry,
                &[0, 0],
                &empty,
                &config,
                &worker_caps,
                &raw,
                0,
                &None,
                false,
                0,
                2,
            );
            assert_eq!(
                probe,
                PendingProbe::Reject("keep_kv_requires_ring".to_string())
            );
            assert_eq!(kind, None);
        }
    }

    #[test]
    fn model_level_adaptive_dispatch_short_cp1_long_ring_oversize_reject() {
        // 004 S4-5 model-level evidence (NOT a physical long-prompt run):
        // M0.2 handshake-style raw capacities [8192, 6505] MiB with a
        // 6000 MiB activation reserve -> tickets [2192, 505] MiB, Qwen2-0.5B
        // geometry (24 layers, 2 kv heads, head_dim 64, bf16 -> 512 B per
        // token per layer = 12288 B per token across all layers).
        //
        // Short prompts take CP=1 on the headroom-richest domain; a 200k
        // prompt exceeds every single-domain headroom but the capacity-aware
        // ring split fits both tickets; 250k exceeds the whole ring and is
        // rejected. The physical 200k ring run is skipped because moving its
        // KV over the measured 0.1-0.2 MB/s Tailscale relay would take hours.
        let raw_capacity_mb = [8192u64, 6505];
        let reserve_mb = 6000u64;
        let tickets: Vec<u64> = raw_capacity_mb
            .iter()
            .map(|c| c - reserve_mb)
            .collect();
        assert_eq!(tickets, vec![2192, 505]);

        let mut config = test_model_config();
        config.hidden_size = 896;
        config.num_layers = 24;
        config.num_heads = 14;
        config.num_kv_heads = Some(2);
        config.intermediate_size = 4864;
        config.vocab_size = 151936;
        config.torch_dtype = Some("bfloat16".to_string());
        config.max_position_embeddings = Some(32768);
        let geom = KvGeometry {
            num_kv_heads: config.num_kv_heads(),
            head_dim: config.head_dim(),
            element_size_bytes: config.kv_element_size_bytes(),
        };
        assert_eq!(geom.head_dim, 64);
        assert_eq!(geom.bytes_per_token_per_layer().unwrap(), 512);

        let empty = DomainOccupancy::for_domains(2);
        let probe_for = |prompt_tokens: usize| {
            let mut job = job_for_test(1);
            job.max_tokens = 2;
            let profile = RequestProfile::for_job(&job, prompt_tokens);
            let entry = PendingJob { job, profile };
            probe_pending_dispatch(
                DispatchMode::Adaptive,
                &entry,
                &[0, 0],
                &empty,
                &config,
                &tickets,
                &raw_capacity_mb,
                reserve_mb,
                &None,
                true,
                0,
                2,
            )
        };

        // A 64-token prompt is CP=1 admissible on domain 0 (most headroom).
        let (probe, kind) = probe_for(64);
        assert_eq!(probe, PendingProbe::Admissible);
        assert_eq!(kind, Some(DispatchDecision::Cp1 { domain: 0 }));

        // A 200k prompt cannot fit any single domain (2.29 GiB > 2192 MiB)
        // but the capacity-aware ring split fits both tickets.
        let chunks = plan_chunk_sizes(200_000, &None, true, &tickets, 2).unwrap();
        let reservation =
            service_layer_capacities_sd(&tickets, 1, &chunks, 2, config.num_layers, &[])
                .unwrap();
        let ring_estimate = evaluate_demand(
            &raw_capacity_mb,
            &[0, 0],
            &chunks,
            &reservation,
            geom,
            reserve_mb,
        )
        .unwrap_or_else(|e| panic!("200k ring split should fit: {e}"));
        assert!(evaluate_standalone_demand(
            &raw_capacity_mb,
            &[0, 0],
            0,
            200_000,
            2,
            config.num_layers,
            &geom,
            reserve_mb,
        )
        .is_err());
        let (probe, kind) = probe_for(200_000);
        assert_eq!(probe, PendingProbe::Admissible);
        assert_eq!(kind, Some(DispatchDecision::Ring));

        // A 250k prompt exceeds the whole ring: both paths reject with the
        // ring's semantic `capacity:` reason.
        let (probe, kind) = probe_for(250_000);
        match probe {
            PendingProbe::Reject(reason) => {
                assert!(reason.starts_with("capacity: domain "), "reason={reason}");
                assert!(reason.contains("required_kv_bytes="));
                assert!(reason.contains("capacity_bytes="));
            }
            other => panic!("expected capacity reject, got {other:?}"),
        }
        assert_eq!(kind, None);

        println!(
            "[s4-5 model-level adaptive] raw={raw_capacity_mb:?} tickets={tickets:?} \
             chunks_200k={chunks:?} p_kv={:?} d_kv={:?} total_kv={:?}",
            ring_estimate.p_kv_bytes_per_domain,
            ring_estimate.d_kv_bytes_per_domain,
            ring_estimate.total_kv_bytes_per_domain,
        );
    }
}
