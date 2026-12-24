//! 【`WorkerBackend` trait — 分布式 Worker 后端抽象接口】
//!
//! 这是 HCP 的插件化核心：任何深度学习框架只要实现这个 trait，
//! 就能接入 HCP 的分布式推理网络。
//!
//! 【当前实现】
//! - `TchWorkerBackend`: 基于 tch-rs（libtorch）的默认实现
//!
//! 【未来可扩展】
//! - vLLM FFI 后端：复用 vLLM 的 CUDA kernel 和 PagedAttention
//! - TensorRT-LLM 后端：利用 NVIDIA 优化 kernel
//! - MLX 后端：Apple Silicon 原生优化
//!
//! 【设计原则】
//! - `WorkerRuntime` 负责协议、网络、事件循环（与框架无关）
//! - `WorkerBackend` 负责模型加载、forward、KV ring（与框架相关）
//! - 两者通过 trait 接口解耦，互不影响

use crate::model::transport::KvTransport;
use tch::Device;

/// 分布式 Worker 后端抽象。
///
/// 实现者只需关注：
/// 1. 如何加载模型权重
/// 2. 如何执行 prefill / decode forward
/// 3. 如何在 forward 过程中通过已设置的 transports 完成 KV ring 交换
///
/// 协议层（序列化、网络、事件循环）由 `WorkerRuntime` 处理。
pub trait WorkerBackend: Send {
    /// 为每层设置 KV ring 传输通道。
    ///
    /// `WorkerRuntime` 在网络初始化完成后调用此方法，将 per-layer transports
    /// 传给后端。后端负责将这些 transport 绑定到对应的 attention layer。
    ///
    /// 对于 `TchWorkerBackend`，此方法内部调用 `model.setup_distributed_domain()`。
    /// 对于外部框架后端，此方法可以将 transports 存储起来供后续 forward 使用。
    fn setup_kv_transports(&mut self, transports: Vec<Box<dyn KvTransport>>);

    /// 执行 prefill forward。
    ///
    /// 后端 MUST 使用 `setup_kv_transports` 阶段传入的 transports 完成 KV ring 交换
    ///（当 num_domains > 1 时），使输出在数学上等价于全量 attention。
    ///
    /// # Arguments
    /// - `chunk`: token ID 列表，本 domain 负责的 prompt 分片
    /// - `seq_offset`: 本 chunk 在全局序列中的起始位置
    /// - `position_ids`: 可选的非连续全局位置（Striped/ZigZag 策略使用）。
    ///   为 None 时后端按 [seq_offset, seq_offset+1, ...) 构造位置。
    ///
    /// # Returns
    /// - `last_logits`: 最后一个 token 的 logits（`Vec<f32>`，长度 = vocab_size）
    /// - `global_seq_len`: 当前全局序列总长度
    fn prefill(
        &mut self,
        chunk: &[i64],
        seq_offset: usize,
        position_ids: Option<&[i64]>,
    ) -> Result<(Vec<f32>, usize), String>;

    /// 执行单 token decode forward。
    ///
    /// 同 `prefill`，后端 MUST 使用已设置的 transports 完成 KV ring 交换。
    ///
    /// # Arguments
    /// - `token`: 当前要解码的 token ID
    ///
    /// # Returns
    /// - `logits`: `Vec<f32>`，长度 = vocab_size
    fn decode(&mut self, token: i64) -> Result<Vec<f32>, String>;

    /// 【请求感知的 prefill】支持多请求隔离的 prefill。
    ///
    /// 默认实现调用 `prefill()`（向后兼容单请求后端）。
    /// 多请求后端应 override 此方法来为每个 request_id 创建独立的 KV cache。
    fn prefill_request(
        &mut self,
        _request_id: u64,
        chunk: &[i64],
        seq_offset: usize,
        position_ids: Option<&[i64]>,
    ) -> Result<(Vec<f32>, usize), String> {
        self.prefill(chunk, seq_offset, position_ids)
    }

    /// Request-aware prefill with an optional per-layer local KV reservation.
    ///
    /// Backends without reservation-backed storage keep their existing behavior.
    fn prefill_request_with_reservation(
        &mut self,
        request_id: u64,
        chunk: &[i64],
        seq_offset: usize,
        position_ids: Option<&[i64]>,
        _layer_kv_capacities: Option<&[usize]>,
    ) -> Result<(Vec<f32>, usize), String> {
        self.prefill_request(request_id, chunk, seq_offset, position_ids)
    }

    /// 【请求感知的 decode】支持多请求隔离的 decode。
    ///
    /// 默认实现调用 `decode()`（向后兼容单请求后端）。
    fn decode_request(&mut self, _request_id: u64, token: i64) -> Result<Vec<f32>, String> {
        self.decode(token)
    }

    /// 004: request-aware standalone CP=1 prefill (no KV ring exchange).
    ///
    /// The full prompt runs on a single domain with expected-domains = 1.
    /// Default implementation fails closed: backends that cannot execute
    /// standalone requests must never silently fall back to ring exchange.
    fn standalone_prefill_request(
        &mut self,
        request_id: u64,
        chunk: &[i64],
        seq_offset: usize,
        position_ids: Option<&[i64]>,
        _layer_kv_capacities: Option<&[usize]>,
    ) -> Result<(Vec<f32>, usize), String> {
        let _ = (request_id, chunk, seq_offset, position_ids);
        Err("standalone CP=1 prefill is not supported by this backend".to_string())
    }

    /// 004: request-aware standalone CP=1 single-token decode (no ring exchange).
    ///
    /// Default implementation fails closed for the same reason as
    /// `standalone_prefill_request`.
    fn standalone_decode_request(&mut self, request_id: u64, token: i64) -> Result<Vec<f32>, String> {
        let _ = (request_id, token);
        Err("standalone CP=1 decode is not supported by this backend".to_string())
    }

    /// 执行 batch decode forward（多个请求同时解码）。
    ///
    /// 默认实现是逐个调用 `decode_request()`。后端可以 override 此方法来提供
    /// 真正的 kernel-level batching（如 PagedAttention）。
    ///
    /// # Arguments
    /// - `request_tokens`: (request_id, token) 列表
    ///
    /// # Returns
    /// - `request_logits`: (request_id, logits) 列表
    fn decode_batch(
        &mut self,
        request_tokens: &[(u64, i64)],
    ) -> Result<Vec<(u64, Vec<f32>)>, String> {
        let mut results = Vec::with_capacity(request_tokens.len());
        for &(request_id, token) in request_tokens {
            let logits = self.decode_request(request_id, token)?;
            results.push((request_id, logits));
        }
        Ok(results)
    }

    /// 【请求感知的 global_seq_len 同步】
    ///
    /// 默认实现调用 `sync_global_seq_len()`。
    fn sync_global_seq_len_for_request(&mut self, _request_id: u64, len: usize) {
        self.sync_global_seq_len(len);
    }

    /// 释放已完成请求的 per-request 状态（KV cache、past_key_values 等）。
    ///
    /// Coordinator 在请求完成（EOS 或 max_tokens）后调用此方法，
    /// 防止长时间运行服务时内存无限增长。
    ///
    /// 默认实现为空（向后兼容单请求后端）。
    fn release_request(&mut self, _request_id: u64) {}

    /// 同步全局序列长度（coordinator 广播）。
    ///
    /// 在 prefill 完成后，coordinator 会取所有 worker 的 `global_seq_len` 最大值，
    /// 然后广播给所有 worker。后端需要更新内部状态以确保 decode 阶段
    /// position_ids 和 causal mask 使用正确的全局位置。
    fn sync_global_seq_len(&mut self, len: usize);

    /// experimental: route-B stationary continuation driver (phase-2 node 2c).
    ///
    /// Drives one m>1 stationary continuation segment through the self-driving
    /// ring on this worker. Returns the last-position logits on the final
    /// finisher domain, `None` on every other domain.
    ///
    /// 默认实现返回错误：没有 reserved positioned KV 驱动的后端保持既有行为。
    fn run_stationary_continuation(
        &mut self,
        request_id: u64,
        tokens: &[i64],
        position_ids: &[i64],
        capacity_tickets: &[u64],
        starter_domain: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        let _ = (
            request_id,
            tokens,
            position_ids,
            capacity_tickets,
            starter_domain,
        );
        Err("stationary continuation not supported by this backend".to_string())
    }

    /// experimental: mainline per-token self-driving decode step.
    ///
    /// Drives one token through every layer as a single packet with per-layer
    /// frozen assignees; returns the logits on the final finisher domain,
    /// `None` elsewhere. Default returns an error (backends without reserved
    /// positioned KV keep their existing decode behavior).
    fn decode_stationary_step(
        &mut self,
        request_id: u64,
        token: i64,
        position: i64,
        capacity_tickets: &[u64],
        starter_domain: usize,
        token_offset: usize,
        decode_horizon: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        let _ = (
            request_id,
            token,
            position,
            capacity_tickets,
            starter_domain,
            token_offset,
            decode_horizon,
        );
        Err("stationary decode not supported by this backend".to_string())
    }

    /// 上报本节点的可用计算资源（显存或内存），单位 MB。
    ///
    /// Coordinator 用此信息做 capacity-aware 分片。
    fn capacity_mb(&self) -> u64;

    /// 模型层数。
    ///
    /// `WorkerRuntime` 用此值创建正确数量的 per-layer QUIC streams。
    fn num_layers(&self) -> usize;

    /// 后端使用的计算设备。
    ///
    /// `WorkerRuntime` 用此值在反序列化 peer KV tensor 时指定目标设备。
    fn device(&self) -> Device;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubBackend;

    impl WorkerBackend for StubBackend {
        fn setup_kv_transports(&mut self, _transports: Vec<Box<dyn KvTransport>>) {}

        fn prefill(
            &mut self,
            _chunk: &[i64],
            _seq_offset: usize,
            _position_ids: Option<&[i64]>,
        ) -> Result<(Vec<f32>, usize), String> {
            Err("stub prefill".to_string())
        }

        fn decode(&mut self, _token: i64) -> Result<Vec<f32>, String> {
            Err("stub decode".to_string())
        }

        fn sync_global_seq_len(&mut self, _len: usize) {}

        fn capacity_mb(&self) -> u64 {
            0
        }

        fn num_layers(&self) -> usize {
            1
        }

        fn device(&self) -> Device {
            Device::Cpu
        }
    }

    #[test]
    fn standalone_defaults_fail_closed() {
        let mut backend = StubBackend;
        let err = backend
            .standalone_prefill_request(1, &[1, 2], 0, None, None)
            .unwrap_err();
        assert!(err.contains("standalone CP=1 prefill"), "unexpected: {err}");
        let err = backend.standalone_decode_request(1, 7).unwrap_err();
        assert!(err.contains("standalone CP=1 decode"), "unexpected: {err}");
    }
}
