//! 【Continuous Batching 调度器 — Coordinator 侧】
//!
//! 负责管理请求生命周期和迭代调度：
//! - `pending` 队列：等待 prefill 的请求
//! - `active` 池：已完成 prefill，正在 decode batch 中的请求
//! - 每次 iteration 可以：prefill 新请求（如果 batch 未满）+ decode 所有 active 请求
//!
//! Phase 1 简化策略（Prefill-Then-Decode）：
//! - 不支持 mixed batching（prefill 和 decode 不混合在同一个 worker forward 中）
//! - 新请求串行 prefill，prefill 完成后加入 active decode pool
//! - 所有 active 请求每 iteration 一起发送 DecodeBatch
//! - 完成的请求立即移出，不影响其他请求

use crate::api::types::{InferenceJob, InferenceResult};
use crate::distributed::policy::PendingView;
use std::collections::{HashMap, VecDeque};

/// 004 FR-403: 请求的执行路径（整环 ring 或单域 CP=1）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// 常规多域 ring 执行（prefill 分片 + 自驱动 decode）。
    Ring,
    /// 004: 单域 CP=1 standalone 执行；`domain` 为该请求独占的域索引。
    Cp1 { domain: u64 },
}

impl Default for ExecutionMode {
    fn default() -> Self {
        ExecutionMode::Ring
    }
}

/// 一个处于 decode batch 中的活跃请求。
pub struct ActiveRequest {
    pub request_id: u64,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,

    /// Tokenized prompt IDs。
    pub prompt_ids: Vec<i64>,
    pub prompt_tokens: usize,

    /// Chunk boundaries for distributed prefill。
    /// `chunk_boundaries[i]` = start index of domain i's chunk。
    /// Length = num_domains + 1 (last element = prompt_tokens)。
    pub chunk_boundaries: Vec<usize>,

    /// 已生成的 token IDs。
    pub generated_ids: Vec<u32>,
    /// 下一步要发送给 worker 的 token（上一步采样结果）。
    pub next_token: i64,
    /// 下一个 decode token 的全局位置（mainline self-driving decode 需要显式 position）。
    pub next_position: i64,
    /// 下一个 self-driving decode step 的 starter domain（finisher 轮转）。
    pub next_starter: usize,
    /// 完成原因（None = 还在生成）。
    pub finish_reason: Option<String>,

    /// 执行路径：ring 或 CP=1 单域（004 FR-403）。
    pub execution: ExecutionMode,

    /// 结果回传通道（非 streaming）。
    pub result_tx: tokio::sync::oneshot::Sender<InferenceResult>,
    /// Streaming chunk 回传通道（streaming 模式下）。
    pub stream_tx: Option<tokio::sync::mpsc::UnboundedSender<crate::api::types::StreamChunk>>,
}

/// 调度器记录的 pending 请求画像（003 FR-304）。
///
/// `enqueue_seq` 与 `enqueued_ms` 由 [`BatchScheduler::enqueue_with_profile`]
/// 盖章，确保序号单调、画像元数据与 job 一致。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestProfile {
    pub request_id: u64,
    pub prompt_tokens: usize,
    pub max_tokens: usize,
    pub slo_ttft_ms: Option<u64>,
    pub slo_tpot_ms: Option<u64>,
    pub enqueue_seq: u64,
    pub enqueued_ms: u64,
}

impl RequestProfile {
    /// 从 job 构造画像；`prompt_tokens` 由调用方（tokenizer）提供。
    /// `enqueue_seq`/`enqueued_ms` 此处为占位 0，入队时由调度器覆盖。
    pub fn for_job(job: &InferenceJob, prompt_tokens: usize) -> Self {
        Self {
            request_id: job.request_id,
            prompt_tokens,
            max_tokens: job.max_tokens,
            slo_ttft_ms: job.slo_ttft_ms,
            slo_tpot_ms: job.slo_tpot_ms,
            enqueue_seq: 0,
            enqueued_ms: 0,
        }
    }

    /// 转为策略层只读视图；`waited_ms` 用饱和减法避免时钟回退下溢。
    pub fn to_view(&self, now_ms: u64, admissible_now: bool) -> PendingView {
        PendingView {
            request_id: self.request_id,
            prompt_tokens: self.prompt_tokens,
            max_tokens: self.max_tokens,
            slo_ttft_ms: self.slo_ttft_ms,
            slo_tpot_ms: self.slo_tpot_ms,
            enqueue_seq: self.enqueue_seq,
            enqueue_ms: self.enqueued_ms,
            waited_ms: now_ms.saturating_sub(self.enqueued_ms),
            admissible_now,
        }
    }
}

/// pending 队列条目：job 本体 + 调度画像。
pub struct PendingJob {
    pub job: InferenceJob,
    pub profile: RequestProfile,
}

/// Batch 调度器。
///
/// 调度策略（Phase 1）：
/// - 固定 `max_batch_size`
/// - 新请求从 `pending` 移动到 `active` 需要经过 prefill（串行）
/// - 每次 iteration 对所有 active 请求发送 DecodeBatch
/// - 请求完成后立即从 active 移出
pub struct BatchScheduler {
    /// 等待 prefill 的请求队列（job + 调度画像）。
    pending: VecDeque<PendingJob>,
    /// 下一个入队请求将获得的全局序号（wrapping 防溢出 panic）。
    next_enqueue_seq: u64,
    /// 当前 decode batch 中的活跃请求。
    active: HashMap<u64, ActiveRequest>,
    /// Batch 最大容量。
    max_batch_size: usize,
}

impl BatchScheduler {
    pub fn new(max_batch_size: usize) -> Self {
        Self {
            pending: VecDeque::new(),
            next_enqueue_seq: 0,
            active: HashMap::new(),
            max_batch_size: max_batch_size.max(1),
        }
    }

    /// 下一个入队请求将获得的 `enqueue_seq`（不改状态）。
    pub fn next_enqueue_seq(&self) -> u64 {
        self.next_enqueue_seq
    }

    /// 将新请求加入 pending 队列（无画像兼容入口）。
    ///
    /// `prompt_tokens` 记 0、`enqueued_ms` 记 0，其余画像字段取自 job，
    /// `enqueue_seq` 仍正常盖章。带 tokenizer 画像的入口见
    /// [`BatchScheduler::enqueue_with_profile`]。
    pub fn enqueue(&mut self, job: InferenceJob) {
        let profile = RequestProfile::for_job(&job, 0);
        self.enqueue_with_profile(job, profile, 0);
    }

    /// 带画像入队：以 job 为准覆盖 `request_id/max_tokens/slo_*`，
    /// 由调度器盖章 `enqueue_seq`/`enqueued_ms`，保留调用方给出的
    /// `prompt_tokens`。
    pub fn enqueue_with_profile(
        &mut self,
        job: InferenceJob,
        mut profile: RequestProfile,
        now_ms: u64,
    ) {
        profile.request_id = job.request_id;
        profile.max_tokens = job.max_tokens;
        profile.slo_ttft_ms = job.slo_ttft_ms;
        profile.slo_tpot_ms = job.slo_tpot_ms;
        profile.enqueue_seq = self.next_enqueue_seq;
        profile.enqueued_ms = now_ms;
        self.next_enqueue_seq = self.next_enqueue_seq.wrapping_add(1);
        self.pending.push_back(PendingJob { job, profile });
    }

    /// 是否还可以接纳新请求到 active batch。
    pub fn can_admit(&self) -> bool {
        self.active.len() < self.max_batch_size
    }

    /// 004 FR-404: active batch 还可接纳的新请求数（批量 CP=1 选域上限）。
    pub fn remaining_capacity(&self) -> usize {
        self.max_batch_size.saturating_sub(self.active.len())
    }

    /// 尝试从 pending 队列中取出一个请求（如果 batch 未满）。
    pub fn try_dequeue_pending(&mut self) -> Option<InferenceJob> {
        if self.can_admit() {
            self.pending.pop_front().map(|entry| entry.job)
        } else {
            None
        }
    }

    /// 同 `try_dequeue_pending`，但保留调度画像（供策略/组生命周期路径使用）。
    pub fn try_dequeue_pending_entry(&mut self) -> Option<PendingJob> {
        if self.can_admit() {
            self.pending.pop_front()
        } else {
            None
        }
    }

    /// 只读访问 pending 队列条目（按入队顺序，`index` 与策略视图一致）。
    pub fn pending_entries(&self) -> &VecDeque<PendingJob> {
        &self.pending
    }

    /// 按策略选中的索引移除并返回 pending 条目；越界返回 `None`（fail-closed）。
    pub fn remove_pending(&mut self, index: usize) -> Option<PendingJob> {
        self.pending.remove(index)
    }

    /// 构造策略层视图；`admissible_now` 默认全部为 false，由调用方准入探测后覆盖。
    pub fn pending_profile_view(&self, now_ms: u64) -> Vec<PendingView> {
        self.pending
            .iter()
            .map(|entry| entry.profile.to_view(now_ms, false))
            .collect()
    }

    /// 构造策略层视图并带入每条 pending 的准入探测结果；缺失的标记按
    /// false 处理（fail-closed，不能凭空接纳）。
    pub fn pending_profile_view_with_admissible(
        &self,
        now_ms: u64,
        admissible_now: &[bool],
    ) -> Vec<PendingView> {
        self.pending
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let admissible = admissible_now.get(index).copied().unwrap_or(false);
                entry.profile.to_view(now_ms, admissible)
            })
            .collect()
    }

    /// 将一个已完成 prefill 的请求加入 active pool。
    pub fn add_active(&mut self, req: ActiveRequest) {
        self.active.insert(req.request_id, req);
    }

    /// Active decode batch 是否为空。
    pub fn active_is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Pending 队列是否为空。
    pub fn pending_is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Active batch 中的请求数量。
    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    /// 获取所有 active 请求的 ID 列表。
    pub fn active_request_ids(&self) -> Vec<u64> {
        self.active.keys().copied().collect()
    }

    /// 获取指定 active 请求的可变引用。
    pub fn get_active_mut(&mut self, request_id: u64) -> Option<&mut ActiveRequest> {
        self.active.get_mut(&request_id)
    }

    /// 从 active pool 中移除一个请求（通常是因为它已完成）。
    pub fn remove_active(&mut self, request_id: u64) -> Option<ActiveRequest> {
        self.active.remove(&request_id)
    }

    /// 是否还有工作要做（active 或 pending 不为空）。
    pub fn has_work(&self) -> bool {
        !self.active_is_empty() || !self.pending_is_empty()
    }

    /// 只读访问 active 请求。
    pub fn active_requests(&self) -> &HashMap<u64, ActiveRequest> {
        &self.active
    }

    /// 可变访问 active 请求。
    pub fn active_requests_mut(&mut self) -> &mut HashMap<u64, ActiveRequest> {
        &mut self.active
    }

    /// Pending 队列长度。
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::policy::{FcfsPolicy, PolicyDecision, SchedulingPolicy, SchedulingView};

    fn make_job(request_id: u64) -> InferenceJob {
        let (tx, _rx) = tokio::sync::oneshot::channel();
        InferenceJob {
            request_id,
            prompt: format!("prompt-{request_id}"),
            max_tokens: 10,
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

    fn make_job_with_slo(
        request_id: u64,
        slo_ttft_ms: Option<u64>,
        slo_tpot_ms: Option<u64>,
    ) -> InferenceJob {
        let mut job = make_job(request_id);
        job.slo_ttft_ms = slo_ttft_ms;
        job.slo_tpot_ms = slo_tpot_ms;
        job
    }

    #[test]
    fn test_scheduler_enqueue_and_dequeue() {
        let mut scheduler = BatchScheduler::new(2);
        scheduler.enqueue(make_job(1));
        scheduler.enqueue(make_job(2));
        scheduler.enqueue(make_job(3));

        assert_eq!(scheduler.pending_count(), 3);
        assert!(scheduler.can_admit());

        let job1 = scheduler.try_dequeue_pending().unwrap();
        assert_eq!(job1.request_id, 1);
        assert_eq!(scheduler.pending_count(), 2);
    }

    #[test]
    fn test_scheduler_max_batch_size() {
        let mut scheduler = BatchScheduler::new(2);

        // Admit 2 requests into active
        scheduler.enqueue(make_job(1));
        scheduler.enqueue(make_job(2));
        scheduler.enqueue(make_job(3));

        let j1 = scheduler.try_dequeue_pending().unwrap();
        // Simulate prefill completion — add j1 to active immediately
        let (tx1, _rx1) = tokio::sync::oneshot::channel();
        scheduler.add_active(ActiveRequest {
            request_id: j1.request_id,
            prompt: j1.prompt,
            max_tokens: j1.max_tokens,
            temperature: j1.temperature,
            top_p: j1.top_p,
            prompt_ids: vec![1, 2, 3],
            prompt_tokens: 3,
            chunk_boundaries: vec![0, 3],
            generated_ids: vec![42],
            next_token: 42,
            next_position: 0,
            next_starter: 0,
            finish_reason: None,
            result_tx: tx1,
            stream_tx: None,
            execution: ExecutionMode::Ring,
        });

        let j2 = scheduler.try_dequeue_pending().unwrap();
        // Add j2 to active — now batch is full
        let (tx2, _rx2) = tokio::sync::oneshot::channel();
        scheduler.add_active(ActiveRequest {
            request_id: j2.request_id,
            prompt: "p2".to_string(),
            max_tokens: 10,
            temperature: 0.0,
            top_p: 1.0,
            prompt_ids: vec![4, 5],
            prompt_tokens: 2,
            chunk_boundaries: vec![0, 2],
            generated_ids: vec![99],
            next_token: 99,
            next_position: 0,
            next_starter: 0,
            finish_reason: None,
            result_tx: tx2,
            stream_tx: None,
            execution: ExecutionMode::Ring,
        });

        assert_eq!(scheduler.active_len(), 2);
        assert!(!scheduler.can_admit());
        assert!(scheduler.try_dequeue_pending().is_none()); // batch full

        // Remove one — now we can admit again
        scheduler.remove_active(j1.request_id);
        assert_eq!(scheduler.active_len(), 1);
        assert!(scheduler.can_admit());

        // Third job can now be dequeued
        let j3 = scheduler.try_dequeue_pending().unwrap();
        assert_eq!(j3.request_id, 3);
    }

    #[test]
    fn test_scheduler_has_work() {
        let mut scheduler = BatchScheduler::new(2);
        assert!(!scheduler.has_work());

        scheduler.enqueue(make_job(1));
        assert!(scheduler.has_work());

        let j = scheduler.try_dequeue_pending().unwrap();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        scheduler.add_active(ActiveRequest {
            request_id: j.request_id,
            prompt: j.prompt,
            max_tokens: j.max_tokens,
            temperature: j.temperature,
            top_p: j.top_p,
            prompt_ids: vec![1],
            prompt_tokens: 1,
            chunk_boundaries: vec![0, 1],
            generated_ids: vec![10],
            next_token: 10,
            next_position: 0,
            next_starter: 0,
            finish_reason: None,
            result_tx: tx,
            stream_tx: None,
            execution: ExecutionMode::Ring,
        });
        assert!(scheduler.has_work());

        scheduler.remove_active(j.request_id);
        assert!(!scheduler.has_work());
    }

    #[test]
    fn test_scheduler_dynamic_batch_size() {
        let mut scheduler = BatchScheduler::new(2);

        // Enqueue 3 jobs
        scheduler.enqueue(make_job(1));
        scheduler.enqueue(make_job(2));
        scheduler.enqueue(make_job(3));

        // Admit 2 into active (batch full)
        let j1 = scheduler.try_dequeue_pending().unwrap();
        let (tx1, _rx1) = tokio::sync::oneshot::channel();
        scheduler.add_active(ActiveRequest {
            request_id: j1.request_id,
            prompt: j1.prompt,
            max_tokens: j1.max_tokens,
            temperature: j1.temperature,
            top_p: j1.top_p,
            prompt_ids: vec![1],
            prompt_tokens: 1,
            chunk_boundaries: vec![0, 1],
            generated_ids: vec![10],
            next_token: 100,
            next_position: 0,
            next_starter: 0,
            finish_reason: None,
            result_tx: tx1,
            stream_tx: None,
            execution: ExecutionMode::Ring,
        });

        let j2 = scheduler.try_dequeue_pending().unwrap();
        let (tx2, _rx2) = tokio::sync::oneshot::channel();
        scheduler.add_active(ActiveRequest {
            request_id: j2.request_id,
            prompt: j2.prompt,
            max_tokens: j2.max_tokens,
            temperature: j2.temperature,
            top_p: j2.top_p,
            prompt_ids: vec![2],
            prompt_tokens: 1,
            chunk_boundaries: vec![0, 1],
            generated_ids: vec![20],
            next_token: 200,
            next_position: 0,
            next_starter: 0,
            finish_reason: None,
            result_tx: tx2,
            stream_tx: None,
            execution: ExecutionMode::Ring,
        });

        assert_eq!(scheduler.active_len(), 2);
        assert!(!scheduler.can_admit());
        assert!(scheduler.try_dequeue_pending().is_none()); // batch full

        // Simulate iteration: collect tokens from all active requests
        let tokens: Vec<(u64, i64)> = scheduler
            .active_requests()
            .values()
            .map(|req| (req.request_id, req.next_token))
            .collect();
        assert_eq!(tokens.len(), 2);
        assert!(tokens.iter().any(|(id, _)| *id == 1));
        assert!(tokens.iter().any(|(id, _)| *id == 2));

        // Request 1 completes — remove it
        scheduler.remove_active(1);
        assert_eq!(scheduler.active_len(), 1);
        assert!(scheduler.can_admit());

        // Now job 3 can be admitted
        let j3 = scheduler.try_dequeue_pending().unwrap();
        assert_eq!(j3.request_id, 3);
        let (tx3, _rx3) = tokio::sync::oneshot::channel();
        scheduler.add_active(ActiveRequest {
            request_id: j3.request_id,
            prompt: j3.prompt,
            max_tokens: j3.max_tokens,
            temperature: j3.temperature,
            top_p: j3.top_p,
            prompt_ids: vec![3],
            prompt_tokens: 1,
            chunk_boundaries: vec![0, 1],
            generated_ids: vec![30],
            next_token: 300,
            next_position: 0,
            next_starter: 0,
            finish_reason: None,
            result_tx: tx3,
            stream_tx: None,
            execution: ExecutionMode::Ring,
        });

        assert_eq!(scheduler.active_len(), 2);
        assert!(!scheduler.can_admit());

        // Verify active request IDs
        let ids = scheduler.active_request_ids();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&2));
        assert!(ids.contains(&3));
    }

    #[test]
    fn test_scheduler_active_requests_mut() {
        let mut scheduler = BatchScheduler::new(2);
        scheduler.enqueue(make_job(1));

        let j = scheduler.try_dequeue_pending().unwrap();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        scheduler.add_active(ActiveRequest {
            request_id: j.request_id,
            prompt: j.prompt,
            max_tokens: j.max_tokens,
            temperature: j.temperature,
            top_p: j.top_p,
            prompt_ids: vec![1],
            prompt_tokens: 1,
            chunk_boundaries: vec![0, 1],
            generated_ids: vec![10],
            next_token: 100,
            next_position: 0,
            next_starter: 0,
            finish_reason: None,
            result_tx: tx,
            stream_tx: None,
            execution: ExecutionMode::Ring,
        });

        // Modify next_token via mutable access
        if let Some(req) = scheduler.get_active_mut(1) {
            req.next_token = 999;
            req.generated_ids.push(42);
        }

        let req = scheduler.get_active_mut(1).unwrap();
        assert_eq!(req.next_token, 999);
        assert_eq!(req.generated_ids, vec![10, 42]);
    }

    #[test]
    fn test_enqueue_with_profile_stamps_seq_and_timestamp() {
        let mut scheduler = BatchScheduler::new(2);
        assert_eq!(scheduler.next_enqueue_seq(), 0);

        let mut job1 = make_job_with_slo(11, Some(250), Some(40));
        job1.max_tokens = 10;
        let mut profile1 = RequestProfile::for_job(&job1, 42);
        // Stale metadata passed by the caller must be overwritten from the job,
        // while the caller-computed prompt_tokens is preserved.
        profile1.request_id = 999;
        profile1.max_tokens = 999;
        profile1.slo_ttft_ms = None;
        profile1.slo_tpot_ms = None;
        profile1.enqueue_seq = 777;
        profile1.enqueued_ms = 999_999;
        scheduler.enqueue_with_profile(job1, profile1, 1_000);

        let job2 = make_job(12);
        let profile2 = RequestProfile::for_job(&job2, 7);
        scheduler.enqueue_with_profile(job2, profile2, 2_500);

        assert_eq!(scheduler.next_enqueue_seq(), 2);
        assert_eq!(scheduler.pending_count(), 2);
        let entries = scheduler.pending_entries();
        assert_eq!(entries[0].job.request_id, 11);
        assert_eq!(entries[0].profile.request_id, 11);
        assert_eq!(entries[0].profile.prompt_tokens, 42);
        assert_eq!(entries[0].profile.max_tokens, 10);
        assert_eq!(entries[0].profile.slo_ttft_ms, Some(250));
        assert_eq!(entries[0].profile.slo_tpot_ms, Some(40));
        assert_eq!(entries[0].profile.enqueue_seq, 0);
        assert_eq!(entries[0].profile.enqueued_ms, 1_000);
        assert_eq!(entries[1].job.request_id, 12);
        assert_eq!(entries[1].profile.request_id, 12);
        assert_eq!(entries[1].profile.prompt_tokens, 7);
        assert_eq!(entries[1].profile.enqueue_seq, 1);
        assert_eq!(entries[1].profile.enqueued_ms, 2_500);
    }

    #[test]
    fn test_pending_profile_view_uses_admissible_flags_and_waited_ms() {
        let mut scheduler = BatchScheduler::new(2);
        let mut j1 = make_job_with_slo(1, Some(100), None);
        j1.max_tokens = 5;
        let p1 = RequestProfile::for_job(&j1, 120);
        scheduler.enqueue_with_profile(j1, p1, 1_000);
        let mut j2 = make_job_with_slo(2, None, Some(20));
        j2.max_tokens = 8;
        let p2 = RequestProfile::for_job(&j2, 60);
        scheduler.enqueue_with_profile(j2, p2, 1_500);

        // Default view marks everything inadmissible (fail-closed).
        let default_view = scheduler.pending_profile_view(1_400);
        assert_eq!(default_view.len(), 2);
        assert!(default_view.iter().all(|p| !p.admissible_now));
        assert_eq!(default_view[0].waited_ms, 400);
        // Clock rollback/saturating guard: enqueued at 1500, now 1400 -> 0.
        assert_eq!(default_view[1].waited_ms, 0);

        // Missing flags default to false; present flags are reflected.
        let view = scheduler.pending_profile_view_with_admissible(1_400, &[true]);
        assert!(view[0].admissible_now);
        assert!(!view[1].admissible_now);
        assert_eq!(view[0].request_id, 1);
        assert_eq!(view[0].prompt_tokens, 120);
        assert_eq!(view[0].max_tokens, 5);
        assert_eq!(view[0].slo_ttft_ms, Some(100));
        assert_eq!(view[0].slo_tpot_ms, None);
        assert_eq!(view[0].enqueue_seq, 0);
        assert_eq!(view[0].enqueue_ms, 1_000);
        assert_eq!(view[1].request_id, 2);
        assert_eq!(view[1].slo_tpot_ms, Some(20));
        assert_eq!(view[1].enqueue_seq, 1);

        let empty = BatchScheduler::new(1);
        assert!(empty.pending_profile_view(0).is_empty());
        assert!(empty.pending_profile_view_with_admissible(0, &[true]).is_empty());
    }

    #[test]
    fn test_remove_pending_selected_index_preserves_order_and_handles_oob() {
        let mut scheduler = BatchScheduler::new(2);
        for id in [1u64, 2, 3] {
            let job = make_job(id);
            let profile = RequestProfile::for_job(&job, id as usize * 10);
            scheduler.enqueue_with_profile(job, profile, id * 1_000);
        }

        let removed = scheduler.remove_pending(1).expect("index 1 must exist");
        assert_eq!(removed.job.request_id, 2);
        assert_eq!(removed.profile.prompt_tokens, 20);
        assert_eq!(scheduler.pending_count(), 2);
        let remaining: Vec<u64> = scheduler
            .pending_entries()
            .iter()
            .map(|e| e.job.request_id)
            .collect();
        assert_eq!(remaining, vec![1, 3]);

        assert!(scheduler.remove_pending(5).is_none());
        assert_eq!(scheduler.pending_count(), 2);
    }

    #[test]
    fn test_enqueue_legacy_still_uses_fcfs_queue_with_zero_profile() {
        let mut scheduler = BatchScheduler::new(2);
        scheduler.enqueue(make_job(7));
        assert_eq!(scheduler.pending_count(), 1);
        let entry = &scheduler.pending_entries()[0];
        assert_eq!(entry.job.request_id, 7);
        assert_eq!(entry.profile.request_id, 7);
        assert_eq!(entry.profile.prompt_tokens, 0);
        assert_eq!(entry.profile.enqueued_ms, 0);
        assert_eq!(entry.profile.enqueue_seq, 0);
        assert_eq!(scheduler.next_enqueue_seq(), 1);

        let job = scheduler.try_dequeue_pending().unwrap();
        assert_eq!(job.request_id, 7);
        assert_eq!(scheduler.pending_count(), 0);
    }

    #[test]
    fn test_try_dequeue_pending_entry_returns_profile_and_respects_capacity() {
        let mut scheduler = BatchScheduler::new(1);
        let job = make_job_with_slo(5, Some(10), None);
        let profile = RequestProfile::for_job(&job, 33);
        scheduler.enqueue_with_profile(job, profile, 500);

        let entry = scheduler
            .try_dequeue_pending_entry()
            .expect("entry must dequeue");
        assert_eq!(entry.job.request_id, 5);
        assert_eq!(entry.profile.prompt_tokens, 33);
        assert_eq!(entry.profile.enqueue_seq, 0);
        assert_eq!(entry.profile.enqueued_ms, 500);
        assert!(scheduler.try_dequeue_pending_entry().is_none());
    }

    #[test]
    fn test_scheduler_pending_view_feeds_policy_selection() {
        let mut scheduler = BatchScheduler::new(2);
        for id in [1u64, 2] {
            let job = make_job(id);
            let profile = RequestProfile::for_job(&job, 10);
            scheduler.enqueue_with_profile(job, profile, 100);
        }

        // Head inadmissible -> FCFS waits even though index 1 is admissible.
        let blocked = SchedulingView::new(
            250,
            scheduler.pending_profile_view_with_admissible(250, &[false, true]),
        );
        assert_eq!(FcfsPolicy.select(&blocked), PolicyDecision::Wait);

        // Head admissible -> FCFS admits index 0.
        let open = SchedulingView::new(
            250,
            scheduler.pending_profile_view_with_admissible(250, &[true, true]),
        );
        assert_eq!(FcfsPolicy.select(&open), PolicyDecision::Admit { index: 0 });
    }
}
