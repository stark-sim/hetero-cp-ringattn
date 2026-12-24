//! 【调度策略接口与策略实现（003 FR-304）】
//!
//! Pure-logic scheduling policy layer: no QUIC, worker, or wall-clock access.
//! The coordinator snapshots the pending queue into a [`SchedulingView`]
//! (with per-entry `admissible_now` flags produced by the admission probe),
//! calls [`SchedulingPolicy::select`], and executes the returned decision:
//!
//! - `PolicyDecision::Admit { index }` → dequeue and prefill that pending entry.
//! - `PolicyDecision::Wait` → do not prefill in this iteration.
//!
//! Contract shared by all policies:
//! - Only entries with `admissible_now == true` may be admitted.
//! - Selection is deterministic; ties break by `enqueue_seq`, then index.
//! - An empty pending view always yields `Wait`.
//!
//! Implemented policies:
//! - [`FcfsPolicy`]: head-of-line baseline — only the queue head is eligible,
//!   and an inadmissible head blocks the whole queue (`Wait`).
//! - [`CapacityGreedyPolicy`]: among admissible entries, pick the largest KV
//!   demand (`prompt_tokens + max_tokens`), skipping around a blocked head.
//! - [`SloAwarePolicy`]: entries with SLO hints first, ordered by absolute
//!   TTFT deadline (`enqueue_ms + slo_ttft_ms`), then TPOT-only entries by
//!   predicted decode time (`max_tokens * slo_tpot_ms`), then no-SLO entries
//!   by FCFS.

/// Read-only snapshot of one pending request handed to a policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingView {
    pub request_id: u64,
    pub prompt_tokens: usize,
    pub max_tokens: usize,
    pub slo_ttft_ms: Option<u64>,
    pub slo_tpot_ms: Option<u64>,
    pub enqueue_seq: u64,
    pub enqueue_ms: u64,
    pub waited_ms: u64,
    pub admissible_now: bool,
}

/// Input snapshot for one scheduling decision.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SchedulingView {
    pub now_ms: u64,
    /// Pending entries in queue order; `index` in [`PolicyDecision::Admit`]
    /// refers to a position in this vector.
    pub pending: Vec<PendingView>,
}

impl SchedulingView {
    pub fn new(now_ms: u64, pending: Vec<PendingView>) -> Self {
        Self { now_ms, pending }
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Aggregate prompt demand across all pending entries (saturating).
    pub fn total_prompt_tokens(&self) -> usize {
        self.pending
            .iter()
            .fold(0usize, |acc, p| acc.saturating_add(p.prompt_tokens))
    }

    /// Aggregate decode horizon (`max_tokens`) across all pending entries
    /// (saturating).
    pub fn total_max_tokens(&self) -> usize {
        self.pending
            .iter()
            .fold(0usize, |acc, p| acc.saturating_add(p.max_tokens))
    }

    /// Number of entries the admission probe marked admissible right now.
    pub fn admissible_count(&self) -> usize {
        self.pending.iter().filter(|p| p.admissible_now).count()
    }
}

/// Decision returned by a policy for the current pending queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyDecision {
    /// Dequeue and execute `pending[index]`.
    Admit { index: usize },
    /// Do not prefill anything in this iteration.
    Wait,
}

/// A pending-queue scheduling policy.
pub trait SchedulingPolicy: Send {
    /// Canonical CLI name (`fcfs`, `capacity-greedy`, `slo-aware`).
    fn name(&self) -> &'static str;
    /// Pick at most one admissible pending entry to prefetch/prefill next.
    fn select(&self, view: &SchedulingView) -> PolicyDecision;
}

/// Default policy name (preserves the historical FIFO behavior).
pub const DEFAULT_POLICY_NAME: &str = "fcfs";

/// All accepted `--scheduling-policy` names, in documentation order.
pub const AVAILABLE_POLICIES: [&str; 3] = ["fcfs", "capacity-greedy", "slo-aware"];

/// Build a boxed policy from its CLI name.
pub fn policy_from_name(name: &str) -> Result<Box<dyn SchedulingPolicy>, String> {
    match name {
        "fcfs" => Ok(Box::new(FcfsPolicy)),
        "capacity-greedy" => Ok(Box::new(CapacityGreedyPolicy)),
        "slo-aware" => Ok(Box::new(SloAwarePolicy)),
        other => Err(format!(
            "unknown scheduling policy '{other}' (expected one of: {})",
            AVAILABLE_POLICIES.join(", ")
        )),
    }
}

/// Head-of-line FIFO baseline: only the queue head is considered; an
/// inadmissible head blocks the queue (`Wait`), matching the pre-003
/// `try_dequeue_pending` behavior aside from the admission check.
#[derive(Debug, Default, Clone, Copy)]
pub struct FcfsPolicy;

impl FcfsPolicy {
    pub fn new() -> Self {
        Self
    }
}

impl SchedulingPolicy for FcfsPolicy {
    fn name(&self) -> &'static str {
        "fcfs"
    }

    fn select(&self, view: &SchedulingView) -> PolicyDecision {
        match view.pending.first() {
            Some(head) if head.admissible_now => PolicyDecision::Admit { index: 0 },
            _ => PolicyDecision::Wait,
        }
    }
}

/// Capacity-greedy: among admissible entries, admit the one with the largest
/// KV demand (`prompt_tokens + max_tokens`). Inadmissible entries (including
/// the head) are skipped; ties break by earliest `enqueue_seq`, then index.
#[derive(Debug, Default, Clone, Copy)]
pub struct CapacityGreedyPolicy;

impl CapacityGreedyPolicy {
    pub fn new() -> Self {
        Self
    }
}

impl SchedulingPolicy for CapacityGreedyPolicy {
    fn name(&self) -> &'static str {
        "capacity-greedy"
    }

    fn select(&self, view: &SchedulingView) -> PolicyDecision {
        view.pending
            .iter()
            .enumerate()
            .filter(|(_, p)| p.admissible_now)
            .min_by_key(|(index, p)| {
                (
                    std::cmp::Reverse(p.prompt_tokens.saturating_add(p.max_tokens)),
                    p.enqueue_seq,
                    *index,
                )
            })
            .map(|(index, _)| PolicyDecision::Admit { index })
            .unwrap_or(PolicyDecision::Wait)
    }
}

/// SLO-aware priority. Total order over admissible entries:
///
/// 1. Entries with `slo_ttft_ms`: ordered by absolute deadline
///    `enqueue_ms + slo_ttft_ms` ascending; equal deadlines break on the
///    secondary key `max_tokens * slo_tpot_ms` (predicted decode time) when
///    `slo_tpot_ms` is given (entries without it lose that tie-break).
/// 2. Entries with only `slo_tpot_ms`: ordered by predicted decode time
///    `max_tokens * slo_tpot_ms` ascending.
/// 3. Entries without any SLO: FCFS by `enqueue_seq`.
///
/// Ties within any rank break by `enqueue_seq`, then index. All arithmetic is
/// saturating so extreme SLO values cannot overflow.
#[derive(Debug, Default, Clone, Copy)]
pub struct SloAwarePolicy;

impl SloAwarePolicy {
    pub fn new() -> Self {
        Self
    }
}

/// Predicted decode duration in milliseconds, or `None` when no TPOT hint.
fn predicted_decode_ms(p: &PendingView) -> Option<u64> {
    p.slo_tpot_ms.map(|tpot| {
        u64::try_from(p.max_tokens)
            .unwrap_or(u64::MAX)
            .saturating_mul(tpot)
    })
}

/// `(rank, primary_ms, secondary_ms)` sort key for [`SloAwarePolicy`].
fn slo_priority(p: &PendingView) -> (u8, u64, u64) {
    match p.slo_ttft_ms {
        Some(ttft_ms) => (
            0,
            p.enqueue_ms.saturating_add(ttft_ms),
            predicted_decode_ms(p).unwrap_or(u64::MAX),
        ),
        None => match predicted_decode_ms(p) {
            Some(decode_ms) => (1, decode_ms, 0),
            None => (2, 0, 0),
        },
    }
}

impl SchedulingPolicy for SloAwarePolicy {
    fn name(&self) -> &'static str {
        "slo-aware"
    }

    fn select(&self, view: &SchedulingView) -> PolicyDecision {
        view.pending
            .iter()
            .enumerate()
            .filter(|(_, p)| p.admissible_now)
            .min_by_key(|(index, p)| {
                let (rank, primary_ms, secondary_ms) = slo_priority(p);
                (rank, primary_ms, secondary_ms, p.enqueue_seq, *index)
            })
            .map(|(index, _)| PolicyDecision::Admit { index })
            .unwrap_or(PolicyDecision::Wait)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(pending: Vec<PendingView>) -> SchedulingView {
        SchedulingView::new(50_000, pending)
    }

    fn pv(request_id: u64, enqueue_seq: u64, admissible_now: bool) -> PendingView {
        PendingView {
            request_id,
            prompt_tokens: 100,
            max_tokens: 20,
            slo_ttft_ms: None,
            slo_tpot_ms: None,
            enqueue_seq,
            enqueue_ms: 1_000,
            waited_ms: 0,
            admissible_now,
        }
    }

    // --- FcfsPolicy ---

    #[test]
    fn fcfs_admits_head_when_admissible() {
        let v = view(vec![pv(1, 0, true), pv(2, 1, true)]);
        assert_eq!(
            FcfsPolicy.select(&v),
            PolicyDecision::Admit { index: 0 }
        );
    }

    #[test]
    fn fcfs_blocks_on_inadmissible_head_even_when_later_entries_fit() {
        // Head-of-line blocking baseline: index 1 could fit, but FCFS must
        // not skip the head.
        let v = view(vec![pv(1, 0, false), pv(2, 1, true)]);
        assert_eq!(FcfsPolicy.select(&v), PolicyDecision::Wait);
    }

    #[test]
    fn fcfs_waits_on_empty_queue() {
        assert_eq!(FcfsPolicy.select(&view(vec![])), PolicyDecision::Wait);
    }

    // --- CapacityGreedyPolicy ---

    #[test]
    fn capacity_greedy_picks_largest_admissible_kv_demand() {
        // Head is inadmissible and huge; greedy skips it. Index 1 demand is
        // 380 + 20 = 400, index 2 demand is 30 + 10 = 40.
        let mut head = pv(10, 0, false);
        head.prompt_tokens = 10_000;
        head.max_tokens = 10_000;
        let mut big = pv(11, 1, true);
        big.prompt_tokens = 380;
        big.max_tokens = 20;
        let mut small = pv(12, 2, true);
        small.prompt_tokens = 30;
        small.max_tokens = 10;
        let v = view(vec![head, big, small]);
        assert_eq!(
            CapacityGreedyPolicy.select(&v),
            PolicyDecision::Admit { index: 1 }
        );
    }

    #[test]
    fn capacity_greedy_breaks_ties_by_enqueue_seq_then_index() {
        // Same demand (100): the earlier enqueue_seq wins even when it sits
        // later in the view vector.
        let mut later = pv(20, 5, true);
        later.prompt_tokens = 80;
        later.max_tokens = 20;
        let mut earlier = pv(21, 1, true);
        earlier.prompt_tokens = 60;
        earlier.max_tokens = 40;
        let v = view(vec![later, earlier]);
        assert_eq!(
            CapacityGreedyPolicy.select(&v),
            PolicyDecision::Admit { index: 1 }
        );

        // Identical demand and enqueue_seq: the earlier vector index wins.
        let mut first = pv(30, 7, true);
        first.prompt_tokens = 50;
        first.max_tokens = 50;
        let mut second = pv(31, 7, true);
        second.prompt_tokens = 90;
        second.max_tokens = 10;
        let v = view(vec![first, second]);
        assert_eq!(
            CapacityGreedyPolicy.select(&v),
            PolicyDecision::Admit { index: 0 }
        );
    }

    #[test]
    fn capacity_greedy_waits_when_none_admissible_or_empty() {
        let v = view(vec![pv(1, 0, false), pv(2, 1, false)]);
        assert_eq!(CapacityGreedyPolicy.select(&v), PolicyDecision::Wait);
        assert_eq!(
            CapacityGreedyPolicy.select(&view(vec![])),
            PolicyDecision::Wait
        );
    }

    // --- SloAwarePolicy ---

    #[test]
    fn slo_aware_prefers_earliest_absolute_ttft_deadline() {
        // Early arrival with a loose deadline (1000 + 2000 = 3000) loses to a
        // later arrival with a tight deadline (2500 + 200 = 2700).
        let mut early_loose = pv(1, 0, true);
        early_loose.enqueue_ms = 1_000;
        early_loose.slo_ttft_ms = Some(2_000);
        let mut late_tight = pv(2, 1, true);
        late_tight.enqueue_ms = 2_500;
        late_tight.slo_ttft_ms = Some(200);
        let no_slo = pv(3, 2, true);
        let v = view(vec![early_loose, late_tight, no_slo]);
        assert_eq!(
            SloAwarePolicy.select(&v),
            PolicyDecision::Admit { index: 1 }
        );
    }

    #[test]
    fn slo_aware_uses_tpot_prediction_as_secondary_key_for_ttft_entries() {
        // Equal deadline (1000 + 500): secondary key breaks the tie.
        let mut slow_decode = pv(1, 0, true);
        slow_decode.enqueue_ms = 1_000;
        slow_decode.slo_ttft_ms = Some(500);
        slow_decode.slo_tpot_ms = Some(50);
        slow_decode.max_tokens = 20; // 1000 ms
        let mut fast_decode = pv(2, 1, true);
        fast_decode.enqueue_ms = 1_000;
        fast_decode.slo_ttft_ms = Some(500);
        fast_decode.slo_tpot_ms = Some(10);
        fast_decode.max_tokens = 20; // 200 ms
        let mut no_tpot = pv(3, 2, true);
        no_tpot.enqueue_ms = 1_000;
        no_tpot.slo_ttft_ms = Some(500);
        let v = view(vec![slow_decode.clone(), fast_decode, no_tpot.clone()]);
        assert_eq!(
            SloAwarePolicy.select(&v),
            PolicyDecision::Admit { index: 1 }
        );

        // Without the fast entry, the tpot-bearing entry beats the one with
        // no tpot (u64::MAX secondary key).
        let v = view(vec![slow_decode, no_tpot]);
        assert_eq!(
            SloAwarePolicy.select(&v),
            PolicyDecision::Admit { index: 0 }
        );
    }

    #[test]
    fn slo_aware_ranks_ttft_then_tpot_only_then_no_slo() {
        // Rank 0 (ttft) beats rank 1 (tpot-only) even with a loose deadline.
        let mut ttft = pv(1, 0, true);
        ttft.slo_ttft_ms = Some(9_000);
        let mut tpot_only = pv(2, 1, true);
        tpot_only.slo_tpot_ms = Some(10);
        tpot_only.max_tokens = 5; // 50 ms
        let no_slo = pv(3, 2, true);
        let v = view(vec![tpot_only.clone(), ttft, no_slo.clone()]);
        assert_eq!(
            SloAwarePolicy.select(&v),
            PolicyDecision::Admit { index: 1 }
        );

        // Rank 1 (tpot-only) beats rank 2 (no SLO); two tpot-only entries
        // order by max_tokens * slo_tpot_ms ascending.
        let mut tpot_slow = pv(4, 3, true);
        tpot_slow.slo_tpot_ms = Some(10);
        tpot_slow.max_tokens = 20; // 200 ms
        let mut tpot_fast = pv(5, 4, true);
        tpot_fast.slo_tpot_ms = Some(20);
        tpot_fast.max_tokens = 5; // 100 ms
        let v = view(vec![tpot_slow, tpot_fast, no_slo.clone()]);
        assert_eq!(
            SloAwarePolicy.select(&v),
            PolicyDecision::Admit { index: 1 }
        );

        // Rank 2 orders by enqueue_seq (FCFS), regardless of vector order.
        let later = pv(6, 9, true);
        let earlier = pv(7, 3, true);
        let v = view(vec![later, earlier]);
        assert_eq!(
            SloAwarePolicy.select(&v),
            PolicyDecision::Admit { index: 1 }
        );
    }

    #[test]
    fn slo_aware_ignores_inadmissible_entries() {
        let mut inadmissible_best = pv(1, 0, false);
        inadmissible_best.slo_ttft_ms = Some(1);
        let mut admissible = pv(2, 1, true);
        admissible.slo_ttft_ms = Some(5_000);
        let v = view(vec![inadmissible_best, admissible]);
        assert_eq!(
            SloAwarePolicy.select(&v),
            PolicyDecision::Admit { index: 1 }
        );
    }

    #[test]
    fn slo_aware_waits_when_none_admissible_or_empty() {
        let mut blocked = pv(1, 0, false);
        blocked.slo_ttft_ms = Some(1);
        assert_eq!(SloAwarePolicy.select(&view(vec![blocked])), PolicyDecision::Wait);
        assert_eq!(SloAwarePolicy.select(&view(vec![])), PolicyDecision::Wait);
    }

    #[test]
    fn all_policies_never_admit_inadmissible_entries() {
        let v = view(vec![pv(1, 0, false), pv(2, 1, false)]);
        for name in AVAILABLE_POLICIES {
            let policy = policy_from_name(name).unwrap();
            assert_eq!(
                policy.select(&v),
                PolicyDecision::Wait,
                "policy {name} must not admit inadmissible entries"
            );
        }
    }

    // --- SchedulingView aggregates ---

    #[test]
    fn scheduling_view_aggregates_demand_and_admissible_count() {
        let empty = SchedulingView::default();
        assert!(empty.is_empty());
        assert_eq!(empty.total_prompt_tokens(), 0);
        assert_eq!(empty.total_max_tokens(), 0);
        assert_eq!(empty.admissible_count(), 0);

        let mut a = pv(1, 0, true);
        a.prompt_tokens = 10;
        a.max_tokens = 3;
        let mut b = pv(2, 1, false);
        b.prompt_tokens = 25;
        b.max_tokens = 7;
        let v = SchedulingView::new(500, vec![a, b]);
        assert!(!v.is_empty());
        assert_eq!(v.total_prompt_tokens(), 35);
        assert_eq!(v.total_max_tokens(), 10);
        assert_eq!(v.admissible_count(), 1);

        // Aggregates saturate instead of overflowing.
        let mut huge = pv(3, 2, true);
        huge.prompt_tokens = usize::MAX;
        huge.max_tokens = usize::MAX;
        let v = SchedulingView::new(500, vec![huge.clone(), huge]);
        assert_eq!(v.total_prompt_tokens(), usize::MAX);
        assert_eq!(v.total_max_tokens(), usize::MAX);
    }

    // --- Factory ---

    #[test]
    fn policy_from_name_maps_supported_names() {
        assert_eq!(DEFAULT_POLICY_NAME, "fcfs");
        let expected = [
            ("fcfs", "fcfs"),
            ("capacity-greedy", "capacity-greedy"),
            ("slo-aware", "slo-aware"),
        ];
        for (input, name) in expected {
            let policy = policy_from_name(input).unwrap();
            assert_eq!(policy.name(), name);
        }
        for name in AVAILABLE_POLICIES {
            assert_eq!(policy_from_name(name).unwrap().name(), name);
        }
    }

    #[test]
    fn policy_from_name_rejects_unknown_name_and_lists_supported() {
        let err = policy_from_name("lottery")
            .err()
            .expect("unknown policy name must fail");
        assert!(err.contains("lottery"));
        for name in AVAILABLE_POLICIES {
            assert!(err.contains(name), "error must list {name}: {err}");
        }
    }

    #[test]
    fn boxed_policy_is_send() {
        fn assert_send<T: Send + ?Sized>() {}
        assert_send::<Box<dyn SchedulingPolicy>>();
        let policy: Box<dyn SchedulingPolicy> = policy_from_name(DEFAULT_POLICY_NAME).unwrap();
        assert_eq!(policy.name(), "fcfs");
    }
}
