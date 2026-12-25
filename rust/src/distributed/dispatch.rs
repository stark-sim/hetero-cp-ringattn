//! 【004 FR-403 CP=1 派发模式与域占用（纯逻辑）】
//!
//! Pure dispatch decision logic for the CP=1 data plane: which execution path
//! (whole-ring vs single-domain CP=1) a pending request should take under a
//! given [`DispatchMode`], and which domains are currently occupied by active
//! requests. No network or scheduler state lives here so the mode rules stay
//! unit-testable without QUIC streams.
//!
//! Mutual exclusion invariant: a ring request occupies every domain, a CP=1
//! request occupies exactly one, so the two never run together — ring waits
//! while any CP=1 request is active (`ring_allowed == false`), and CP=1 waits
//! while any ring request is active (`free_for_cp1 == false`).

use crate::distributed::admission::{
    select_cp1_domain_excluding, Cp1DomainDecision, KvGeometry,
};

/// 004 FR-403: coordinator dispatch mode (`--dispatch-mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchMode {
    /// Every request runs on the multi-domain ring (historical behavior).
    Ring,
    /// Every request runs as a single-domain CP=1 standalone request.
    Cp1,
    /// Prefer CP=1 when a single domain can admit the request now, otherwise
    /// fall back to the ring.
    Adaptive,
}

impl DispatchMode {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "ring" => Ok(Self::Ring),
            "cp1" => Ok(Self::Cp1),
            "adaptive" => Ok(Self::Adaptive),
            other => Err(format!(
                "unknown dispatch mode '{other}' (expected ring|cp1|adaptive)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Cp1 => "cp1",
            Self::Adaptive => "adaptive",
        }
    }
}

/// Concrete execution path chosen for a pending request this round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchDecision {
    /// Run as a CP=1 standalone request on `domain` (index into the sorted
    /// worker/registry domain list).
    Cp1 { domain: usize },
    /// Run on the whole-domain ring.
    Ring,
}

/// Domain occupancy snapshot derived from the scheduler's active requests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DomainOccupancy {
    /// Per domain -> active CP=1 owner request id (`None` when free).
    pub cp1_owner: Vec<Option<u64>>,
    /// Number of active ring requests (each occupies every domain).
    pub ring_active: usize,
}

impl DomainOccupancy {
    /// Empty occupancy table with one slot per domain.
    pub fn for_domains(domains: usize) -> Self {
        Self {
            cp1_owner: vec![None; domains],
            ring_active: 0,
        }
    }

    /// Domains currently owned by an active CP=1 request, in ascending order.
    pub fn cp1_domains(&self) -> Vec<usize> {
        self.cp1_owner
            .iter()
            .enumerate()
            .filter_map(|(domain, owner)| owner.map(|_| domain))
            .collect()
    }

    /// Whether `domain` can accept a new CP=1 request right now: no ring
    /// request is active and the domain has no CP=1 owner.
    pub fn free_for_cp1(&self, domain: usize) -> bool {
        self.ring_active == 0
            && self
                .cp1_owner
                .get(domain)
                .map(|owner| owner.is_none())
                .unwrap_or(false)
    }

    /// Whether the ring may run: no CP=1 request owns any domain.
    pub fn ring_allowed(&self) -> bool {
        self.cp1_owner.iter().all(|owner| owner.is_none())
    }
}

/// Pending request attributes needed for dispatch probing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchCandidate {
    pub prompt_tokens: usize,
    pub max_tokens: usize,
    pub keep_kv: bool,
    pub append: bool,
}

/// Ring-path probe result: `Ok(admissible_now)` or `Err(reject_reason)`.
/// Wait-for-capacity is represented as `Ok(false)`, matching the existing
/// `probe_pending_admission` classification (Wait => false, Reject => Err).
pub type RingProbe = Result<bool, String>;

/// Mode-aware probe outcome for one pending job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DispatchProbe {
    /// CP=1 on `domain` is admissible against the current ledger and
    /// occupancy: execute as CP=1 this round if selected.
    Cp1Admissible { domain: usize },
    /// CP=1 fits an empty domain but is waiting on capacity or occupancy.
    Cp1Wait,
    /// Ring is admissible now: execute on the ring if selected.
    RingAdmissible,
    /// Ring can eventually run but is waiting on capacity or CP=1 occupancy.
    RingWait,
    /// Cannot be admitted under this dispatch mode.
    Reject { reason: String },
}

/// Probe one pending job under `mode` without mutating state.
///
/// Rules (004 plan §3.2):
/// - `keep_kv` / `append` requests need multi-domain ring state: under any
///   non-ring mode they are rejected with `keep_kv_requires_ring`.
/// - Ring mode defers to `ring_probe` unchanged (gated by
///   `occupancy.ring_allowed()`).
/// - CP=1 probing excludes occupied domains, then runs
///   `select_cp1_domain_excluding` against the current ledger. When every
///   domain is unavailable the selector only classifies empty-ledger
///   feasibility (`WaitForCapacity` vs `NotAdmissible`).
/// - Adaptive prefers CP=1 when admissible now; otherwise falls back to the
///   ring if `ring_allowed()`; if both reject, the ring reason wins.
pub fn probe_job_dispatch(
    mode: DispatchMode,
    cand: &DispatchCandidate,
    raw_capacity_mb: &[u64],
    active_kv_bytes: &[u64],
    occupancy: &DomainOccupancy,
    layers: usize,
    geom: &KvGeometry,
    workspace_reserve_mb: u64,
    ring_probe: impl FnOnce() -> RingProbe,
) -> DispatchProbe {
    if (cand.append || cand.keep_kv) && mode != DispatchMode::Ring {
        return DispatchProbe::Reject {
            reason: "keep_kv_requires_ring".to_string(),
        };
    }
    match mode {
        DispatchMode::Ring => match ring_probe() {
            Ok(true) if occupancy.ring_allowed() => DispatchProbe::RingAdmissible,
            Ok(_) => DispatchProbe::RingWait,
            Err(reason) => DispatchProbe::Reject { reason },
        },
        DispatchMode::Cp1 => probe_cp1(
            cand,
            raw_capacity_mb,
            active_kv_bytes,
            occupancy,
            layers,
            geom,
            workspace_reserve_mb,
        ),
        DispatchMode::Adaptive => match probe_cp1(
            cand,
            raw_capacity_mb,
            active_kv_bytes,
            occupancy,
            layers,
            geom,
            workspace_reserve_mb,
        ) {
            DispatchProbe::Cp1Admissible { domain } => DispatchProbe::Cp1Admissible { domain },
            DispatchProbe::Reject { .. } => match ring_probe() {
                Ok(true) if occupancy.ring_allowed() => DispatchProbe::RingAdmissible,
                Ok(_) => DispatchProbe::RingWait,
                // Both paths reject: the ring reason is the semantic one
                // ("capacity: domain ..." shape) and wins.
                Err(ring_reason) => DispatchProbe::Reject {
                    reason: ring_reason,
                },
            },
            _ => {
                // CP=1 fits an empty domain but is waiting. While a CP=1
                // request owns a domain the ring cannot run either, so the
                // wait is purely on CP=1 state.
                if !occupancy.ring_allowed() {
                    return DispatchProbe::Cp1Wait;
                }
                match ring_probe() {
                    Ok(true) => DispatchProbe::RingAdmissible,
                    Ok(false) => DispatchProbe::RingWait,
                    // CP=1 can eventually fit when capacity/domain frees
                    // up; the ring can never fit — keep waiting on CP=1.
                    Err(_) => DispatchProbe::Cp1Wait,
                }
            }
        },
    }
}

fn probe_cp1(
    cand: &DispatchCandidate,
    raw_capacity_mb: &[u64],
    active_kv_bytes: &[u64],
    occupancy: &DomainOccupancy,
    layers: usize,
    geom: &KvGeometry,
    workspace_reserve_mb: u64,
) -> DispatchProbe {
    let domains = raw_capacity_mb.len();
    let mut excluded: Vec<usize> = Vec::new();
    let any_free = occupancy.ring_active == 0
        && (0..domains).any(|domain| {
            occupancy
                .cp1_owner
                .get(domain)
                .map(|owner| owner.is_none())
                .unwrap_or(false)
        });
    if !any_free {
        // Every domain is unavailable for CP=1 right now: exclude all so the
        // selector only answers "could any single domain ever fit?".
        excluded.extend(0..domains);
    } else {
        for domain in 0..domains {
            if occupancy
                .cp1_owner
                .get(domain)
                .map(|owner| owner.is_some())
                .unwrap_or(true)
            {
                excluded.push(domain);
            }
        }
    }
    match select_cp1_domain_excluding(
        raw_capacity_mb,
        active_kv_bytes,
        &excluded,
        cand.prompt_tokens,
        cand.max_tokens,
        layers,
        geom,
        workspace_reserve_mb,
    ) {
        Cp1DomainDecision::Admissible { domain, .. } => DispatchProbe::Cp1Admissible { domain },
        Cp1DomainDecision::WaitForCapacity => DispatchProbe::Cp1Wait,
        Cp1DomainDecision::NotAdmissible { reason } => DispatchProbe::Reject { reason },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const MIB: u64 = 1024 * 1024;

    fn tiny_geom() -> KvGeometry {
        // 2 (K+V) * 1 kv_head * 8 head_dim * 2 bytes = 32 bytes per token/layer.
        KvGeometry {
            num_kv_heads: 1,
            head_dim: 8,
            element_size_bytes: 2,
        }
    }

    fn cand(prompt_tokens: usize, max_tokens: usize) -> DispatchCandidate {
        DispatchCandidate {
            prompt_tokens,
            max_tokens,
            keep_kv: false,
            append: false,
        }
    }

    fn occ(cp1_owner: &[Option<u64>], ring_active: usize) -> DomainOccupancy {
        DomainOccupancy {
            cp1_owner: cp1_owner.to_vec(),
            ring_active,
        }
    }

    #[test]
    fn dispatch_mode_parses_and_round_trips() {
        assert_eq!(DispatchMode::from_str("ring"), Ok(DispatchMode::Ring));
        assert_eq!(DispatchMode::from_str("cp1"), Ok(DispatchMode::Cp1));
        assert_eq!(
            DispatchMode::from_str("adaptive"),
            Ok(DispatchMode::Adaptive)
        );
        for mode in [DispatchMode::Ring, DispatchMode::Cp1, DispatchMode::Adaptive] {
            assert_eq!(DispatchMode::from_str(mode.as_str()), Ok(mode));
        }
        let err = DispatchMode::from_str("bogus").unwrap_err();
        assert!(err.contains("bogus"));
        assert!(err.contains("ring|cp1|adaptive"));
    }

    #[test]
    fn domain_occupancy_tracks_cp1_owners_and_ring_mutual_exclusion() {
        let empty = DomainOccupancy::for_domains(2);
        assert_eq!(empty.cp1_owner, vec![None, None]);
        assert!(empty.cp1_domains().is_empty());
        assert!(empty.free_for_cp1(0));
        assert!(empty.free_for_cp1(1));
        assert!(empty.ring_allowed());

        // Single CP=1 owner on domain 0 blocks CP=1 there and the ring
        // entirely, while domain 1 stays free for CP=1.
        let cp1 = occ(&[Some(7), None], 0);
        assert_eq!(cp1.cp1_domains(), vec![0]);
        assert!(!cp1.free_for_cp1(0));
        assert!(cp1.free_for_cp1(1));
        assert!(!cp1.ring_allowed());

        // Active ring request blocks CP=1 on every domain but still allows
        // further ring work.
        let ring = occ(&[None, None], 1);
        assert!(ring.cp1_domains().is_empty());
        assert!(!ring.free_for_cp1(0));
        assert!(!ring.free_for_cp1(1));
        assert!(ring.ring_allowed());

        // Out-of-range domains are never free for CP=1.
        assert!(!empty.free_for_cp1(5));
    }

    #[test]
    fn cp1_probe_picks_largest_headroom_and_rejects_oversized() {
        let geom = tiny_geom();
        // Both domains free and empty: tie breaks to the smaller domain.
        let probe = probe_job_dispatch(
            DispatchMode::Cp1,
            &cand(8, 2),
            &[2, 2],
            &[0, 0],
            &DomainOccupancy::for_domains(2),
            1,
            &geom,
            0,
            || panic!("cp1 mode must not call ring_probe"),
        );
        assert_eq!(probe, DispatchProbe::Cp1Admissible { domain: 0 });

        // Domain 0 is more loaded: domain 1 has more headroom.
        let probe = probe_job_dispatch(
            DispatchMode::Cp1,
            &cand(8, 2),
            &[2, 2],
            &[MIB, 0],
            &DomainOccupancy::for_domains(2),
            1,
            &geom,
            0,
            || panic!("cp1 mode must not call ring_probe"),
        );
        assert_eq!(probe, DispatchProbe::Cp1Admissible { domain: 1 });

        // Workspace reserve alone exceeds the 1 MiB capacity: no single
        // domain can ever fit, reject with a `capacity:` reason.
        let probe = probe_job_dispatch(
            DispatchMode::Cp1,
            &cand(8, 2),
            &[1, 1],
            &[0, 0],
            &DomainOccupancy::for_domains(2),
            1,
            &geom,
            1,
            || panic!("cp1 mode must not call ring_probe"),
        );
        match probe {
            DispatchProbe::Reject { reason } => assert!(reason.starts_with("capacity:")),
            other => panic!("expected capacity reject, got {other:?}"),
        }
    }

    #[test]
    fn cp1_probe_waits_when_domains_are_occupied_or_temporarily_full() {
        let geom = tiny_geom();
        // Single-domain deployment: the only domain is owned by another CP=1
        // request. Capacity could fit on an empty ledger -> Wait, not Reject.
        let probe = probe_job_dispatch(
            DispatchMode::Cp1,
            &cand(8, 2),
            &[1],
            &[0],
            &occ(&[Some(5)], 0),
            1,
            &geom,
            0,
            || panic!("cp1 mode must not call ring_probe"),
        );
        assert_eq!(probe, DispatchProbe::Cp1Wait);

        // All domains owned by CP=1 requests: still Wait (resolvable).
        let probe = probe_job_dispatch(
            DispatchMode::Cp1,
            &cand(8, 2),
            &[2, 2],
            &[0, 0],
            &occ(&[Some(1), Some(2)], 0),
            1,
            &geom,
            0,
            || panic!("cp1 mode must not call ring_probe"),
        );
        assert_eq!(probe, DispatchProbe::Cp1Wait);

        // An active ring request blocks CP=1 even though capacity is free.
        let probe = probe_job_dispatch(
            DispatchMode::Cp1,
            &cand(8, 2),
            &[2, 2],
            &[0, 0],
            &occ(&[None, None], 1),
            1,
            &geom,
            0,
            || panic!("cp1 mode must not call ring_probe"),
        );
        assert_eq!(probe, DispatchProbe::Cp1Wait);

        // Domain 0 is occupied; domain 1 is free but its ledger is full for
        // this request. The empty-ledger retry fits -> Wait.
        let probe = probe_job_dispatch(
            DispatchMode::Cp1,
            &cand(8, 2),
            &[2, 2],
            &[0, 2 * MIB],
            &occ(&[Some(5), None], 0),
            1,
            &geom,
            0,
            || panic!("cp1 mode must not call ring_probe"),
        );
        assert_eq!(probe, DispatchProbe::Cp1Wait);
    }

    #[test]
    fn adaptive_prefers_cp1_and_falls_back_to_ring() {
        let geom = tiny_geom();
        let empty = DomainOccupancy::for_domains(2);

        // CP=1 admissible now: ring probe is never consulted.
        let probe = probe_job_dispatch(
            DispatchMode::Adaptive,
            &cand(8, 2),
            &[2, 2],
            &[0, 0],
            &empty,
            1,
            &geom,
            0,
            || panic!("ring_probe must not be called when CP=1 is admissible"),
        );
        assert_eq!(probe, DispatchProbe::Cp1Admissible { domain: 0 });

        // Single domain cannot ever fit (workspace reserve eats the whole
        // capacity) but the ring can -> Ring candidate.
        let probe = probe_job_dispatch(
            DispatchMode::Adaptive,
            &cand(8, 2),
            &[1, 1],
            &[0, 0],
            &empty,
            1,
            &geom,
            1,
            || Ok(true),
        );
        assert_eq!(probe, DispatchProbe::RingAdmissible);

        // CP=1 fits an empty domain but both domains are temporarily full
        // (active + request > capacity): ring can admit now -> Ring.
        let hefty = cand(20_000, 20_000); // ~1.22 MiB KV > 1 MiB headroom
        let probe = probe_job_dispatch(
            DispatchMode::Adaptive,
            &hefty,
            &[2, 2],
            &[MIB, MIB],
            &empty,
            1,
            &geom,
            0,
            || Ok(true),
        );
        assert_eq!(probe, DispatchProbe::RingAdmissible);

        // Both paths can never fit: reject with the ring's semantic reason.
        let probe = probe_job_dispatch(
            DispatchMode::Adaptive,
            &cand(8, 2),
            &[1, 1],
            &[0, 0],
            &empty,
            1,
            &geom,
            1,
            || Err("capacity: domain 0 required_kv_bytes=1".to_string()),
        );
        assert_eq!(
            probe,
            DispatchProbe::Reject {
                reason: "capacity: domain 0 required_kv_bytes=1".to_string()
            }
        );

        // CP=1 is waiting and ring is allowed but ring is also waiting ->
        // RingWait (the ring probe's admissible_now is honored).
        let probe = probe_job_dispatch(
            DispatchMode::Adaptive,
            &hefty,
            &[2, 2],
            &[MIB, MIB],
            &empty,
            1,
            &geom,
            0,
            || Ok(false),
        );
        assert_eq!(probe, DispatchProbe::RingWait);

        // CP=1 is waiting while a CP=1 request owns a domain: ring cannot
        // run, so the ring probe is not consulted and we keep waiting.
        let ring_calls = Cell::new(0);
        let probe = probe_job_dispatch(
            DispatchMode::Adaptive,
            &cand(8, 2),
            &[1],
            &[0],
            &occ(&[Some(9)], 0),
            1,
            &geom,
            0,
            || {
                ring_calls.set(ring_calls.get() + 1);
                Ok(true)
            },
        );
        assert_eq!(probe, DispatchProbe::Cp1Wait);
        assert_eq!(ring_calls.get(), 0);

        // CP=1 can eventually fit but the ring never can: keep waiting on
        // CP=1 instead of rejecting.
        let probe = probe_job_dispatch(
            DispatchMode::Adaptive,
            &hefty,
            &[2, 2],
            &[MIB, MIB],
            &empty,
            1,
            &geom,
            0,
            || Err("capacity: ring never fits".to_string()),
        );
        assert_eq!(probe, DispatchProbe::Cp1Wait);
    }

    #[test]
    fn ring_mode_keeps_original_probe_and_keep_kv_requires_ring() {
        let geom = tiny_geom();
        let empty = DomainOccupancy::for_domains(2);

        // Ring mode is a pure pass-through of the ring probe.
        assert_eq!(
            probe_job_dispatch(
                DispatchMode::Ring,
                &cand(8, 2),
                &[2, 2],
                &[0, 0],
                &empty,
                1,
                &geom,
                0,
                || Ok(true),
            ),
            DispatchProbe::RingAdmissible
        );
        assert_eq!(
            probe_job_dispatch(
                DispatchMode::Ring,
                &cand(8, 2),
                &[2, 2],
                &[0, 0],
                &empty,
                1,
                &geom,
                0,
                || Ok(false),
            ),
            DispatchProbe::RingWait
        );
        assert_eq!(
            probe_job_dispatch(
                DispatchMode::Ring,
                &cand(8, 2),
                &[2, 2],
                &[0, 0],
                &empty,
                1,
                &geom,
                0,
                || Err("capacity: ring no".to_string()),
            ),
            DispatchProbe::Reject {
                reason: "capacity: ring no".to_string()
            }
        );

        // Ring occupancy gates ring admissible_now: an active CP=1 owner
        // turns an admissible ring probe into a wait.
        assert_eq!(
            probe_job_dispatch(
                DispatchMode::Ring,
                &cand(8, 2),
                &[2, 2],
                &[0, 0],
                &occ(&[Some(4), None], 0),
                1,
                &geom,
                0,
                || Ok(true),
            ),
            DispatchProbe::RingWait
        );

        // keep_kv stays legal on the ring path.
        let mut keep = cand(8, 2);
        keep.keep_kv = true;
        assert_eq!(
            probe_job_dispatch(
                DispatchMode::Ring,
                &keep,
                &[2, 2],
                &[0, 0],
                &empty,
                1,
                &geom,
                0,
                || Ok(true),
            ),
            DispatchProbe::RingAdmissible
        );

        // keep_kv / append are rejected on every non-ring mode without
        // consulting either probe.
        for mode in [DispatchMode::Cp1, DispatchMode::Adaptive] {
            let mut keep = cand(8, 2);
            keep.keep_kv = true;
            assert_eq!(
                probe_job_dispatch(
                    mode,
                    &keep,
                    &[2, 2],
                    &[0, 0],
                    &empty,
                    1,
                    &geom,
                    0,
                    || panic!("ring_probe must not be called"),
                ),
                DispatchProbe::Reject {
                    reason: "keep_kv_requires_ring".to_string()
                }
            );
            let mut append = cand(8, 2);
            append.append = true;
            assert_eq!(
                probe_job_dispatch(
                    mode,
                    &append,
                    &[2, 2],
                    &[0, 0],
                    &empty,
                    1,
                    &geom,
                    0,
                    || panic!("ring_probe must not be called"),
                ),
                DispatchProbe::Reject {
                    reason: "keep_kv_requires_ring".to_string()
                }
            );
        }
    }
}
