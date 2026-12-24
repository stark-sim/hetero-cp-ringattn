//! 【请求组生命周期（003 FR-303）】
//!
//! Pure-logic state machine tracking one scheduling group per request:
//! `Pending -> Forming -> Active -> Releasing -> Released`, with failure
//! branch `Forming/Active/Releasing -> Failed`, and pre-admission rejection
//! recorded as a terminal `Rejected` record (no active group allocated).
//!
//! Release is exactly-once: the first `release`/`fail` that moves a group out
//! of its active lifecycle returns `Ok(true)`; repeating it on a terminal
//! group is a no-op (`Ok(false)`). Unknown request ids return
//! [`GroupError::UnknownRequest`] and never panic. The coordinator calls
//! these transitions on the same error/completion paths as
//! `kv_ledger.release` and worker `ReleaseRequest`, so group state cannot
//! drift from resource state.

use std::collections::HashMap;

/// Lifecycle state of a request group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupState {
    Pending,
    Forming,
    Active,
    Releasing,
    Released,
    Failed,
    Rejected,
}

impl GroupState {
    /// Lowercase wire/name form used in traces and logs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Forming => "forming",
            Self::Active => "active",
            Self::Releasing => "releasing",
            Self::Released => "released",
            Self::Failed => "failed",
            Self::Rejected => "rejected",
        }
    }

    /// Terminal states never transition again (repeat release is a no-op).
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Released | Self::Failed | Self::Rejected)
    }
}

/// One group record, observable via `/metrics` counters and trace JSONL.
///
/// `released_ms` records when the group stopped holding resources (either
/// `Released` or `Failed`). Rejected records are terminal from creation:
/// `formed_ms`/`released_ms` stay `None` and `reject_reason` carries why.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GroupRecord {
    pub group_id: u64,
    pub request_id: u64,
    pub cp_degree: usize,
    pub domains: Vec<u64>,
    pub state: GroupState,
    pub reject_reason: Option<String>,
    pub created_ms: u64,
    pub formed_ms: Option<u64>,
    pub released_ms: Option<u64>,
}

/// Event counters accumulated by [`GroupRegistry`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GroupCounts {
    /// Groups created via [`GroupRegistry::create`] (excludes rejections).
    pub created: u64,
    /// Groups that reached `Active`.
    pub formed: u64,
    /// Groups released from `Active`/`Releasing` to `Released`.
    pub released: u64,
    /// Groups failed from `Forming`/`Active`/`Releasing` to `Failed`.
    pub failed: u64,
    /// Rejected requests recorded without an active group.
    pub rejected: u64,
}

/// Fail-closed group registry errors.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum GroupError {
    #[error("group for request {request_id} already exists")]
    AlreadyExists { request_id: u64 },
    #[error("unknown group for request {request_id}")]
    UnknownRequest { request_id: u64 },
    #[error("invalid group transition for request {request_id}: {from:?} -> {to:?}")]
    InvalidTransition {
        request_id: u64,
        from: GroupState,
        to: GroupState,
    },
}

/// Request-group lifecycle registry keyed by `request_id`.
pub struct GroupRegistry {
    start_ms: u64,
    next_group_id: u64,
    records: HashMap<u64, GroupRecord>,
    counts: GroupCounts,
}

impl GroupRegistry {
    /// Create an empty registry anchored at `start_ms` (coordinator start).
    pub fn new(start_ms: u64) -> Self {
        Self {
            start_ms,
            next_group_id: 1,
            records: HashMap::new(),
            counts: GroupCounts::default(),
        }
    }

    pub fn start_ms(&self) -> u64 {
        self.start_ms
    }

    fn alloc_group_id(&mut self) -> u64 {
        let group_id = self.next_group_id;
        self.next_group_id = self.next_group_id.wrapping_add(1);
        group_id
    }

    /// Register a new group in `Pending` state.
    pub fn create(
        &mut self,
        request_id: u64,
        cp_degree: usize,
        domains: Vec<u64>,
        now_ms: u64,
    ) -> Result<GroupRecord, GroupError> {
        if self.records.contains_key(&request_id) {
            return Err(GroupError::AlreadyExists { request_id });
        }
        let record = GroupRecord {
            group_id: self.alloc_group_id(),
            request_id,
            cp_degree,
            domains,
            state: GroupState::Pending,
            reject_reason: None,
            created_ms: now_ms,
            formed_ms: None,
            released_ms: None,
        };
        self.records.insert(request_id, record.clone());
        self.counts.created += 1;
        Ok(record)
    }

    /// `Pending -> Forming` (the group is being formed on the workers).
    pub fn begin_forming(&mut self, request_id: u64, _now_ms: u64) -> Result<(), GroupError> {
        let record = self
            .records
            .get_mut(&request_id)
            .ok_or(GroupError::UnknownRequest { request_id })?;
        if record.state != GroupState::Pending {
            return Err(GroupError::InvalidTransition {
                request_id,
                from: record.state,
                to: GroupState::Forming,
            });
        }
        record.state = GroupState::Forming;
        Ok(())
    }

    /// `Forming -> Active` (prefill succeeded; group holds live KV).
    pub fn activate(&mut self, request_id: u64, now_ms: u64) -> Result<(), GroupError> {
        let record = self
            .records
            .get_mut(&request_id)
            .ok_or(GroupError::UnknownRequest { request_id })?;
        if record.state != GroupState::Forming {
            return Err(GroupError::InvalidTransition {
                request_id,
                from: record.state,
                to: GroupState::Active,
            });
        }
        record.state = GroupState::Active;
        record.formed_ms = Some(now_ms);
        self.counts.formed += 1;
        Ok(())
    }

    /// `Active -> Releasing` (release requested, resources not yet returned).
    pub fn begin_releasing(&mut self, request_id: u64, _now_ms: u64) -> Result<(), GroupError> {
        let record = self
            .records
            .get_mut(&request_id)
            .ok_or(GroupError::UnknownRequest { request_id })?;
        if record.state != GroupState::Active {
            return Err(GroupError::InvalidTransition {
                request_id,
                from: record.state,
                to: GroupState::Releasing,
            });
        }
        record.state = GroupState::Releasing;
        Ok(())
    }

    /// `Active`/`Releasing -> Released`; returns `true` exactly once.
    ///
    /// Repeating on a terminal group returns `Ok(false)` (idempotent no-op).
    /// Unknown request ids return `Err(UnknownRequest)`. Releasing directly
    /// from `Pending`/`Forming` is an invalid transition (use [`Self::fail`]).
    pub fn release(&mut self, request_id: u64, now_ms: u64) -> Result<bool, GroupError> {
        let record = self
            .records
            .get_mut(&request_id)
            .ok_or(GroupError::UnknownRequest { request_id })?;
        match record.state {
            GroupState::Active | GroupState::Releasing => {
                record.state = GroupState::Released;
                record.released_ms = Some(now_ms);
                self.counts.released += 1;
                Ok(true)
            }
            GroupState::Released | GroupState::Failed | GroupState::Rejected => Ok(false),
            GroupState::Pending | GroupState::Forming => Err(GroupError::InvalidTransition {
                request_id,
                from: record.state,
                to: GroupState::Released,
            }),
        }
    }

    /// `Forming`/`Active`/`Releasing -> Failed`; returns `true` exactly once.
    ///
    /// Records the failure reason in `reject_reason` and the teardown time in
    /// `released_ms`. Repeating on a terminal group returns `Ok(false)`.
    pub fn fail(
        &mut self,
        request_id: u64,
        reason: impl Into<String>,
        now_ms: u64,
    ) -> Result<bool, GroupError> {
        let reason = reason.into();
        let record = self
            .records
            .get_mut(&request_id)
            .ok_or(GroupError::UnknownRequest { request_id })?;
        match record.state {
            GroupState::Forming | GroupState::Active | GroupState::Releasing => {
                record.state = GroupState::Failed;
                record.reject_reason = Some(reason);
                record.released_ms = Some(now_ms);
                self.counts.failed += 1;
                Ok(true)
            }
            GroupState::Released | GroupState::Failed | GroupState::Rejected => Ok(false),
            GroupState::Pending => Err(GroupError::InvalidTransition {
                request_id,
                from: record.state,
                to: GroupState::Failed,
            }),
        }
    }

    /// Record a request rejected before any group was formed.
    ///
    /// Rejected records are terminal from creation, hold `cp_degree = 0` and
    /// empty `domains` (no resources were ever allocated), and do not count
    /// toward `created`. Re-rejecting the same request id is idempotent: the
    /// existing record is returned without double counting.
    pub fn reject(
        &mut self,
        request_id: u64,
        reason: impl Into<String>,
        now_ms: u64,
    ) -> Result<GroupRecord, GroupError> {
        if let Some(existing) = self.records.get(&request_id) {
            if existing.state == GroupState::Rejected {
                return Ok(existing.clone());
            }
            return Err(GroupError::AlreadyExists { request_id });
        }
        let record = GroupRecord {
            group_id: self.alloc_group_id(),
            request_id,
            cp_degree: 0,
            domains: Vec::new(),
            state: GroupState::Rejected,
            reject_reason: Some(reason.into()),
            created_ms: now_ms,
            formed_ms: None,
            released_ms: None,
        };
        self.records.insert(request_id, record.clone());
        self.counts.rejected += 1;
        Ok(record)
    }

    pub fn record(&self, request_id: u64) -> Option<&GroupRecord> {
        self.records.get(&request_id)
    }

    pub fn records(&self) -> impl Iterator<Item = &GroupRecord> {
        self.records.values()
    }

    pub fn counts(&self) -> GroupCounts {
        self.counts
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active_group(registry: &mut GroupRegistry, request_id: u64) {
        registry.create(request_id, 2, vec![0, 1], 100).unwrap();
        registry.begin_forming(request_id, 110).unwrap();
        registry.activate(request_id, 120).unwrap();
    }

    #[test]
    fn states_stringify_lowercase_and_serialize_snake_case() {
        let expected = [
            (GroupState::Pending, "pending"),
            (GroupState::Forming, "forming"),
            (GroupState::Active, "active"),
            (GroupState::Releasing, "releasing"),
            (GroupState::Released, "released"),
            (GroupState::Failed, "failed"),
            (GroupState::Rejected, "rejected"),
        ];
        for (state, name) in expected {
            assert_eq!(state.as_str(), name);
            assert_eq!(serde_json::to_string(&state).unwrap(), format!("\"{name}\""));
        }
        assert!(!GroupState::Pending.is_terminal());
        assert!(!GroupState::Forming.is_terminal());
        assert!(!GroupState::Active.is_terminal());
        assert!(!GroupState::Releasing.is_terminal());
        assert!(GroupState::Released.is_terminal());
        assert!(GroupState::Failed.is_terminal());
        assert!(GroupState::Rejected.is_terminal());
    }

    #[test]
    fn normal_lifecycle_pending_forming_active_released() {
        let mut registry = GroupRegistry::new(50);
        assert_eq!(registry.start_ms(), 50);
        assert!(registry.is_empty());

        let created = registry.create(7, 2, vec![0, 1], 110).unwrap();
        assert_eq!(created.group_id, 1);
        assert_eq!(created.state, GroupState::Pending);
        assert_eq!(created.created_ms, 110);
        assert_eq!(created.formed_ms, None);
        assert_eq!(created.released_ms, None);
        assert_eq!(registry.counts().created, 1);

        registry.begin_forming(7, 120).unwrap();
        assert_eq!(registry.record(7).unwrap().state, GroupState::Forming);
        registry.activate(7, 130).unwrap();
        let active = registry.record(7).unwrap();
        assert_eq!(active.state, GroupState::Active);
        assert_eq!(active.formed_ms, Some(130));
        assert_eq!(registry.counts().formed, 1);

        assert!(registry.release(7, 140).unwrap());
        let released = registry.record(7).unwrap();
        assert_eq!(released.state, GroupState::Released);
        assert_eq!(released.released_ms, Some(140));
        assert_eq!(registry.counts().released, 1);
        assert_eq!(registry.len(), 1);

        // Exactly-once release: repeat is a no-op and keeps the first time.
        assert!(!registry.release(7, 150).unwrap());
        let after = registry.record(7).unwrap();
        assert_eq!(after.state, GroupState::Released);
        assert_eq!(after.released_ms, Some(140));
        assert_eq!(registry.counts().released, 1);
    }

    #[test]
    fn begin_releasing_then_release_transitions_once() {
        let mut registry = GroupRegistry::new(0);
        active_group(&mut registry, 3);
        registry.begin_releasing(3, 200).unwrap();
        assert_eq!(registry.record(3).unwrap().state, GroupState::Releasing);
        assert!(registry.release(3, 210).unwrap());
        assert_eq!(registry.record(3).unwrap().state, GroupState::Released);
        assert_eq!(registry.record(3).unwrap().released_ms, Some(210));
        assert!(!registry.release(3, 220).unwrap());
        assert_eq!(registry.counts().released, 1);
        // Once releasing, the group cannot be re-activated.
        assert!(matches!(
            registry.activate(3, 230),
            Err(GroupError::InvalidTransition { .. })
        ));
    }

    #[test]
    fn failure_from_forming_and_active_releases_once() {
        let mut registry = GroupRegistry::new(0);

        registry.create(1, 2, vec![0, 1], 100).unwrap();
        registry.begin_forming(1, 110).unwrap();
        assert!(registry
            .fail(1, "prefill failed", 300)
            .unwrap());
        let failed_forming = registry.record(1).unwrap();
        assert_eq!(failed_forming.state, GroupState::Failed);
        assert_eq!(failed_forming.reject_reason.as_deref(), Some("prefill failed"));
        assert_eq!(failed_forming.formed_ms, None);
        assert_eq!(failed_forming.released_ms, Some(300));
        assert!(!registry.fail(1, "again", 310).unwrap());
        assert!(!registry.release(1, 320).unwrap());
        assert_eq!(registry.record(1).unwrap().released_ms, Some(300));

        active_group(&mut registry, 2);
        assert!(registry.fail(2, "decode batch failed", 400).unwrap());
        let failed_active = registry.record(2).unwrap();
        assert_eq!(failed_active.state, GroupState::Failed);
        assert_eq!(failed_active.formed_ms, Some(120));
        assert_eq!(failed_active.released_ms, Some(400));
        assert_eq!(registry.counts().failed, 2);
        assert_eq!(registry.counts().released, 0);
    }

    #[test]
    fn reject_records_terminal_without_active_group() {
        let mut registry = GroupRegistry::new(0);
        let record = registry
            .reject(9, "capacity: domain 1 required 100 > available 50", 400)
            .unwrap();
        assert_eq!(record.state, GroupState::Rejected);
        assert_eq!(record.cp_degree, 0);
        assert!(record.domains.is_empty());
        assert!(record
            .reject_reason
            .as_deref()
            .unwrap()
            .starts_with("capacity:"));
        assert_eq!(record.created_ms, 400);
        assert_eq!(record.formed_ms, None);
        assert_eq!(record.released_ms, None);
        let counts = registry.counts();
        assert_eq!(counts.rejected, 1);
        assert_eq!(counts.created, 0);
        assert_eq!(counts.formed, 0);
        assert_eq!(counts.released, 0);
        assert_eq!(counts.failed, 0);

        // Terminal from creation: release/fail are safe no-ops.
        assert!(!registry.release(9, 410).unwrap());
        assert!(!registry.fail(9, "late", 420).unwrap());

        // Re-rejecting the same request is idempotent (same record, no
        // double count).
        let again = registry.reject(9, "different reason", 430).unwrap();
        assert_eq!(again.group_id, record.group_id);
        assert_eq!(again.reject_reason, record.reject_reason);
        assert_eq!(registry.counts().rejected, 1);
    }

    #[test]
    fn unknown_request_is_error_not_panic() {
        let mut registry = GroupRegistry::new(0);
        for result in [
            registry.begin_forming(99, 0).map(|_| ()),
            registry.activate(99, 0).map(|_| ()),
            registry.begin_releasing(99, 0).map(|_| ()),
            registry.release(99, 0).map(|_| ()),
            registry.fail(99, "x", 0).map(|_| ()),
        ] {
            assert_eq!(
                result,
                Err(GroupError::UnknownRequest { request_id: 99 })
            );
        }
        assert!(registry.record(99).is_none());
        assert!(registry.is_empty());
        // `reject` is the one entry point that accepts an unknown request id:
        // it records the terminal rejection directly.
        assert_eq!(registry.reject(99, "x", 0).unwrap().state, GroupState::Rejected);
    }

    #[test]
    fn invalid_transitions_and_duplicates_are_rejected() {
        let mut registry = GroupRegistry::new(0);
        registry.create(5, 1, vec![0], 10).unwrap();
        assert_eq!(
            registry.create(5, 1, vec![0], 20),
            Err(GroupError::AlreadyExists { request_id: 5 })
        );
        // Pending cannot activate, fail, or release directly; it must form
        // first (anomalies during formation use fail after begin_forming).
        assert_eq!(
            registry.activate(5, 20),
            Err(GroupError::InvalidTransition {
                request_id: 5,
                from: GroupState::Pending,
                to: GroupState::Active,
            })
        );
        assert_eq!(
            registry.release(5, 20),
            Err(GroupError::InvalidTransition {
                request_id: 5,
                from: GroupState::Pending,
                to: GroupState::Released,
            })
        );
        assert_eq!(
            registry.fail(5, "x", 20),
            Err(GroupError::InvalidTransition {
                request_id: 5,
                from: GroupState::Pending,
                to: GroupState::Failed,
            })
        );
        // Active cannot re-activate.
        registry.begin_forming(5, 30).unwrap();
        registry.activate(5, 40).unwrap();
        assert!(matches!(
            registry.activate(5, 50),
            Err(GroupError::InvalidTransition {
                from: GroupState::Active,
                ..
            })
        ));
    }

    #[test]
    fn group_ids_are_unique_and_counts_track_each_terminal_path() {
        let mut registry = GroupRegistry::new(0);
        registry.create(1, 2, vec![0, 1], 10).unwrap();
        registry.create(2, 2, vec![0, 1], 11).unwrap();
        registry.create(3, 2, vec![0, 1], 12).unwrap();
        registry.reject(4, "tokenize: bad", 13).unwrap();

        // request 1: released; request 2: failed while forming; request 3: failed while active.
        registry.begin_forming(1, 20).unwrap();
        registry.activate(1, 30).unwrap();
        assert!(registry.release(1, 40).unwrap());
        registry.begin_forming(2, 21).unwrap();
        assert!(registry.fail(2, "prefill failed", 41).unwrap());
        registry.begin_forming(3, 22).unwrap();
        registry.activate(3, 32).unwrap();
        assert!(registry.fail(3, "decode failed", 42).unwrap());

        let mut ids: Vec<u64> = registry.records().map(|r| r.group_id).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2, 3, 4]);
        assert_eq!(
            registry.counts(),
            GroupCounts {
                created: 3,
                formed: 2,
                released: 1,
                failed: 2,
                rejected: 1,
            }
        );
        // Records expose serde field names for observability.
        let json = serde_json::to_value(registry.record(1).unwrap()).unwrap();
        assert_eq!(json["group_id"], 1);
        assert_eq!(json["request_id"], 1);
        assert_eq!(json["cp_degree"], 2);
        assert_eq!(json["domains"], serde_json::json!([0, 1]));
        assert_eq!(json["state"], "released");
        assert!(json["reject_reason"].is_null());
        assert_eq!(json["created_ms"], 10);
        assert_eq!(json["formed_ms"], 30);
        assert_eq!(json["released_ms"], 40);
    }
}
