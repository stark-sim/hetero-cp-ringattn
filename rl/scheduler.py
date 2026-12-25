"""FR-702 scheduling primitives: policy versions, rollout leases, staleness
filtering, learner-step queue and rollout/learner quota state machine.

Every state transition appends one rl-event-v0 event (see rl/events.py), so
the scheduler is a deterministic event source: the same call sequence always
yields byte-identical `dump_events(...)` output.  Zero external dependencies.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from rl import EVENT_SCHEMA_VERSION, MAX_STALENESS
from rl.events import EventError, dump_events, make_event, validate_event, validate_stream

DEFAULT_QUOTA = {"rollout": 4, "learner": 1}


class SchedulerError(ValueError):
    """Raised on an illegal scheduler call (bad state, type, lease or step)."""


class QuotaExceeded(SchedulerError):
    """Raised when a rollout/learner quota slot is exhausted."""


class Quota:
    """Simple in-use/limit counter state machine for rollout and learner slots."""

    def __init__(self, limits: Optional[Dict[str, int]] = None) -> None:
        merged = dict(DEFAULT_QUOTA)
        if limits:
            for kind, limit in limits.items():
                if kind not in merged:
                    raise SchedulerError("unknown quota kind: %r" % (kind,))
                if not _is_int(limit) or limit < 0:
                    raise SchedulerError("quota %s limit must be int >= 0, got %r" % (kind, limit))
                merged[kind] = limit
        self.limits = merged
        self.in_use = {kind: 0 for kind in merged}

    def acquire(self, kind: str) -> None:
        if kind not in self.limits:
            raise SchedulerError("unknown quota kind: %r" % (kind,))
        if self.in_use[kind] >= self.limits[kind]:
            raise QuotaExceeded("%s quota exceeded: %d/%d in use" % (kind, self.in_use[kind], self.limits[kind]))
        self.in_use[kind] += 1

    def release(self, kind: str) -> None:
        if kind not in self.limits:
            raise SchedulerError("unknown quota kind: %r" % (kind,))
        if self.in_use[kind] <= 0:
            raise SchedulerError("%s quota release without acquire" % (kind,))
        self.in_use[kind] -= 1

    def snapshot(self) -> Dict[str, Dict[str, int]]:
        return {
            kind: {
                "in_use": self.in_use[kind],
                "limit": self.limits[kind],
                "available": self.limits[kind] - self.in_use[kind],
            }
            for kind in sorted(self.limits)
        }


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


class Scheduler:
    """Deterministic rollout/learner scheduler state machine emitting rl-event-v0.

    States: sample: running -> finished -> accepted -> consumed
                                      \\-> discarded_stale
            lease:  active -> released
    """

    def __init__(self, max_staleness: int = MAX_STALENESS, quota: Optional[Any] = None) -> None:
        if not _is_int(max_staleness) or max_staleness < 0:
            raise SchedulerError("max_staleness must be int >= 0, got %r" % (max_staleness,))
        self.max_staleness = max_staleness
        if isinstance(quota, Quota):
            self.quota = quota
        else:
            self.quota = Quota(quota)
        self.current_version = 0
        self.versions: Dict[int, Dict[str, Any]] = {
            0: {
                "version": 0,
                "parent_version": None,
                "adapter_sha256": "base",
                "train_steps": 0,
                "published_ts_ms": 0,
            }
        }
        self.leases: Dict[str, Dict[str, Any]] = {}
        self.samples: Dict[str, Dict[str, Any]] = {}
        self.queue: List[str] = []
        self.events: List[Dict[str, object]] = []
        self.counts: Dict[str, int] = {}
        self._lease_counter = 0
        self._seq = 0
        self._last_ts_ms = 0
        self._open_step: Optional[Dict[str, Any]] = None

    # -- event plumbing -------------------------------------------------

    def _dry_validate(self, kind: str, ts_ms: int, fields: Dict[str, object]) -> None:
        if not _is_int(ts_ms) or ts_ms < 0:
            raise SchedulerError("ts_ms must be int >= 0, got %r" % (ts_ms,))
        if ts_ms < self._last_ts_ms:
            raise SchedulerError("ts_ms regression: %d < %d" % (ts_ms, self._last_ts_ms))
        ev: Dict[str, object] = {
            "schema": EVENT_SCHEMA_VERSION,
            "seq": self._seq,
            "ts_ms": ts_ms,
            "kind": kind,
        }
        ev.update(fields)
        try:
            validate_event(ev)
        except EventError as exc:
            raise SchedulerError(str(exc))

    def _emit(self, kind: str, ts_ms: int, **fields: object) -> Dict[str, object]:
        ev = make_event(kind, self._seq, ts_ms, **fields)
        self._seq += 1
        self._last_ts_ms = ts_ms
        self.events.append(ev)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return ev

    # -- policy versions ------------------------------------------------

    def publish_version(
        self,
        adapter_sha256: str,
        train_steps: int,
        ts_ms: int,
        parent_version: Optional[int] = None,
    ) -> int:
        parent = self.current_version if parent_version is None else parent_version
        version = self.current_version + 1
        fields: Dict[str, object] = {
            "version": version,
            "parent_version": parent,
            "adapter_sha256": adapter_sha256,
            "train_steps": train_steps,
        }
        self._dry_validate("version_publish", ts_ms, fields)
        if parent not in self.versions:
            raise SchedulerError("parent_version %r not in versions" % (parent,))
        self.versions[version] = {
            "version": version,
            "parent_version": parent,
            "adapter_sha256": adapter_sha256,
            "train_steps": train_steps,
            "published_ts_ms": ts_ms,
        }
        self.current_version = version
        self._emit("version_publish", ts_ms, **fields)
        return version

    # -- rollout leases ---------------------------------------------------

    def grant_lease(self, worker_id: str, prompt_ids: List[str], ttl_ms: int, ts_ms: int) -> Dict[str, object]:
        lease_id = "lease-%04d" % (self._lease_counter + 1)
        fields: Dict[str, object] = {
            "lease_id": lease_id,
            "worker_id": worker_id,
            "version": self.current_version,
            "prompt_ids": prompt_ids,
            "ttl_ms": ttl_ms,
        }
        self._dry_validate("lease_grant", ts_ms, fields)
        self.quota.acquire("rollout")
        self._lease_counter += 1
        self.leases[lease_id] = {
            "lease_id": lease_id,
            "worker_id": worker_id,
            "version": self.current_version,
            "prompt_ids": list(prompt_ids),
            "ttl_ms": ttl_ms,
            "state": "active",
            "granted_ts_ms": ts_ms,
            "released_ts_ms": None,
            "sample_ids": [],
        }
        self._emit("lease_grant", ts_ms, **fields)
        return {
            "lease_id": lease_id,
            "worker_id": worker_id,
            "version": self.current_version,
            "prompt_ids": list(prompt_ids),
            "ttl_ms": ttl_ms,
        }

    def release_lease(self, lease_id: str, ts_ms: int) -> None:
        lease = self.leases.get(lease_id)
        if lease is None:
            raise SchedulerError("unknown lease: %r" % (lease_id,))
        if lease["state"] != "active":
            raise SchedulerError("lease %s not active (state=%s)" % (lease_id, lease["state"]))
        fields: Dict[str, object] = {"lease_id": lease_id, "worker_id": lease["worker_id"]}
        self._dry_validate("lease_release", ts_ms, fields)
        lease["state"] = "released"
        lease["released_ts_ms"] = ts_ms
        self.quota.release("rollout")
        self._emit("lease_release", ts_ms, **fields)

    # -- rollout samples --------------------------------------------------

    def rollout_start(self, sample_id: str, lease_id: str, prompt_id: str, ts_ms: int) -> None:
        lease = self.leases.get(lease_id)
        if lease is None:
            raise SchedulerError("unknown lease: %r" % (lease_id,))
        if lease["state"] != "active":
            raise SchedulerError("lease %s not active (state=%s)" % (lease_id, lease["state"]))
        if sample_id in self.samples:
            raise SchedulerError("duplicate sample_id: %r" % (sample_id,))
        if prompt_id not in lease["prompt_ids"]:
            raise SchedulerError("prompt_id %r not in lease %s" % (prompt_id, lease_id))
        fields: Dict[str, object] = {
            "sample_id": sample_id,
            "lease_id": lease_id,
            "worker_id": lease["worker_id"],
            "prompt_id": prompt_id,
            "policy_version": lease["version"],
        }
        self._dry_validate("rollout_start", ts_ms, fields)
        self.samples[sample_id] = {
            "sample_id": sample_id,
            "lease_id": lease_id,
            "worker_id": lease["worker_id"],
            "prompt_id": prompt_id,
            "policy_version": lease["version"],
            "state": "running",
            "start_ts_ms": ts_ms,
            "finish_ts_ms": None,
            "completion": None,
            "reward": None,
            "parse_ok": None,
            "ingest_ts_ms": None,
            "lag": None,
            "step": None,
        }
        lease["sample_ids"].append(sample_id)
        self._emit("rollout_start", ts_ms, **fields)

    def rollout_finish(
        self,
        sample_id: str,
        completion: str,
        reward: float,
        parse_ok: bool,
        ts_ms: int,
    ) -> None:
        sample = self.samples.get(sample_id)
        if sample is None:
            raise SchedulerError("unknown sample: %r" % (sample_id,))
        if sample["state"] != "running":
            raise SchedulerError("sample %s not running (state=%s)" % (sample_id, sample["state"]))
        fields: Dict[str, object] = {
            "sample_id": sample_id,
            "lease_id": sample["lease_id"],
            "worker_id": sample["worker_id"],
            "prompt_id": sample["prompt_id"],
            "policy_version": sample["policy_version"],
            "completion": completion,
            "reward": reward,
            "parse_ok": parse_ok,
        }
        self._dry_validate("rollout_finish", ts_ms, fields)
        sample["completion"] = completion
        sample["reward"] = reward
        sample["parse_ok"] = parse_ok
        sample["finish_ts_ms"] = ts_ms
        sample["state"] = "finished"
        self._emit("rollout_finish", ts_ms, **fields)

    # -- staleness filter -------------------------------------------------

    def ingest(self, sample_id: str, ts_ms: int) -> bool:
        """Accept a finished sample into the learner queue or discard it stale."""
        sample = self.samples.get(sample_id)
        if sample is None:
            raise SchedulerError("unknown sample: %r" % (sample_id,))
        if sample["state"] != "finished":
            raise SchedulerError("sample %s not finished (state=%s)" % (sample_id, sample["state"]))
        lag = self.current_version - int(sample["policy_version"])
        if lag <= self.max_staleness:
            sample["state"] = "accepted"
            sample["ingest_ts_ms"] = ts_ms
            sample["lag"] = lag
            self.queue.append(sample_id)
            return True
        fields: Dict[str, object] = {
            "sample_id": sample_id,
            "policy_version": sample["policy_version"],
            "consume_version": self.current_version,
            "lag": lag,
        }
        self._dry_validate("sample_discard_stale", ts_ms, fields)
        sample["state"] = "discarded_stale"
        sample["ingest_ts_ms"] = ts_ms
        sample["lag"] = lag
        self._emit("sample_discard_stale", ts_ms, **fields)
        return False

    # -- learner steps ----------------------------------------------------

    def begin_learner_step(self, step: int, ts_ms: int, max_samples: Optional[int] = None) -> Dict[str, object]:
        if max_samples is not None and (not _is_int(max_samples) or max_samples <= 0):
            raise SchedulerError("max_samples must be int > 0, got %r" % (max_samples,))
        # learner quota is checked first: an exhausted slot is QuotaExceeded even
        # when a step is still open (with the default limit of 1 they coincide).
        if self.quota.in_use["learner"] >= self.quota.limits["learner"]:
            raise QuotaExceeded(
                "learner quota exceeded: %d/%d in use"
                % (self.quota.in_use["learner"], self.quota.limits["learner"])
            )
        if self._open_step is not None:
            raise SchedulerError("learner step %s already open" % (self._open_step["step"],))
        take = len(self.queue) if max_samples is None else min(max_samples, len(self.queue))
        sample_ids = list(self.queue[:take])
        consume_version = self.current_version
        fields: Dict[str, object] = {
            "step": step,
            "consume_version": consume_version,
            "sample_ids": sample_ids,
        }
        self._dry_validate("learner_step_start", ts_ms, fields)
        self.quota.acquire("learner")
        del self.queue[:take]
        for sid in sample_ids:
            self.samples[sid]["state"] = "consumed"
            self.samples[sid]["step"] = step
        self._open_step = {
            "step": step,
            "sample_ids": sample_ids,
            "consume_version": consume_version,
            "start_ts_ms": ts_ms,
        }
        self._emit("learner_step_start", ts_ms, **fields)
        return {"step": step, "consume_version": consume_version, "sample_ids": sample_ids}

    def finish_learner_step(self, step: int, train_reward_mean: float, ts_ms: int) -> Dict[str, object]:
        if self._open_step is None:
            raise SchedulerError("no open learner step")
        if self._open_step["step"] != step:
            raise SchedulerError("learner step mismatch: open=%s finish=%s" % (self._open_step["step"], step))
        busy_ms = ts_ms - int(self._open_step["start_ts_ms"])
        n_samples = len(self._open_step["sample_ids"])
        fields: Dict[str, object] = {
            "step": step,
            "train_reward_mean": train_reward_mean,
            "n_samples": n_samples,
            "busy_ms": busy_ms,
        }
        self._dry_validate("learner_step_finish", ts_ms, fields)
        self.quota.release("learner")
        self._open_step = None
        self._emit("learner_step_finish", ts_ms, **fields)
        return {"step": step, "n_samples": n_samples, "busy_ms": busy_ms}

    # -- introspection ----------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        sample_states: Dict[str, int] = {}
        for sample in self.samples.values():
            st = sample["state"]
            sample_states[st] = sample_states.get(st, 0) + 1
        active_leases = sum(1 for lease in self.leases.values() if lease["state"] == "active")
        return {
            "current_version": self.current_version,
            "versions": len(self.versions),
            "events": len(self.events),
            "counts": dict(self.counts),
            "queue": len(self.queue),
            "samples": sample_states,
            "active_leases": active_leases,
            "open_step": None if self._open_step is None else self._open_step["step"],
            "quota": self.quota.snapshot(),
        }

    def validate(self) -> None:
        validate_stream(self.events)


def _run_selftest_scenario():
    """Deterministic FR-702 scenario: version chain, two leases, staleness boundary."""
    sched = Scheduler(max_staleness=2, quota={"rollout": 2, "learner": 1})
    sched.publish_version("sha-v1", 1, 100)
    lease1 = sched.grant_lease("worker-a", ["p000", "p001"], 60000, 110)
    lid1 = str(lease1["lease_id"])
    sched.rollout_start("s0", lid1, "p000", 120)
    sched.rollout_start("s1", lid1, "p001", 121)
    sched.rollout_finish("s0", " 3", 1.0, True, 140)
    sched.rollout_finish("s1", " 9", 0.0, True, 160)
    sched.release_lease(lid1, 170)
    sched.publish_version("sha-v2", 2, 180)
    sched.publish_version("sha-v3", 3, 190)
    acc0 = sched.ingest("s0", 200)
    acc1 = sched.ingest("s1", 201)
    sched.begin_learner_step(1, 202)
    sched.finish_learner_step(1, 0.5, 222)
    lease2 = sched.grant_lease("worker-b", ["p002"], 60000, 230)
    lid2 = str(lease2["lease_id"])
    sched.rollout_start("s2", lid2, "p002", 231)
    sched.rollout_finish("s2", " 5", 1.0, True, 240)
    sched.release_lease(lid2, 245)
    sched.publish_version("sha-v4", 4, 250)
    sched.publish_version("sha-v5", 5, 260)
    sched.publish_version("sha-v6", 6, 270)
    acc2 = sched.ingest("s2", 280)
    sched.validate()
    st = sched.stats()
    consumed = int(st["samples"].get("consumed", 0))
    accepted = consumed + int(st["samples"].get("accepted", 0))
    doc = {
        "ok": acc0 is True and acc1 is True and acc2 is False,
        "schema": EVENT_SCHEMA_VERSION,
        "events": st["events"],
        "counts": st["counts"],
        "accepted": accepted,
        "consumed": consumed,
        "discarded_stale": int(st["samples"].get("discarded_stale", 0)),
        "current_version": st["current_version"],
        "versions": st["versions"],
        "queue": st["queue"],
    }
    return sched, doc


def run_selftest() -> Dict[str, Any]:
    """Run the FR-702 scenario twice; report summary + determinism check."""
    sched_a, doc_a = _run_selftest_scenario()
    sched_b, doc_b = _run_selftest_scenario()
    deterministic = dump_events(sched_a.events) == dump_events(sched_b.events) and doc_a == doc_b
    doc = dict(doc_a)
    doc["deterministic"] = deterministic
    doc["ok"] = bool(doc_a["ok"] and deterministic)
    return doc
