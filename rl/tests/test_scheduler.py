from __future__ import annotations

import unittest

from rl.events import dump_events
from rl.scheduler import Quota, QuotaExceeded, Scheduler, SchedulerError, run_selftest


def produce_sample(sched, lease_id, sample_id, prompt_id, start_ts, finish_ts, reward=1.0):
    sched.rollout_start(sample_id, lease_id, prompt_id, start_ts)
    sched.rollout_finish(sample_id, " 3", reward, True, finish_ts)


class TestVersions(unittest.TestCase):
    def test_initial_base_version(self):
        s = Scheduler()
        self.assertEqual(s.current_version, 0)
        self.assertEqual(s.versions[0]["adapter_sha256"], "base")
        self.assertIsNone(s.versions[0]["parent_version"])

    def test_publish_chain(self):
        s = Scheduler()
        self.assertEqual(s.publish_version("sha-1", 1, 100), 1)
        self.assertEqual(s.current_version, 1)
        self.assertEqual(s.versions[1]["parent_version"], 0)
        self.assertEqual(s.publish_version("sha-2", 2, 110), 2)
        # explicit parent (branch pointer) allowed if it is a known version
        self.assertEqual(s.publish_version("sha-3", 3, 120, parent_version=1), 3)
        self.assertEqual(s.versions[3]["parent_version"], 1)
        self.assertEqual(s.current_version, 3)
        pubs = [ev for ev in s.events if ev["kind"] == "version_publish"]
        self.assertEqual([ev["version"] for ev in pubs], [1, 2, 3])
        self.assertEqual([ev["parent_version"] for ev in pubs], [0, 1, 1])
        self.assertEqual(pubs[0]["adapter_sha256"], "sha-1")
        s.validate()

    def test_publish_unknown_parent(self):
        s = Scheduler()
        with self.assertRaises(SchedulerError):
            s.publish_version("sha-1", 1, 100, parent_version=9)
        self.assertEqual(s.current_version, 0)
        self.assertEqual(s.events, [])

    def test_publish_bad_fields(self):
        s = Scheduler()
        with self.assertRaises(SchedulerError):
            s.publish_version("sha-1", -1, 100)
        with self.assertRaises(SchedulerError):
            s.publish_version(123, 1, 100)  # type: ignore[arg-type]
        self.assertEqual(s.events, [])


class TestLeases(unittest.TestCase):
    def test_lease_binds_grant_version(self):
        s = Scheduler()
        s.publish_version("sha-1", 1, 100)
        lease = s.grant_lease("worker-a", ["p000", "p001"], 60000, 110)
        self.assertEqual(lease["lease_id"], "lease-0001")
        self.assertEqual(lease["version"], 1)
        s.publish_version("sha-2", 2, 120)
        # later publish does not retarget an existing lease
        s.rollout_start("s0", "lease-0001", "p000", 130)
        self.assertEqual(s.samples["s0"]["policy_version"], 1)
        self.assertEqual(s.leases["lease-0001"]["version"], 1)
        grant = s.events[1]
        self.assertEqual(grant["kind"], "lease_grant")
        self.assertEqual(grant["version"], 1)
        self.assertEqual(grant["prompt_ids"], ["p000", "p001"])
        self.assertEqual(grant["ttl_ms"], 60000)

    def test_release_lifecycle_and_errors(self):
        s = Scheduler()
        s.grant_lease("worker-a", ["p000"], 1000, 100)
        self.assertEqual(s.quota.in_use["rollout"], 1)
        s.release_lease("lease-0001", 110)
        self.assertEqual(s.quota.in_use["rollout"], 0)
        self.assertEqual(s.leases["lease-0001"]["state"], "released")
        with self.assertRaises(SchedulerError):
            s.release_lease("lease-0001", 120)
        with self.assertRaises(SchedulerError):
            s.release_lease("lease-9999", 130)
        self.assertEqual(s.counts.get("lease_release"), 1)

    def test_rollout_requires_active_lease(self):
        s = Scheduler()
        s.grant_lease("worker-a", ["p000"], 1000, 100)
        s.release_lease("lease-0001", 110)
        with self.assertRaises(SchedulerError):
            s.rollout_start("s0", "lease-0001", "p000", 120)
        with self.assertRaises(SchedulerError):
            s.rollout_start("s0", "lease-9999", "p000", 120)


class TestRolloutStateMachine(unittest.TestCase):
    def setUp(self):
        self.s = Scheduler()
        self.s.grant_lease("worker-a", ["p000", "p001"], 60000, 100)

    def test_start_finish_and_errors(self):
        s = self.s
        with self.assertRaises(SchedulerError):
            s.rollout_start("s0", "lease-0001", "p999", 110)  # prompt not in lease
        with self.assertRaises(SchedulerError):
            s.rollout_finish("s0", " 3", 1.0, True, 110)  # finish before start
        s.rollout_start("s0", "lease-0001", "p000", 110)
        with self.assertRaises(SchedulerError):
            s.rollout_start("s0", "lease-0001", "p001", 111)  # duplicate
        s.rollout_finish("s0", " 3", 1.0, True, 120)
        with self.assertRaises(SchedulerError):
            s.rollout_finish("s0", " 3", 1.0, True, 125)  # double finish
        smp = s.samples["s0"]
        self.assertEqual(smp["state"], "finished")
        self.assertEqual(smp["completion"], " 3")
        self.assertEqual(smp["reward"], 1.0)
        self.assertTrue(smp["parse_ok"])
        self.assertEqual(smp["finish_ts_ms"], 120)
        self.assertEqual(s.leases["lease-0001"]["sample_ids"], ["s0"])
        fin = [ev for ev in s.events if ev["kind"] == "rollout_finish"][0]
        self.assertEqual(fin["worker_id"], "worker-a")
        self.assertEqual(fin["policy_version"], 0)
        self.assertEqual(fin["reward"], 1.0)

    def test_ingest_requires_finished(self):
        s = self.s
        s.rollout_start("s0", "lease-0001", "p000", 110)
        with self.assertRaises(SchedulerError):
            s.ingest("s0", 120)
        with self.assertRaises(SchedulerError):
            s.ingest("nope", 120)

    def test_ingest_twice_rejected(self):
        s = self.s
        produce_sample(s, "lease-0001", "s0", "p000", 110, 120)
        self.assertTrue(s.ingest("s0", 130))
        with self.assertRaises(SchedulerError):
            s.ingest("s0", 140)

    def test_bad_finish_fields_rejected_without_state_change(self):
        s = self.s
        s.rollout_start("s0", "lease-0001", "p000", 110)
        with self.assertRaises(SchedulerError):
            s.rollout_finish("s0", " 3", True, True, 120)  # bool reward invalid
        self.assertEqual(s.samples["s0"]["state"], "running")
        self.assertEqual(s.counts.get("rollout_finish", 0), 0)


class TestStaleness(unittest.TestCase):
    def test_boundary_accept_and_discard(self):
        s = Scheduler(max_staleness=2)
        s.publish_version("sha-1", 1, 100)
        s.grant_lease("worker-a", ["p000", "p001", "p002"], 60000, 110)
        produce_sample(s, "lease-0001", "s0", "p000", 110, 111)  # policy_version 1
        produce_sample(s, "lease-0001", "s1", "p001", 112, 113)
        produce_sample(s, "lease-0001", "s2", "p002", 114, 115)
        # bump current version 1 -> 6
        for i in range(2, 7):
            s.publish_version("sha-%d" % i, i, 140 + i)
        self.assertEqual(s.current_version, 6)
        # lag = 6 - 1 = 5 > 2 for all; add fresh lease at v6 for one accepted case
        self.assertFalse(s.ingest("s0", 200))
        self.assertEqual(s.samples["s0"]["state"], "discarded_stale")
        self.assertEqual(s.samples["s0"]["lag"], 5)
        self.assertEqual(s.queue, [])
        disc = [ev for ev in s.events if ev["kind"] == "sample_discard_stale"]
        self.assertEqual(len(disc), 1)
        self.assertEqual(disc[0]["sample_id"], "s0")
        self.assertEqual(disc[0]["policy_version"], 1)
        self.assertEqual(disc[0]["consume_version"], 6)
        self.assertEqual(disc[0]["lag"], 5)

    def test_exact_boundary(self):
        s = Scheduler(max_staleness=2)
        s.publish_version("sha-1", 1, 100)
        s.grant_lease("worker-a", ["p000", "p001"], 60000, 110)
        produce_sample(s, "lease-0001", "s0", "p000", 110, 111)
        produce_sample(s, "lease-0001", "s1", "p001", 112, 113)
        s.publish_version("sha-2", 2, 140)
        s.publish_version("sha-3", 3, 150)
        # lag == max_staleness (2) accepted
        self.assertTrue(s.ingest("s0", 200))
        self.assertEqual(s.samples["s0"]["state"], "accepted")
        self.assertEqual(s.samples["s0"]["lag"], 2)
        self.assertEqual(s.queue, ["s0"])
        # one more publish makes lag 3 -> discarded
        s.publish_version("sha-4", 4, 210)
        self.assertFalse(s.ingest("s1", 220))
        self.assertEqual(s.samples["s1"]["state"], "discarded_stale")
        self.assertEqual(s.queue, ["s0"])
        self.assertEqual(s.counts.get("sample_discard_stale"), 1)


class TestLearnerSteps(unittest.TestCase):
    def _ready(self, n=2, quota=None):
        s = Scheduler(quota=quota)
        prompts = ["p%03d" % i for i in range(n)]
        s.grant_lease("worker-a", prompts, 60000, 100)
        for i in range(n):
            produce_sample(
                s, "lease-0001", "s%d" % i, prompts[i],
                110 + 10 * i, 115 + 10 * i,
                reward=1.0 if i == 0 else 0.0,
            )
            self.assertTrue(s.ingest("s%d" % i, 118 + 10 * i))
        return s

    def test_step_consumes_queue_and_releases_quota(self):
        s = self._ready(2)
        started = s.begin_learner_step(1, 200)
        self.assertEqual(started["sample_ids"], ["s0", "s1"])
        self.assertEqual(started["consume_version"], 0)
        self.assertEqual(s.queue, [])
        self.assertEqual(s.samples["s0"]["state"], "consumed")
        self.assertEqual(s.samples["s0"]["step"], 1)
        self.assertEqual(s.quota.in_use["learner"], 1)
        finished = s.finish_learner_step(1, 0.5, 222)
        self.assertEqual(finished["n_samples"], 2)
        self.assertEqual(finished["busy_ms"], 22)
        self.assertEqual(s.quota.in_use["learner"], 0)
        self.assertIsNone(s._open_step)
        st = s.events[-1]
        self.assertEqual(st["kind"], "learner_step_finish")
        self.assertEqual(st["step"], 1)
        self.assertAlmostEqual(st["train_reward_mean"], 0.5)
        self.assertEqual(st["n_samples"], 2)
        self.assertEqual(st["busy_ms"], 22)
        start_ev = [ev for ev in s.events if ev["kind"] == "learner_step_start"][0]
        self.assertEqual(start_ev["sample_ids"], ["s0", "s1"])
        s.validate()

    def test_max_samples_leaves_remainder(self):
        s = self._ready(3)
        started = s.begin_learner_step(1, 200, max_samples=2)
        self.assertEqual(started["sample_ids"], ["s0", "s1"])
        self.assertEqual(s.queue, ["s2"])
        s.finish_learner_step(1, 0.5, 210)
        started2 = s.begin_learner_step(2, 220)
        self.assertEqual(started2["sample_ids"], ["s2"])
        s.finish_learner_step(2, 1.0, 230)
        self.assertEqual(s.queue, [])
        self.assertTrue(all(v["state"] == "consumed" for v in s.samples.values()))

    def test_step_state_errors(self):
        s = self._ready(1)
        with self.assertRaises(SchedulerError):
            s.finish_learner_step(1, 0.5, 200)  # no open step
        s.begin_learner_step(1, 200)
        with self.assertRaises(SchedulerError):
            s.begin_learner_step(2, 205)  # already open
        with self.assertRaises(SchedulerError):
            s.finish_learner_step(2, 0.5, 210)  # step mismatch
        s.finish_learner_step(1, 0.5, 210)
        with self.assertRaises(SchedulerError):
            s.finish_learner_step(1, 0.5, 220)  # closed
        with self.assertRaises(SchedulerError):
            s.begin_learner_step(3, 230, max_samples=0)

    def test_empty_queue_step_allowed(self):
        s = Scheduler()
        started = s.begin_learner_step(1, 100)
        self.assertEqual(started["sample_ids"], [])
        finished = s.finish_learner_step(1, 0.0, 110)
        self.assertEqual(finished["n_samples"], 0)
        self.assertEqual(finished["busy_ms"], 10)
        s.validate()


class TestQuota(unittest.TestCase):
    def test_rollout_quota_exceeded(self):
        s = Scheduler(quota={"rollout": 2, "learner": 1})
        s.grant_lease("w-a", ["p000"], 1000, 100)
        s.grant_lease("w-b", ["p001"], 1000, 110)
        n_events = len(s.events)
        with self.assertRaises(QuotaExceeded):
            s.grant_lease("w-c", ["p002"], 1000, 120)
        # rejected grant leaves no trace
        self.assertEqual(len(s.events), n_events)
        self.assertEqual(len(s.leases), 2)
        self.assertEqual(s.quota.in_use["rollout"], 2)
        s.release_lease("lease-0001", 130)
        lease3 = s.grant_lease("w-c", ["p002"], 1000, 140)
        self.assertEqual(lease3["lease_id"], "lease-0003")
        self.assertEqual(s.quota.in_use["rollout"], 2)

    def test_learner_quota_exceeded(self):
        s = Scheduler(quota={"rollout": 2, "learner": 1})
        s.begin_learner_step(1, 100)
        with self.assertRaises(QuotaExceeded):
            s.begin_learner_step(2, 110)
        s.finish_learner_step(1, 0.0, 120)
        s.begin_learner_step(2, 130)
        self.assertEqual(s.quota.in_use["learner"], 1)

    def test_open_step_rejected_when_quota_allows_concurrency(self):
        s = Scheduler(quota={"rollout": 2, "learner": 2})
        s.begin_learner_step(1, 100)
        with self.assertRaises(SchedulerError) as ctx:
            s.begin_learner_step(2, 110)
        self.assertNotIsInstance(ctx.exception, QuotaExceeded)
        self.assertIn("already open", str(ctx.exception))

    def test_quota_state_machine_and_snapshot(self):
        q = Quota({"rollout": 1, "learner": 1})
        self.assertEqual(q.snapshot()["rollout"], {"in_use": 0, "limit": 1, "available": 1})
        q.acquire("rollout")
        self.assertEqual(q.snapshot()["rollout"]["available"], 0)
        with self.assertRaises(QuotaExceeded):
            q.acquire("rollout")
        q.release("rollout")
        with self.assertRaises(SchedulerError):
            q.release("rollout")
        with self.assertRaises(SchedulerError):
            q.acquire("bogus")
        with self.assertRaises(SchedulerError):
            Quota({"bogus": 1})
        with self.assertRaises(SchedulerError):
            Quota({"rollout": -1})


class TestTimestampAndDeterminism(unittest.TestCase):
    def test_ts_regression_raises_without_side_effects(self):
        s = Scheduler()
        s.publish_version("sha-1", 1, 100)
        before = dump_events(s.events)
        with self.assertRaises(SchedulerError):
            s.grant_lease("w-a", ["p000"], 1000, 90)
        self.assertEqual(dump_events(s.events), before)
        self.assertEqual(s.leases, {})
        self.assertEqual(s.quota.in_use["rollout"], 0)
        # equal timestamps are allowed (non-decreasing)
        s.grant_lease("w-a", ["p000"], 1000, 100)
        self.assertEqual(s.counts.get("lease_grant"), 1)

    def test_bad_ts_type(self):
        s = Scheduler()
        with self.assertRaises(SchedulerError):
            s.publish_version("sha-1", 1, -1)
        with self.assertRaises(SchedulerError):
            s.publish_version("sha-1", 1, True)  # type: ignore[arg-type]

    def test_determinism(self):
        from rl.scheduler import _run_selftest_scenario

        sa, da = _run_selftest_scenario()
        sb, db = _run_selftest_scenario()
        self.assertEqual(dump_events(sa.events), dump_events(sb.events))
        self.assertEqual(da, db)
        self.assertEqual(sa.stats(), sb.stats())
        self.assertEqual(len(sa.events), da["events"])
        seqs = [ev["seq"] for ev in sa.events]
        self.assertEqual(seqs, list(range(len(sa.events))))


class TestRunSelftest(unittest.TestCase):
    def test_selftest_summary(self):
        doc = run_selftest()
        self.assertTrue(doc["ok"])
        self.assertTrue(doc["deterministic"])
        self.assertEqual(doc["schema"], "rl-event-v0")
        self.assertEqual(doc["events"], 19)
        self.assertEqual(doc["accepted"], 2)
        self.assertEqual(doc["consumed"], 2)
        self.assertEqual(doc["discarded_stale"], 1)
        self.assertEqual(doc["current_version"], 6)
        self.assertEqual(doc["versions"], 7)
        self.assertEqual(doc["queue"], 0)
        self.assertEqual(
            doc["counts"],
            {
                "version_publish": 6,
                "lease_grant": 2,
                "lease_release": 2,
                "rollout_start": 3,
                "rollout_finish": 3,
                "sample_discard_stale": 1,
                "learner_step_start": 1,
                "learner_step_finish": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
