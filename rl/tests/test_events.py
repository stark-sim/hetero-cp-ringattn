from __future__ import annotations

import unittest

from rl.events import (
    EVENT_FIELDS,
    EVENT_KINDS,
    EventError,
    dump_events,
    load_events,
    make_event,
    validate_event,
    validate_stream,
)


def sample_fields(kind):
    """One valid field payload per rl-event-v0 kind."""
    return {
        "lease_grant": {
            "lease_id": "lease-0001", "worker_id": "worker-a", "version": 1,
            "prompt_ids": ["p000", "p001"], "ttl_ms": 60000,
        },
        "lease_release": {"lease_id": "lease-0001", "worker_id": "worker-a"},
        "rollout_start": {
            "sample_id": "s0", "lease_id": "lease-0001", "worker_id": "worker-a",
            "prompt_id": "p000", "policy_version": 1,
        },
        "rollout_finish": {
            "sample_id": "s0", "lease_id": "lease-0001", "worker_id": "worker-a",
            "prompt_id": "p000", "policy_version": 1,
            "completion": " 3", "reward": 1.0, "parse_ok": True,
        },
        "sample_discard_stale": {
            "sample_id": "s2", "policy_version": 3, "consume_version": 6, "lag": 3,
        },
        "learner_step_start": {"step": 1, "consume_version": 3, "sample_ids": ["s0", "s1"]},
        "learner_step_finish": {"step": 1, "train_reward_mean": 0.5, "n_samples": 2, "busy_ms": 20},
        "version_publish": {
            "version": 1, "parent_version": 0, "adapter_sha256": "sha-v1", "train_steps": 1,
        },
    }[kind]


class TestMakeEvent(unittest.TestCase):
    def test_all_kinds_valid(self):
        self.assertEqual(len(EVENT_KINDS), 8)
        for kind in EVENT_KINDS:
            ev = make_event(kind, 0, 100, **sample_fields(kind))
            self.assertEqual(ev["schema"], "rl-event-v0")
            self.assertEqual(ev["kind"], kind)
            self.assertEqual(ev["seq"], 0)
            self.assertEqual(ev["ts_ms"], 100)
            validate_event(ev, expected_seq=0)
            for field in EVENT_FIELDS[kind]:
                self.assertIn(field, ev)

    def test_unknown_kind(self):
        with self.assertRaises(EventError):
            make_event("bogus", 0, 100)

    def test_missing_every_required_field(self):
        for kind in EVENT_KINDS:
            for field in EVENT_FIELDS[kind]:
                fields = sample_fields(kind)
                del fields[field]
                ev = {"schema": "rl-event-v0", "seq": 0, "ts_ms": 100, "kind": kind}
                ev.update(fields)
                with self.assertRaises(EventError):
                    validate_event(ev)

    def test_parent_version_null_allowed(self):
        fields = sample_fields("version_publish")
        fields["parent_version"] = None
        ev = make_event("version_publish", 0, 100, **fields)
        self.assertIsNone(ev["parent_version"])

    def test_extra_fields_forward_compatible(self):
        fields = sample_fields("lease_release")
        fields["note"] = "extra"
        ev = make_event("lease_release", 0, 100, **fields)
        self.assertEqual(ev["note"], "extra")


class TestValidateEventRejects(unittest.TestCase):
    def _ev(self, kind, **over):
        fields = sample_fields(kind)
        fields.update(over)
        ev = {"schema": "rl-event-v0", "seq": 0, "ts_ms": 100, "kind": kind}
        ev.update(fields)
        return ev

    def test_bad_schema(self):
        ev = self._ev("lease_release")
        ev["schema"] = "rl-event-v9"
        with self.assertRaises(EventError):
            validate_event(ev)

    def test_bad_seq_and_ts(self):
        ev = self._ev("lease_release")
        ev["seq"] = -1
        with self.assertRaises(EventError):
            validate_event(ev)
        ev = self._ev("lease_release")
        ev["seq"] = True
        with self.assertRaises(EventError):
            validate_event(ev)
        ev = self._ev("lease_release")
        ev["ts_ms"] = -5
        with self.assertRaises(EventError):
            validate_event(ev)
        ev = self._ev("lease_release")
        with self.assertRaises(EventError):
            validate_event(ev, expected_seq=1)

    def test_wrong_types(self):
        bad = [
            ("rollout_finish", {"reward": True}),
            ("rollout_finish", {"reward": "1.0"}),
            ("rollout_finish", {"parse_ok": 1}),
            ("rollout_finish", {"completion": 3}),
            ("lease_grant", {"ttl_ms": -1}),
            ("lease_grant", {"ttl_ms": 1.5}),
            ("lease_grant", {"prompt_ids": "p000"}),
            ("lease_grant", {"prompt_ids": [0, 1]}),
            ("lease_grant", {"worker_id": 7}),
            ("learner_step_start", {"sample_ids": [1]}),
            ("learner_step_finish", {"train_reward_mean": False}),
            ("version_publish", {"parent_version": -1}),
            ("version_publish", {"parent_version": True}),
            ("version_publish", {"version": "1"}),
            ("sample_discard_stale", {"lag": -1}),
        ]
        for kind, over in bad:
            with self.assertRaises(EventError, msg="%s %r" % (kind, over)):
                validate_event(self._ev(kind, **over))

    def test_non_dict_event(self):
        with self.assertRaises(EventError):
            validate_event(["not", "a", "dict"])  # type: ignore[arg-type]


class TestStream(unittest.TestCase):
    def _stream(self):
        kinds = list(EVENT_KINDS)
        events = []
        for i, kind in enumerate(kinds):
            events.append(make_event(kind, i, 100 + 10 * i, **sample_fields(kind)))
        return events

    def test_valid_stream(self):
        events = self._stream()
        validate_stream(events)
        validate_stream([])

    def test_roundtrip_jsonl(self):
        events = self._stream()
        text = dump_events(events)
        self.assertTrue(text.endswith("\n"))
        loaded = load_events(text)
        self.assertEqual(loaded, events)
        # blank lines tolerated
        self.assertEqual(load_events("\n" + text + "\n\n"), events)

    def test_seq_gap_and_duplicate(self):
        events = self._stream()
        gap = [events[0], events[2]]
        with self.assertRaises(EventError):
            validate_stream(gap)
        dup = [events[0], events[0]]
        with self.assertRaises(EventError):
            validate_stream(dup)

    def test_ts_regression(self):
        events = self._stream()
        events[1] = dict(events[1])
        events[1]["ts_ms"] = events[0]["ts_ms"] - 1
        with self.assertRaises(EventError):
            validate_stream(events)
        with self.assertRaises(EventError):
            dump_events(events)

    def test_bad_json_lines(self):
        with self.assertRaises(EventError):
            load_events("{not json}\n")
        with self.assertRaises(EventError):
            load_events("[1, 2, 3]\n")
        # valid JSON but invalid event schema
        with self.assertRaises(EventError):
            load_events('{"schema": "rl-event-v0", "seq": 0, "ts_ms": 0, "kind": "nope"}\n')


if __name__ == "__main__":
    unittest.main()
