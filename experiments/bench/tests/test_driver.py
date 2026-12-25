"""Unit tests for trace-driven HTTP driver (005-e2-dispatch-comparison, FR-502)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.bench.driver import (
    load_prompts,
    parse_coord_request_id,
    plan_schedule,
    run_drive,
)
from experiments.bench.trace_gen import dump_jsonl

RESPONSE_KEYS = {
    "trace_request_id",
    "arrival_ms",
    "send_at_ms",
    "coord_request_id",
    "http_code",
    "wall_ms",
    "usage",
    "finish_reason",
    "driver_error",
}


def _trace(rid, arrival_ms, kind="short", prompt_tokens=32, max_out=2, **extra):
    rec = {
        "request_id": rid,
        "arrival_ms": arrival_ms,
        "kind": kind,
        "prompt_tokens": prompt_tokens,
        "max_output_tokens": max_out,
    }
    rec.update(extra)
    return rec


def _completion_payload(cid, text="ok", finish_reason="length", usage=None):
    if usage is None:
        usage = {"prompt_tokens": 32, "completion_tokens": 2, "total_tokens": 34}
    return {
        "id": f"hcp-completion-{cid}",
        "object": "text_completion",
        "created": 1798182868,
        "model": "qwen2-0.5b",
        "choices": [
            {
                "text": text,
                "index": 0,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


class _FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return json.dumps(self._payload).encode("utf-8")


def _write_jsonl(path, records):
    Path(path).write_text(dump_jsonl(records), encoding="utf-8")


def _read_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


class PlanScheduleTest(unittest.TestCase):
    def test_stable_sort_and_send_offsets(self):
        trace = [
            _trace("a", 120, prompt_tokens=32, max_out=2),
            _trace("b", 0, prompt_tokens=64, max_out=3, kind="long"),
            _trace("c", 120, prompt_tokens=96, max_out=4),
            _trace("d", 50, prompt_tokens=32, max_out=2),
        ]
        plan = plan_schedule(trace)
        self.assertEqual(
            [item["trace_request_id"] for item in plan], ["b", "d", "a", "c"]
        )
        self.assertEqual([item["arrival_ms"] for item in plan], [0, 50, 120, 120])
        self.assertEqual([item["send_at_ms"] for item in plan], [0, 50, 120, 120])
        self.assertEqual(plan[0]["prompt_tokens"], 64)
        self.assertEqual(plan[0]["max_output_tokens"], 3)
        self.assertEqual(plan[0]["kind"], "long")

    def test_empty_trace(self):
        self.assertEqual(plan_schedule([]), [])

    def test_invalid_records_rejected(self):
        bad_cases = [
            [_trace("a", -1)],
            [dict(_trace("a", 0), arrival_ms=-5)],
            [dict(_trace("a", 0), arrival_ms="0")],
            [dict(_trace("a", 0), arrival_ms=True)],
            [{"request_id": "a", "arrival_ms": 0}],
            [dict(_trace("a", 0), prompt_tokens=0)],
            [dict(_trace("a", 0), max_output_tokens=0)],
            [dict(_trace("", 0))],
            ["not-a-dict"],
        ]
        for trace in bad_cases:
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    plan_schedule(trace)


class LoadPromptsTest(unittest.TestCase):
    def test_loads_distinct_prompt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "prompt_32.txt").write_text("short text", encoding="utf-8")
            Path(tmp, "prompt_128.txt").write_text("long text", encoding="utf-8")
            trace = [
                _trace("r1", 0, prompt_tokens=128),
                _trace("r2", 10, prompt_tokens=32),
                _trace("r3", 20, prompt_tokens=128),
            ]
            prompts = load_prompts(trace, tmp)
            self.assertEqual(prompts, {32: "short text", 128: "long text"})
            self.assertEqual(load_prompts([], tmp), {})

    def test_custom_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "p_16.txt").write_text("x", encoding="utf-8")
            prompts = load_prompts(
                [_trace("r1", 0, prompt_tokens=16)], tmp, prefix="p_"
            )
            self.assertEqual(prompts, {16: "x"})

    def test_missing_prompt_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "prompt_32.txt").write_text("short", encoding="utf-8")
            trace = [
                _trace("r1", 0, prompt_tokens=32),
                _trace("r2", 10, prompt_tokens=64),
                _trace("r3", 20, prompt_tokens=96),
            ]
            with self.assertRaises(ValueError) as ctx:
                load_prompts(trace, tmp)
            msg = str(ctx.exception)
            self.assertIn("prompt_64.txt", msg)
            self.assertIn("prompt_96.txt", msg)
            self.assertNotIn("prompt_32.txt", msg)


class ParseCoordRequestIdTest(unittest.TestCase):
    def test_valid_ids(self):
        self.assertEqual(
            parse_coord_request_id({"id": "hcp-completion-1"}), 1
        )
        self.assertEqual(
            parse_coord_request_id({"id": "hcp-completion-42"}), 42
        )
        self.assertEqual(
            parse_coord_request_id(_completion_payload(7)), 7
        )

    def test_invalid_or_missing_ids(self):
        cases = [
            {},
            {"id": None},
            {"id": 12},
            {"id": ""},
            {"id": "completion-3"},
            {"id": "hcp-completion-"},
            {"id": "hcp-completion-abc"},
            {"id": "hcp-completion-0"},
            {"id": "hcp-completion--1"},
            {"id": "hcp-completion-1.0"},
            {"id": "hcp-completion- 1"},
            {"id": "hcp-completion-1 "},
            None,
            [],
            "hcp-completion-5",
        ]
        for obj in cases:
            with self.subTest(obj=obj):
                self.assertIsNone(parse_coord_request_id(obj))


class RunDriveTest(unittest.TestCase):
    def test_success_and_rejected_response_with_out_of_order_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt_dir = os.path.join(tmp, "prompts")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(prompt_dir)
            Path(prompt_dir, "prompt_32.txt").write_text(
                "short prompt", encoding="utf-8"
            )
            Path(prompt_dir, "prompt_64.txt").write_text(
                "long prompt", encoding="utf-8"
            )
            trace = [
                _trace("r00000", 0, prompt_tokens=32, max_out=2),
                _trace("r00001", 5, "long", prompt_tokens=64, max_out=3),
            ]
            calls = []

            def fake_urlopen(req, timeout=None):
                calls.append((req, timeout))
                body = json.loads(req.data.decode("utf-8"))
                if body["prompt"] == "short prompt":
                    return _FakeResp(_completion_payload(2))
                return _FakeResp(
                    _completion_payload(
                        1,
                        text="[error: capacity: no single domain fits]",
                        finish_reason="error",
                        usage={
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                        },
                    )
                )

            with mock.patch(
                "urllib.request.urlopen", side_effect=fake_urlopen
            ):
                summary = run_drive(
                    trace,
                    "http://127.0.0.1:29799/",
                    prompt_dir,
                    out_dir,
                    timeout_s=7.5,
                    max_wall_s=60,
                )

            self.assertEqual(len(calls), 2)
            seen_prompts = {}
            for req, timeout in calls:
                self.assertEqual(timeout, 7.5)
                self.assertEqual(req.get_method(), "POST")
                self.assertEqual(
                    req.full_url, "http://127.0.0.1:29799/v1/completions"
                )
                self.assertEqual(
                    req.get_header("Content-type"), "application/json"
                )
                body = json.loads(req.data.decode("utf-8"))
                self.assertEqual(body["temperature"], 0.0)
                seen_prompts[body["prompt"]] = body["max_tokens"]
            self.assertEqual(seen_prompts, {"short prompt": 2, "long prompt": 3})

            responses = _read_jsonl(os.path.join(out_dir, "responses.jsonl"))
            self.assertEqual(len(responses), 2)
            self.assertEqual(
                [rec["trace_request_id"] for rec in responses],
                ["r00000", "r00001"],
            )
            for rec in responses:
                self.assertEqual(set(rec), RESPONSE_KEYS)
                self.assertIsInstance(rec["wall_ms"], (int, float))
                self.assertGreaterEqual(rec["wall_ms"], 0)

            rec0, rec1 = responses
            self.assertEqual(rec0["arrival_ms"], 0)
            self.assertEqual(rec0["send_at_ms"], 0)
            self.assertEqual(rec0["coord_request_id"], 2)
            self.assertEqual(rec0["http_code"], 200)
            self.assertEqual(rec0["finish_reason"], "length")
            self.assertIsNone(rec0["driver_error"])
            self.assertEqual(rec0["usage"]["completion_tokens"], 2)

            self.assertEqual(rec1["arrival_ms"], 5)
            self.assertEqual(rec1["send_at_ms"], 5)
            self.assertEqual(rec1["coord_request_id"], 1)
            self.assertEqual(rec1["http_code"], 200)
            self.assertEqual(rec1["finish_reason"], "error")
            self.assertTrue(rec1["driver_error"].startswith("finish_reason=error"))
            self.assertEqual(rec1["usage"]["completion_tokens"], 0)

            request_map = _read_jsonl(os.path.join(out_dir, "request_map.jsonl"))
            self.assertEqual(
                request_map,
                [
                    {"trace_request_id": "r00000", "coord_request_id": 2},
                    {"trace_request_id": "r00001", "coord_request_id": 1},
                ],
            )
            summary_file = json.loads(
                Path(out_dir, "drive_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                summary,
                {
                    "planned": 2,
                    "dispatched": 2,
                    "not_sent": 0,
                    "coord_ids_parsed": 2,
                    "driver_errors": 1,
                    "dry_run": False,
                },
            )
            self.assertEqual(summary_file, summary)

    def test_error_text_transport_and_http_error_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt_dir = os.path.join(tmp, "prompts")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(prompt_dir)
            Path(prompt_dir, "prompt_32.txt").write_text("p32", encoding="utf-8")
            Path(prompt_dir, "prompt_64.txt").write_text("p64", encoding="utf-8")
            Path(prompt_dir, "prompt_96.txt").write_text("p96", encoding="utf-8")
            trace = [
                _trace("r00000", 0, prompt_tokens=32),
                _trace("r00001", 1, prompt_tokens=64),
                _trace("r00002", 2, prompt_tokens=96),
            ]
            http_err = urllib.error.HTTPError(
                "http://x/v1/completions",
                503,
                "unavailable",
                {},
                io.BytesIO(b"unavailable"),
            )

            def fake_urlopen(req, timeout=None):
                body = json.loads(req.data.decode("utf-8"))
                if body["prompt"] == "p32":
                    return _FakeResp(
                        _completion_payload(
                            3, text="[error: boom]", finish_reason="stop"
                        )
                    )
                if body["prompt"] == "p64":
                    raise urllib.error.URLError("connection refused")
                raise http_err

            with mock.patch(
                "urllib.request.urlopen", side_effect=fake_urlopen
            ):
                summary = run_drive(
                    trace, "http://x", prompt_dir, out_dir, timeout_s=2
                )

            responses = _read_jsonl(os.path.join(out_dir, "responses.jsonl"))
            by_id = {rec["trace_request_id"]: rec for rec in responses}
            self.assertEqual(len(responses), 3)

            r0 = by_id["r00000"]
            self.assertEqual(r0["coord_request_id"], 3)
            self.assertEqual(r0["http_code"], 200)
            self.assertTrue(r0["driver_error"].startswith("error_text:"))
            self.assertIn("[error: boom]", r0["driver_error"])

            r1 = by_id["r00001"]
            self.assertIsNone(r1["coord_request_id"])
            self.assertIsNone(r1["http_code"])
            self.assertIsNone(r1["usage"])
            self.assertIsNone(r1["finish_reason"])
            self.assertIn("URLError", r1["driver_error"])
            self.assertIn("connection refused", r1["driver_error"])

            r2 = by_id["r00002"]
            self.assertIsNone(r2["coord_request_id"])
            self.assertEqual(r2["http_code"], 503)
            self.assertEqual(r2["driver_error"], "http_error: 503")

            request_map = _read_jsonl(os.path.join(out_dir, "request_map.jsonl"))
            self.assertEqual(
                request_map,
                [{"trace_request_id": "r00000", "coord_request_id": 3}],
            )
            self.assertEqual(
                summary,
                {
                    "planned": 3,
                    "dispatched": 3,
                    "not_sent": 0,
                    "coord_ids_parsed": 1,
                    "driver_errors": 3,
                    "dry_run": False,
                },
            )

    def test_max_wall_marks_remaining_not_sent(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt_dir = os.path.join(tmp, "prompts")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(prompt_dir)
            Path(prompt_dir, "prompt_32.txt").write_text("p32", encoding="utf-8")
            trace = [
                _trace("r00000", 0, prompt_tokens=32),
                _trace("r00001", 5000, prompt_tokens=32),
            ]

            def fake_urlopen(req, timeout=None):
                return _FakeResp(_completion_payload(1))

            with mock.patch(
                "urllib.request.urlopen", side_effect=fake_urlopen
            ) as mocked:
                summary = run_drive(
                    trace,
                    "http://x",
                    prompt_dir,
                    out_dir,
                    timeout_s=1,
                    max_wall_s=0.05,
                )
            self.assertEqual(mocked.call_count, 1)
            responses = _read_jsonl(os.path.join(out_dir, "responses.jsonl"))
            self.assertEqual(len(responses), 2)
            self.assertEqual(responses[0]["coord_request_id"], 1)
            self.assertIsNone(responses[0]["driver_error"])
            self.assertEqual(responses[1]["trace_request_id"], "r00001")
            self.assertEqual(responses[1]["driver_error"], "not_sent")
            self.assertIsNone(responses[1]["http_code"])
            self.assertIsNone(responses[1]["wall_ms"])
            self.assertIsNone(responses[1]["coord_request_id"])
            self.assertEqual(
                summary,
                {
                    "planned": 2,
                    "dispatched": 1,
                    "not_sent": 1,
                    "coord_ids_parsed": 1,
                    "driver_errors": 0,
                    "dry_run": False,
                },
            )

    def test_missing_prompt_fails_before_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            trace = [_trace("r00000", 0, prompt_tokens=32)]
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=AssertionError("network must not be touched"),
            ) as mocked:
                with self.assertRaises(ValueError):
                    run_drive(
                        trace,
                        "http://127.0.0.1:1",
                        os.path.join(tmp, "empty"),
                        out_dir,
                        timeout_s=1,
                    )
            self.assertEqual(mocked.call_count, 0)
            self.assertFalse(
                os.path.exists(os.path.join(out_dir, "responses.jsonl"))
            )

    def test_dry_run_writes_plan_without_network_or_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            trace = [
                _trace("r00000", 10, prompt_tokens=32),
                _trace("r00001", 0, prompt_tokens=64, max_out=3),
            ]
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=AssertionError("network must not be touched"),
            ) as mocked:
                summary = run_drive(
                    trace,
                    "http://127.0.0.1:1",
                    os.path.join(tmp, "no-prompts"),
                    out_dir,
                    dry_run=True,
                )
            self.assertEqual(mocked.call_count, 0)
            self.assertEqual(
                summary,
                {
                    "planned": 2,
                    "dispatched": 0,
                    "not_sent": 0,
                    "coord_ids_parsed": 0,
                    "driver_errors": 0,
                    "dry_run": True,
                },
            )
            plan = json.loads(
                Path(out_dir, "plan.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                [item["trace_request_id"] for item in plan], ["r00001", "r00000"]
            )
            self.assertEqual([item["send_at_ms"] for item in plan], [0, 10])
            self.assertEqual(os.listdir(out_dir), ["plan.json"])


class DriverCliTest(unittest.TestCase):
    def _run(self, *args):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        return subprocess.run(
            [sys.executable, "-m", "experiments.bench.cli", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )

    def test_cli_drive_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "trace.jsonl")
            _write_jsonl(
                trace_path,
                [
                    _trace("r00000", 10, prompt_tokens=32),
                    _trace("r00001", 0, prompt_tokens=64, max_out=3),
                ],
            )
            out_dir = os.path.join(tmp, "out")
            proc = self._run(
                "drive",
                "--trace",
                trace_path,
                "--base-url",
                "http://127.0.0.1:1",
                "--prompt-dir",
                os.path.join(tmp, "missing-prompts"),
                "--out-dir",
                out_dir,
                "--dry-run",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lines = [
                ln for ln in proc.stdout.splitlines() if ln.startswith("DRY-RUN ")
            ]
            self.assertEqual(len(lines), 2)
            self.assertIn("DRY-RUN r00001", lines[0])
            self.assertIn("send_at_ms=0", lines[0])
            self.assertIn("DRY-RUN r00000", lines[1])
            self.assertIn("send_at_ms=10", lines[1])
            self.assertIn("dry-run: 2 planned request(s)", proc.stdout)
            plan = json.loads(
                Path(out_dir, "plan.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                [item["trace_request_id"] for item in plan], ["r00001", "r00000"]
            )
            self.assertFalse(os.path.exists(os.path.join(out_dir, "responses.jsonl")))

    def test_cli_drive_missing_prompt_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "trace.jsonl")
            _write_jsonl(trace_path, [_trace("r00000", 0, prompt_tokens=32)])
            out_dir = os.path.join(tmp, "out")
            proc = self._run(
                "drive",
                "--trace",
                trace_path,
                "--base-url",
                "http://127.0.0.1:1",
                "--prompt-dir",
                os.path.join(tmp, "empty"),
                "--out-dir",
                out_dir,
                "--timeout-s",
                "1",
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing prompt file", proc.stderr)
            self.assertFalse(os.path.exists(os.path.join(out_dir, "responses.jsonl")))


if __name__ == "__main__":
    unittest.main()
