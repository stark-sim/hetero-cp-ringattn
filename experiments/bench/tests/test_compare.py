"""Unit tests for multi-arm comparison (005-e2-dispatch-comparison, FR-503)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.bench.compare import (
    COMPARE_FIELDS,
    compare_reports,
    load_report,
    render_compare_markdown,
    write_comparison,
)

METRICS_A = {
    "schema_version": "bench-metrics-v0",
    "window_ms": 4000,
    "counts": {
        "total": 4,
        "finished": 3,
        "error": 1,
        "rejected": 0,
        "completed_rate": 0.75,
        "long_total": 1,
        "long_accepted": 1,
        "long_acceptance_rate": 1.0,
        "long_finished": 1,
        "long_completion_rate": 1.0,
    },
    "throughput": {"goodput_per_s": 0.5, "slo_met": 2, "slo_violated": 1},
    "latency": {
        "ttft_ms": {
            "count": 3,
            "mean": 1000.0,
            "p50": 1200.0,
            "p90": 1300.0,
            "p99": 3400.0,
        },
        "tpot_ms": {
            "count": 2,
            "mean": 70.0,
            "p50": 50.0,
            "p90": 80.0,
            "p99": 90.0,
        },
    },
    "resources": {
        "peak_mem_mb": None,
        "bytes_in": None,
        "bytes_out": None,
        "inject_count": None,
    },
    "notes": {"ttft_excluded": 1, "tpot_excluded": 2, "unmatched_events": 0},
}

METRICS_B = {
    "schema_version": "bench-metrics-v0",
    "window_ms": 5000,
    "counts": {
        "total": 4,
        "finished": 2,
        "error": 0,
        "rejected": 2,
        "completed_rate": 0.5,
        "long_total": 1,
        "long_accepted": 0,
        "long_acceptance_rate": 0.0,
        "long_finished": 0,
        "long_completion_rate": 0.0,
    },
    "throughput": {"goodput_per_s": None, "slo_met": 0, "slo_violated": 0},
    "latency": {
        "ttft_ms": {"count": 1, "mean": 200.0, "p50": 200.0, "p90": 200.0, "p99": None},
    },
}


def _report(metrics, commit="abc123", data_source="runtime:coordinator-trace", params=None, meta=None):
    payload_meta = dict(meta) if meta is not None else {
        "commit": commit,
        "data_source": data_source,
        "params": params,
    }
    return {"meta": payload_meta, "artifacts": [], "metrics": metrics}


class CompareReportsTest(unittest.TestCase):
    def test_fixed_fields_extracted_with_none_for_missing(self):
        arms = {
            "ring": _report(METRICS_A, params={"arm": "ring", "seed": "7"}),
            "cp1": _report(METRICS_B, commit=None, params=None),
        }
        cmp_result = compare_reports(arms)
        self.assertEqual(cmp_result["schema_version"], "bench-compare-v0")
        self.assertEqual(cmp_result["fields"], list(COMPARE_FIELDS))
        self.assertEqual(
            list(cmp_result["arms"].keys()), ["ring", "cp1"]
        )
        ring = cmp_result["arms"]["ring"]
        self.assertEqual(
            ring["meta"],
            {
                "commit": "abc123",
                "data_source": "runtime:coordinator-trace",
                "params": {"arm": "ring", "seed": "7"},
            },
        )
        self.assertEqual(ring["metrics"]["counts.total"], 4)
        self.assertEqual(ring["metrics"]["counts.completed_rate"], 0.75)
        self.assertEqual(ring["metrics"]["throughput.goodput_per_s"], 0.5)
        self.assertEqual(ring["metrics"]["latency.ttft_ms.p99"], 3400.0)
        self.assertEqual(ring["metrics"]["latency.tpot_ms.p50"], 50.0)
        self.assertEqual(ring["metrics"]["window_ms"], 4000)

        cp1 = cmp_result["arms"]["cp1"]
        self.assertEqual(
            cp1["meta"],
            {
                "commit": None,
                "data_source": "runtime:coordinator-trace",
                "params": None,
            },
        )
        self.assertEqual(cp1["metrics"]["counts.rejected"], 2)
        self.assertIsNone(cp1["metrics"]["throughput.goodput_per_s"])
        self.assertIsNone(cp1["metrics"]["latency.ttft_ms.p99"])
        for field in (
            "latency.tpot_ms.count",
            "latency.tpot_ms.p50",
            "latency.tpot_ms.p99",
        ):
            self.assertIsNone(cp1["metrics"][field], field)

    def test_missing_metrics_and_meta_become_none(self):
        cmp_result = compare_reports({"empty": {"metrics": {}}})
        arm = cmp_result["arms"]["empty"]
        self.assertEqual(
            arm["meta"], {"commit": None, "data_source": None, "params": None}
        )
        self.assertEqual(set(arm["metrics"]), set(COMPARE_FIELDS))
        self.assertTrue(all(val is None for val in arm["metrics"].values()))

    def test_invalid_arm_reports_rejected(self):
        with self.assertRaises(ValueError):
            compare_reports({"x": {"meta": {}}})
        with self.assertRaises(ValueError):
            compare_reports({"x": "not-a-dict"})

    def test_no_backfill_of_missing_metrics(self):
        # counts.long_accepted exists only in report metrics, not in compare
        # fields; missing nested groups stay None rather than zeroed.
        partial = {"metrics": {"counts": {"total": 2}}}
        cmp_result = compare_reports({"partial": partial})
        m = cmp_result["arms"]["partial"]["metrics"]
        self.assertEqual(m["counts.total"], 2)
        self.assertIsNone(m["counts.finished"])
        self.assertIsNone(m["latency.ttft_ms.count"])


class RenderCompareMarkdownTest(unittest.TestCase):
    def test_render_exact_rows_and_n_a(self):
        arms = {
            "ring": _report(METRICS_A, params={"arm": "ring", "seed": "7"}),
            "cp1": _report(METRICS_B, commit=None, params=None),
        }
        md = render_compare_markdown(compare_reports(arms))
        needles = [
            "# Bench comparison",
            "Schema: `bench-compare-v0`",
            "| field | ring | cp1 |",
            "|---|---|---|",
            "| meta.commit | abc123 | n/a |",
            "| meta.data_source | runtime:coordinator-trace | runtime:coordinator-trace |",
            '| meta.params | {"arm":"ring","seed":"7"} | n/a |',
            "| counts.total | 4 | 4 |",
            "| counts.finished | 3 | 2 |",
            "| counts.error | 1 | 0 |",
            "| counts.rejected | 0 | 2 |",
            "| counts.completed_rate | 0.750 | 0.500 |",
            "| counts.long_total | 1 | 1 |",
            "| counts.long_acceptance_rate | 1.000 | 0.000 |",
            "| counts.long_completion_rate | 1.000 | 0.000 |",
            "| throughput.goodput_per_s | 0.500 | n/a |",
            "| throughput.slo_met | 2 | 0 |",
            "| throughput.slo_violated | 1 | 0 |",
            "| latency.ttft_ms.count | 3 | 1 |",
            "| latency.ttft_ms.p50 | 1200.000 | 200.000 |",
            "| latency.ttft_ms.p99 | 3400.000 | n/a |",
            "| latency.tpot_ms.count | 2 | n/a |",
            "| latency.tpot_ms.p50 | 50.000 | n/a |",
            "| latency.tpot_ms.p99 | 90.000 | n/a |",
            "| window_ms | 4000 | 5000 |",
        ]
        for needle in needles:
            with self.subTest(needle=needle):
                self.assertIn(needle, md)
        self.assertTrue(md.endswith("\n"))

    def test_empty_comparison_renders_placeholder(self):
        md = render_compare_markdown(compare_reports({}))
        self.assertIn("# Bench comparison", md)
        self.assertIn("n/a", md)


class LoadReportTest(unittest.TestCase):
    def test_load_valid_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, "good.json")
            Path(good).write_text(
                json.dumps(_report(METRICS_A)), encoding="utf-8"
            )
            loaded = load_report(good)
            self.assertEqual(loaded["metrics"]["counts"]["total"], 4)

            bad_json = os.path.join(tmp, "bad.json")
            Path(bad_json).write_text("{nope", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_report(bad_json)

            for name, payload in (
                ("list.json", [1, 2]),
                ("no_metrics.json", {"meta": {}}),
                ("bad_meta.json", {"meta": [], "metrics": {}}),
            ):
                p = os.path.join(tmp, name)
                Path(p).write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        load_report(p)


class CompareCliTest(unittest.TestCase):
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

    def test_cli_compare_arms_writes_json_and_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            ring_path = os.path.join(tmp, "ring.json")
            cp1_path = os.path.join(tmp, "cp1.json")
            Path(ring_path).write_text(
                json.dumps(_report(METRICS_A, params={"arm": "ring"})),
                encoding="utf-8",
            )
            Path(cp1_path).write_text(
                json.dumps(_report(METRICS_B, commit=None, params=None)),
                encoding="utf-8",
            )
            out_json = os.path.join(tmp, "out", "e2_compare.json")
            out_md = os.path.join(tmp, "out", "e2_compare.md")
            proc = self._run(
                "compare-arms",
                "--out-json",
                out_json,
                "--out-md",
                out_md,
                f"ring={ring_path}",
                f"cp1={cp1_path}",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("wrote comparison json", proc.stdout)
            self.assertIn("wrote comparison markdown", proc.stdout)
            payload = json.loads(Path(out_json).read_text(encoding="utf-8"))
            expected = compare_reports(
                {"ring": load_report(ring_path), "cp1": load_report(cp1_path)}
            )
            self.assertEqual(payload, expected)
            md = Path(out_md).read_text(encoding="utf-8")
            self.assertEqual(md, render_compare_markdown(expected))
            self.assertIn("| field | ring | cp1 |", md)
            self.assertIn("| throughput.goodput_per_s | 0.500 | n/a |", md)

            # no output paths -> markdown on stdout
            proc = self._run(
                "compare-arms", f"ring={ring_path}", f"cp1={cp1_path}"
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(proc.stdout.startswith("# Bench comparison"))

    def test_cli_rejects_bad_arm_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            ring_path = os.path.join(tmp, "ring.json")
            Path(ring_path).write_text(
                json.dumps(_report(METRICS_A)), encoding="utf-8"
            )
            proc = self._run("compare-arms", "ring")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("ARM=REPORT_JSON", proc.stderr)

            proc = self._run(
                "compare-arms", f"ring={ring_path}", f"ring={ring_path}"
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("duplicate arm name", proc.stderr)

    def test_write_comparison_creates_parent_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            comparison = compare_reports(
                {"ring": _report(METRICS_A, params={"arm": "ring"})}
            )
            out_json = os.path.join(tmp, "a", "b", "cmp.json")
            out_md = os.path.join(tmp, "a", "b", "cmp.md")
            md = write_comparison(comparison, out_json=out_json, out_md=out_md)
            self.assertTrue(os.path.isfile(out_json))
            self.assertTrue(os.path.isfile(out_md))
            self.assertEqual(
                Path(out_md).read_text(encoding="utf-8"),
                md,
            )


if __name__ == "__main__":
    unittest.main()
