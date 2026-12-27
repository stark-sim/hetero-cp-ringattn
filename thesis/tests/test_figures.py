"""Tests for thesis.figures and thesis.cli figures (012-thesis-finalize, FR-1202).

Covers spec validation, verbatim token + numeric coverage checks, deterministic
SVG rendering (bar / line / log axes / ref lines / escaping), fail-closed
write_figures, check_figures drift / missing / orphan detection, the CLI
subcommand, and an integration check over the repository's ten real figures.
"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from thesis import THESIS_FIGURE_SCHEMA_VERSION, cli
from thesis.figures import (
    DATA_REL,
    FIGURES_REL,
    check_figures,
    format_figures_human,
    render_bar_chart,
    render_line_chart,
    validate_figure_spec,
    verify_verbatim,
    write_figures,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY = "goodput 0.020; ratio 1.25; ms 1,250.5\n"


def _bar_spec(**overrides):
    spec = {
        "schema": THESIS_FIGURE_SCHEMA_VERSION,
        "id": "fig-1-1-fixture",
        "chapter": 1,
        "section": "1.1",
        "title": "Fixture bar",
        "kind": "bar",
        "x": ["a", "b"],
        "x_label": "cat",
        "y_label": "val",
        "log_x": False,
        "log_y": False,
        "series": [{"name": "s1", "values": [0.020, 1.25]}],
        "ref_lines": [],
        "source_report": "reports/001-x/summary.md",
        "source_table": "§1",
        "verbatim": ["0.020", "1.25"],
        "notes": "fixture",
    }
    spec.update(overrides)
    return spec


def _line_spec(**overrides):
    spec = _bar_spec(kind="line", title="Fixture line")
    spec.update(overrides)
    return spec


def _write_spec(root, spec):
    data_dir = Path(root) / DATA_REL
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{spec['id']}.json"
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    return path


def _make_repo(root):
    root = Path(root)
    report_dir = root / "reports/001-x"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.md").write_text(SUMMARY, encoding="utf-8")
    return root


class ValidateTests(unittest.TestCase):
    def test_minimal_specs_ok(self):
        self.assertEqual(validate_figure_spec(_bar_spec()), [])
        self.assertEqual(validate_figure_spec(_line_spec()), [])

    def test_rejects_bad_schema_kind_and_lengths(self):
        cases = [
            ({"schema": "thesis-figure-v9"}, "schema"),
            ({"kind": "pie"}, "kind"),
            ({"x": ["a"]}, "length"),
            ({"verbatim": []}, "verbatim"),
            ({"notes": ""}, "notes"),
            ({"source_report": "docs/summary.md"}, "source_report"),
            ({"title": ""}, "title"),
            ({"chapter": 0}, "chapter"),
            ({"log_x": True}, "log_x"),
            ({"series": [{"name": "a", "values": [0.020, 1.25]}, {"name": "a", "values": [0.020, 1.25]}]}, "duplicated"),
        ]
        for overrides, needle in cases:
            with self.subTest(needle=needle, overrides=overrides):
                errors = validate_figure_spec(_bar_spec(**overrides))
                self.assertTrue(any(needle in e for e in errors), errors)

    def test_rejects_bad_values_and_ref_lines(self):
        bad_value = validate_figure_spec(
            _bar_spec(series=[{"name": "s1", "values": [0.020, "x"]}])
        )
        self.assertTrue(any("finite number" in e for e in bad_value), bad_value)
        negative = validate_figure_spec(
            _bar_spec(series=[{"name": "s1", "values": [-1.0, 1.25]}])
        )
        self.assertTrue(any("non-negative" in e for e in negative), negative)
        both_axes = validate_figure_spec(_bar_spec(ref_lines=[{"x": 1, "y": 2}]))
        self.assertTrue(any("exactly one" in e for e in both_axes), both_axes)
        bar_x_ref = validate_figure_spec(_bar_spec(ref_lines=[{"x": 1, "label": "r"}]))
        self.assertTrue(any("requires a line chart" in e for e in bar_x_ref), bar_x_ref)
        log_zero = validate_figure_spec(
            _bar_spec(
                log_y=True,
                series=[{"name": "s1", "values": [0.0, 1.25]}],
            )
        )
        self.assertTrue(any("log_y requires" in e for e in log_zero), log_zero)


class VerbatimTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = _make_repo(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_verbatim_ok(self):
        self.assertEqual(verify_verbatim(_bar_spec(), self.root), [])

    def test_thousands_separator_token(self):
        spec = _line_spec(
            kind="line",
            x=["p"],
            series=[{"name": "ms", "values": [1250.5]}],
            verbatim=["1,250.5"],
        )
        self.assertEqual(verify_verbatim(spec, self.root), [])

    def test_missing_token(self):
        errors = verify_verbatim(_bar_spec(verbatim=["0.020", "9.999"]), self.root)
        self.assertTrue(any("9.999" in e and "not found" in e for e in errors), errors)

    def test_value_not_covered(self):
        spec = _bar_spec(series=[{"name": "s1", "values": [0.021, 1.25]}])
        errors = verify_verbatim(spec, self.root)
        self.assertTrue(any("not covered" in e for e in errors), errors)

    def test_missing_summary(self):
        spec = _bar_spec(source_report="reports/404-x/summary.md")
        errors = verify_verbatim(spec, self.root)
        self.assertTrue(any("source_report missing" in e for e in errors), errors)


class RenderTests(unittest.TestCase):
    def test_bar_render_deterministic_and_escaped(self):
        spec = _bar_spec(title='A <b> & "quoted"')
        svg1 = render_bar_chart(spec)
        svg2 = render_bar_chart(spec)
        self.assertEqual(svg1, svg2)
        self.assertIn('viewBox="0 0 720 420"', svg1)
        self.assertIn("A &lt;b&gt; &amp; &quot;quoted&quot;", svg1)
        self.assertTrue(svg1.endswith("</svg>\n"))
        # 1 background + 2 bars (single series -> no legend rects)
        self.assertEqual(svg1.count("<rect "), 3)

    def test_bar_log_y(self):
        spec = _bar_spec(
            log_y=True,
            series=[{"name": "s1", "values": [0.020, 1.25]}],
        )
        svg = render_bar_chart(spec)
        self.assertIn(">0.01<", svg)
        self.assertIn(">10<", svg)
        self.assertEqual(svg.count("<rect "), 3)

    def test_bar_grouped_multi_series_adds_legend(self):
        spec = _bar_spec(
            series=[
                {"name": "s1", "values": [0.020, 1.25]},
                {"name": "s2", "values": [0.020, 1.25]},
            ],
            verbatim=["0.020", "1.25"],
        )
        svg = render_bar_chart(spec)
        # 1 background + 4 bars + 2 legend swatches
        self.assertEqual(svg.count("<rect "), 7)
        self.assertIn(">s2<", svg)

    def test_line_log_xy_and_ref_lines(self):
        spec = _line_spec(
            log_x=True,
            log_y=True,
            x=[1.0, 10.0, 100.0],
            series=[{"name": "s1", "values": [1.25, 2.5, 5.0]}],
            verbatim=["1.25", "2.5", "5.0"],
            ref_lines=[{"y": 2.0, "label": "ref y"}, {"x": 10.0, "label": "ref x"}],
        )
        svg = render_line_chart(spec)
        self.assertEqual(svg.count("stroke-dasharray"), 2)
        self.assertIn("ref y", svg)
        self.assertIn("ref x", svg)
        self.assertEqual(svg.count("<polyline"), 1)
        self.assertEqual(svg.count("<circle"), 3)

    def test_line_categorical_and_zero(self):
        spec = _line_spec(
            x=["a", "b", "c"],
            series=[{"name": "s1", "values": [0.0, 1.25, 0.5]}],
            verbatim=["0.0", "1.25", "0.5"],
        )
        svg = render_line_chart(spec)
        self.assertEqual(svg.count("<circle"), 3)
        self.assertIn(">a<", svg)

    def test_line_two_series_legend_and_multi_polyline(self):
        spec = _line_spec(
            series=[
                {"name": "s1", "values": [0.020, 1.25]},
                {"name": "s2", "values": [1.25, 0.020]},
            ]
        )
        svg = render_line_chart(spec)
        self.assertEqual(svg.count("<polyline"), 2)
        self.assertEqual(svg.count("<circle"), 4)
        self.assertIn('y="24.00"', svg)


class WriteCheckTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = _make_repo(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_write_and_check_roundtrip(self):
        _write_spec(self.root, _bar_spec())
        res = write_figures(self.root)
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["written"], [f"{FIGURES_REL}/fig-1-1-fixture.svg"])
        svg_path = self.root / FIGURES_REL / "fig-1-1-fixture.svg"
        self.assertTrue(svg_path.is_file())
        self.assertGreater(svg_path.stat().st_size, 200)
        chk = check_figures(self.root)
        self.assertTrue(chk["ok"], chk["errors"])
        self.assertEqual(chk["schema"], THESIS_FIGURE_SCHEMA_VERSION)
        self.assertEqual(chk["figures"], ["fig-1-1-fixture"])

    def test_write_is_fail_closed(self):
        _write_spec(self.root, _bar_spec())
        _write_spec(
            self.root,
            _bar_spec(id="fig-1-2-broken", verbatim=["0.020", "9.999"]),
        )
        res = write_figures(self.root)
        self.assertFalse(res["ok"])
        self.assertEqual(res["written"], [])
        self.assertFalse((self.root / FIGURES_REL / "fig-1-1-fixture.svg").exists())

    def test_check_detects_svg_drift(self):
        _write_spec(self.root, _bar_spec())
        write_figures(self.root)
        svg = self.root / FIGURES_REL / "fig-1-1-fixture.svg"
        svg.write_text(svg.read_text(encoding="utf-8") + "<!-- drift -->\n", encoding="utf-8")
        chk = check_figures(self.root)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("drift" in e for e in chk["errors"]), chk["errors"])

    def test_check_detects_missing_svg(self):
        _write_spec(self.root, _bar_spec())
        write_figures(self.root)
        (self.root / FIGURES_REL / "fig-1-1-fixture.svg").unlink()
        chk = check_figures(self.root)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("missing SVG" in e for e in chk["errors"]), chk["errors"])

    def test_check_detects_orphan_svg(self):
        _write_spec(self.root, _bar_spec())
        write_figures(self.root)
        (self.root / FIGURES_REL / "fig-9-9-orphan.svg").write_text(
            "<svg/>", encoding="utf-8"
        )
        chk = check_figures(self.root)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("orphan" in e for e in chk["errors"]), chk["errors"])

    def test_check_detects_id_stem_mismatch(self):
        data_dir = self.root / DATA_REL
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "fig-1-1-fixture.json").write_text(
            json.dumps(_bar_spec(id="fig-1-2-other"), ensure_ascii=False),
            encoding="utf-8",
        )
        res = write_figures(self.root)
        self.assertFalse(res["ok"])
        self.assertTrue(any("does not match file name stem" in e for e in res["errors"]), res["errors"])

    def test_check_missing_data_dir_fails(self):
        chk = check_figures(self.root)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("data directory missing" in e for e in chk["errors"]), chk["errors"])


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = _make_repo(self._tmp.name)
        _write_spec(self.root, _bar_spec())

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(argv)
        return code, buf.getvalue()

    def test_cli_figures_write_then_check(self):
        code, out = self._run(["figures", "--write", "--root", str(self.root)])
        self.assertEqual(code, 0, out)
        self.assertIn("written: 1", out)
        code, out = self._run(["figures", "--check", "--root", str(self.root)])
        self.assertEqual(code, 0, out)
        self.assertIn("RESULT: PASS", out)
        # --check is the default mode
        code, out = self._run(["figures", "--root", str(self.root)])
        self.assertEqual(code, 0, out)

    def test_cli_figures_check_fails_on_drift(self):
        self._run(["figures", "--write", "--root", str(self.root)])
        svg = self.root / FIGURES_REL / "fig-1-1-fixture.svg"
        svg.write_text("<svg/>", encoding="utf-8")
        code, out = self._run(["figures", "--root", str(self.root)])
        self.assertEqual(code, 1, out)
        self.assertIn("RESULT: FAIL", out)


class RepoIntegrationTests(unittest.TestCase):
    def test_repo_figures_check_ok(self):
        result = check_figures(REPO_ROOT)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(len(result["figures"]), 10)

    def test_format_figures_human(self):
        ok = format_figures_human(
            {
                "schema": THESIS_FIGURE_SCHEMA_VERSION,
                "ok": True,
                "errors": [],
                "figures": ["a"],
            }
        )
        self.assertIn("RESULT: PASS", ok)
        fail = format_figures_human(
            {
                "schema": THESIS_FIGURE_SCHEMA_VERSION,
                "ok": False,
                "errors": ["boom"],
                "figures": [],
            }
        )
        self.assertIn("RESULT: FAIL", fail)
        self.assertIn("boom", fail)


if __name__ == "__main__":
    unittest.main()
