"""Thesis SVG figure renderer and verbatim checker (012-thesis-finalize / FR-1202).

Pure Python 3.9 stdlib (no matplotlib / PIL); deterministic SVG output (no
timestamps, no randomness). Figure specs live in
``docs/thesis/figures/data/*.json`` (schema ``thesis-figure-v0``); every numeric
token must appear verbatim in the cited ``reports/<id>/summary.md``. Rendered
SVGs live in ``docs/thesis/figures/<id>.svg``.

Rules enforced by ``check_figures`` (fail-closed):

1. every ``data/*.json`` spec validates (schema, id, kind, lengths, numbers,
   source_report pattern, non-empty verbatim / notes);
2. every verbatim token is a substring of its ``source_report`` and the parsed
   verbatim float set covers every series / ref-line value (verbatim may carry
   extra tokens, never fewer);
3. the SVG in ``docs/thesis/figures/`` re-renders byte-for-byte from the spec;
4. no orphan SVG (every SVG stem has a matching data spec) and the data
   directory is non-empty.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

from thesis import THESIS_FIGURE_SCHEMA_VERSION

FIGURES_REL = "docs/thesis/figures"
DATA_REL = "docs/thesis/figures/data"

PALETTE: Tuple[str, ...] = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e")

VIEW_W = 720
VIEW_H = 420
MARGIN_LEFT = 70
MARGIN_RIGHT = 20
MARGIN_TOP = 40
MARGIN_BOTTOM = 70
PLOT_X0 = MARGIN_LEFT
PLOT_X1 = VIEW_W - MARGIN_RIGHT
PLOT_Y0 = MARGIN_TOP
PLOT_Y1 = VIEW_H - MARGIN_BOTTOM
PLOT_CX = (PLOT_X0 + PLOT_X1) // 2
PLOT_CY = (PLOT_Y0 + PLOT_Y1) // 2

FONT_FAMILY = "Helvetica, Arial, sans-serif"

FIGURE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SOURCE_REPORT_RE = re.compile(r"^reports/[A-Za-z0-9][A-Za-z0-9._-]*/summary\.md$")


# ---------------------------------------------------------------------------
# small helpers


def _is_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _to_float(token: Any) -> Optional[float]:
    try:
        return float(str(token).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _esc(text: Any) -> str:
    return escape(str(text), {'"': "&quot;"})


def _f(value: float) -> str:
    return f"{value:.2f}"


def _text_width(text: str, font_size: float) -> float:
    width = 0.0
    for ch in text:
        width += font_size if ord(ch) > 0x2E80 else font_size * 0.58
    return width


def _fmt_tick(value: float) -> str:
    if abs(value) < 1e-12:
        return "0"
    av = abs(value)
    if av >= 1e9:
        return f"{value / 1e9:.10g}G"
    if av >= 1e6:
        return f"{value / 1e6:.10g}M"
    if av >= 1e3:
        return f"{value / 1e3:.10g}k"
    return f"{value:.10g}"


def _nice_step(span: float, target: int = 5) -> float:
    if span <= 0:
        return 1.0
    raw = span / max(1, target)
    mag = 10.0 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 5.0, 10.0):
        if mult * mag >= raw:
            return mult * mag
    return 10.0 * mag


def _linear_ticks(lo: float, hi: float, target: int = 5) -> List[float]:
    if hi <= lo:
        hi = lo + 1.0
    step = _nice_step(hi - lo, target)
    start = math.floor(lo / step + 1e-9) * step
    end = math.ceil(hi / step - 1e-9) * step
    count = int(round((end - start) / step))
    count = max(1, min(count, 10))
    return [start + i * step for i in range(count + 1)]


def _log_ticks(lo: float, hi: float) -> List[float]:
    e0 = int(math.floor(math.log10(lo)))
    e1 = int(math.ceil(math.log10(hi)))
    if e1 <= e0:
        e1 = e0 + 1
    step = 1
    while (e1 - e0) // step > 8:
        step += 1
    return [10.0 ** e for e in range(e0, e1 + 1, step)]


def _map_linear(value: float, lo: float, hi: float, p0: float, p1: float) -> float:
    if hi == lo:
        return (p0 + p1) / 2.0
    return p0 + (value - lo) / (hi - lo) * (p1 - p0)


def _map_log(value: float, lo: float, hi: float, p0: float, p1: float) -> float:
    lv, llo, lhi = math.log10(value), math.log10(lo), math.log10(hi)
    if lhi == llo:
        return (p0 + p1) / 2.0
    return p0 + (lv - llo) / (lhi - llo) * (p1 - p0)


# ---------------------------------------------------------------------------
# validation + verbatim


def validate_figure_spec(spec: Any) -> List[str]:
    """Validate a figure spec object; return a list of error strings (empty = OK)."""
    errors: List[str] = []
    if not isinstance(spec, dict):
        return ["spec must be a JSON object"]
    if spec.get("schema") != THESIS_FIGURE_SCHEMA_VERSION:
        errors.append(
            f"schema must be {THESIS_FIGURE_SCHEMA_VERSION!r}, got {spec.get('schema')!r}"
        )
    fid = spec.get("id")
    if not isinstance(fid, str) or not FIGURE_ID_RE.match(fid):
        errors.append(f"bad id: {fid!r}")
    chapter = spec.get("chapter")
    if not isinstance(chapter, int) or isinstance(chapter, bool) or chapter <= 0:
        errors.append(f"chapter must be a positive integer, got {chapter!r}")
    if not isinstance(spec.get("section"), str) or not spec.get("section", "").strip():
        errors.append("section must be a non-empty string")
    if not isinstance(spec.get("title"), str) or not spec.get("title", "").strip():
        errors.append("title must be a non-empty string")
    kind = spec.get("kind")
    if kind not in ("bar", "line"):
        errors.append(f"kind must be 'bar' or 'line', got {kind!r}")
    for key in ("x_label", "y_label"):
        if not isinstance(spec.get(key), str) or not spec.get(key, "").strip():
            errors.append(f"{key} must be a non-empty string")

    x = spec.get("x")
    if not isinstance(x, list) or not x:
        errors.append("x must be a non-empty list")
        x = []
    numeric_x = True
    for i, xv in enumerate(x):
        if _is_num(xv):
            continue
        numeric_x = False
        if not (isinstance(xv, str) and xv.strip()):
            errors.append(f"x[{i}] must be a non-empty string or a number, got {xv!r}")

    log_x = spec.get("log_x", False)
    log_y = spec.get("log_y", False)
    if not isinstance(log_x, bool):
        errors.append("log_x must be a boolean")
        log_x = False
    if not isinstance(log_y, bool):
        errors.append("log_y must be a boolean")
        log_y = False
    if log_x:
        if kind != "line":
            errors.append("log_x is only supported for line charts")
        elif not all(_is_num(v) and float(v) > 0 for v in x):
            errors.append("log_x requires all x values to be positive numbers")

    series = spec.get("series")
    values_all: List[float] = []
    if not isinstance(series, list) or not series:
        errors.append("series must be a non-empty list")
        series = []
    names = set()
    for si, item in enumerate(series):
        if not isinstance(item, dict):
            errors.append(f"series[{si}] must be an object")
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"series[{si}].name must be a non-empty string")
        elif name in names:
            errors.append(f"series[{si}].name duplicated: {name!r}")
        else:
            names.add(name)
        values = item.get("values")
        if not isinstance(values, list):
            errors.append(f"series[{si}].values must be a list")
            continue
        if x and len(values) != len(x):
            errors.append(f"series[{si}].values length {len(values)} != len(x) {len(x)}")
        for vi, v in enumerate(values):
            if not _is_num(v):
                errors.append(f"series[{si}].values[{vi}] must be a finite number, got {v!r}")
                continue
            values_all.append(float(v))
    if log_y and any(v <= 0 for v in values_all):
        errors.append("log_y requires all series values to be positive")
    if kind == "bar" and any(v < 0 for v in values_all):
        errors.append("bar chart series values must be non-negative")

    ref_lines = spec.get("ref_lines", [])
    if not isinstance(ref_lines, list):
        errors.append("ref_lines must be a list")
        ref_lines = []
    for ri, ref in enumerate(ref_lines):
        if not isinstance(ref, dict):
            errors.append(f"ref_lines[{ri}] must be an object")
            continue
        has_y = "y" in ref
        has_x = "x" in ref
        if has_y == has_x:
            errors.append(f"ref_lines[{ri}] must have exactly one of 'x' or 'y'")
        for axis in ("x", "y"):
            if axis in ref and not _is_num(ref[axis]):
                errors.append(f"ref_lines[{ri}].{axis} must be a finite number")
        if has_y and not has_x:
            if log_y and _is_num(ref["y"]) and float(ref["y"]) <= 0:
                errors.append(f"ref_lines[{ri}].y must be positive on a log_y axis")
        if has_x and not has_y:
            if kind != "line" or not numeric_x:
                errors.append(f"ref_lines[{ri}].x requires a line chart with numeric x")
            elif log_x and _is_num(ref["x"]) and float(ref["x"]) <= 0:
                errors.append(f"ref_lines[{ri}].x must be positive on a log_x axis")
        if "label" in ref and not (isinstance(ref["label"], str) and ref["label"].strip()):
            errors.append(f"ref_lines[{ri}].label must be a non-empty string")

    src = spec.get("source_report")
    if not isinstance(src, str) or not SOURCE_REPORT_RE.match(src):
        errors.append(f"source_report must match reports/<id>/summary.md, got {src!r}")
    if not isinstance(spec.get("source_table"), str) or not spec.get("source_table", "").strip():
        errors.append("source_table must be a non-empty string")
    verbatim = spec.get("verbatim")
    if not isinstance(verbatim, list) or not verbatim:
        errors.append("verbatim must be a non-empty list of numeric strings")
    else:
        for vi, tok in enumerate(verbatim):
            if not isinstance(tok, str) or not tok.strip():
                errors.append(f"verbatim[{vi}] must be a non-empty string")
            elif _to_float(tok) is None:
                errors.append(f"verbatim[{vi}] is not a numeric token: {tok!r}")
    if not isinstance(spec.get("notes"), str) or not spec.get("notes", "").strip():
        errors.append("notes must be a non-empty string")
    return errors


def _flatten_spec_numbers(spec: Dict[str, Any]) -> List[Tuple[float, str]]:
    out: List[Tuple[float, str]] = []
    series = spec.get("series")
    if isinstance(series, list):
        for si, item in enumerate(series):
            if not isinstance(item, dict):
                continue
            values = item.get("values")
            if not isinstance(values, list):
                continue
            for vi, v in enumerate(values):
                if _is_num(v):
                    out.append((float(v), f"series[{si}].values[{vi}]"))
    ref_lines = spec.get("ref_lines", [])
    if isinstance(ref_lines, list):
        for ri, ref in enumerate(ref_lines):
            if not isinstance(ref, dict):
                continue
            for axis in ("x", "y"):
                if _is_num(ref.get(axis)):
                    out.append((float(ref[axis]), f"ref_lines[{ri}].{axis}"))
    return out


def _covered(value: float, vocab: List[float]) -> bool:
    return any(abs(value - v) <= 1e-9 * max(1.0, abs(value)) for v in vocab)


def verify_verbatim(spec: Dict[str, Any], repo_root: Any) -> List[str]:
    """Check every verbatim token against summary.md and cover all plotted values."""
    errors: List[str] = []
    root = Path(repo_root)
    src = spec.get("source_report")
    if not isinstance(src, str) or not SOURCE_REPORT_RE.match(src):
        return ["source_report invalid or missing; cannot verify verbatim"]
    path = root / src
    if not path.is_file():
        return [f"source_report missing: {src}"]
    text = path.read_text(encoding="utf-8")
    verbatim = spec.get("verbatim")
    if not isinstance(verbatim, list) or not verbatim:
        return ["verbatim must be a non-empty list"]
    verbatim_floats: List[float] = []
    for tok in verbatim:
        if not isinstance(tok, str) or not tok.strip():
            errors.append(f"verbatim token invalid: {tok!r}")
            continue
        if tok not in text:
            errors.append(f"verbatim token not found in {src}: {tok!r}")
        parsed = _to_float(tok)
        if parsed is None:
            errors.append(f"verbatim token not numeric: {tok!r}")
        else:
            verbatim_floats.append(parsed)
    for value, where in _flatten_spec_numbers(spec):
        if not _covered(value, verbatim_floats):
            errors.append(f"{where} value {value!r} is not covered by verbatim tokens")
    return errors


# ---------------------------------------------------------------------------
# SVG rendering


def _svg_open(spec: Dict[str, Any]) -> List[str]:
    title = _esc(spec.get("title", ""))
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{VIEW_W}" height="{VIEW_H}" '
            f'viewBox="0 0 {VIEW_W} {VIEW_H}" font-family="{FONT_FAMILY}" '
            f'role="img" aria-label="{title}">'
        ),
        f'<rect x="0" y="0" width="{VIEW_W}" height="{VIEW_H}" fill="#ffffff"/>',
        (
            f'<text x="{VIEW_W // 2}" y="16" text-anchor="middle" font-size="14" '
            f'font-weight="bold" fill="#222222">{title}</text>'
        ),
    ]


def _legend_lines(spec: Dict[str, Any]) -> List[str]:
    series = spec.get("series", [])
    if len(series) <= 1:
        return []
    font = 10.0
    items: List[Tuple[str, str, float]] = []
    for si, item in enumerate(series):
        color = PALETTE[si % len(PALETTE)]
        name = str(item.get("name", ""))
        items.append((color, name, 14.0 + _text_width(name, font)))
    total = sum(w for _, _, w in items) + 16.0 * (len(items) - 1)
    x = (VIEW_W - total) / 2.0
    y = 33.0
    out: List[str] = []
    for color, name, width in items:
        out.append(
            f'<rect x="{_f(x)}" y="{_f(y - 9.0)}" width="10" height="10" fill="{color}"/>'
        )
        out.append(
            f'<text x="{_f(x + 14.0)}" y="{_f(y)}" font-size="10" fill="#333333">{_esc(name)}</text>'
        )
        x += width + 16.0
    return out


def _axis_lines() -> str:
    left = (
        f'<line x1="{PLOT_X0}" y1="{PLOT_Y0}" x2="{PLOT_X0}" y2="{PLOT_Y1}" '
        f'stroke="#333333" stroke-width="1"/>'
    )
    bottom = (
        f'<line x1="{PLOT_X0}" y1="{PLOT_Y1}" x2="{PLOT_X1}" y2="{PLOT_Y1}" '
        f'stroke="#333333" stroke-width="1"/>'
    )
    return left + bottom


def _axis_label_lines(spec: Dict[str, Any]) -> List[str]:
    return [
        (
            f'<text x="{PLOT_CX}" y="{PLOT_Y1 + 40}" text-anchor="middle" font-size="12" '
            f'fill="#222222">{_esc(spec["x_label"])}</text>'
        ),
        (
            f'<text x="18" y="{PLOT_CY}" text-anchor="middle" font-size="12" fill="#222222" '
            f'transform="rotate(-90 18 {PLOT_CY})">{_esc(spec["y_label"])}</text>'
        ),
    ]


def _grid_line(y: float) -> str:
    return (
        f'<line x1="{PLOT_X0}" y1="{_f(y)}" x2="{PLOT_X1}" y2="{_f(y)}" '
        f'stroke="#dddddd" stroke-width="1"/>'
    )


def _y_tick_text(y: float, label: str) -> str:
    return (
        f'<text x="{PLOT_X0 - 6}" y="{_f(y + 3.5)}" text-anchor="end" font-size="10" '
        f'fill="#444444">{_esc(label)}</text>'
    )


def render_bar_chart(spec: Dict[str, Any]) -> str:
    """Render a grouped bar chart from a validated thesis-figure-v0 spec."""
    x = spec["x"]
    series = spec["series"]
    n = len(x)
    m = len(series)
    log_y = bool(spec.get("log_y", False))
    values_all = [float(v) for item in series for v in item["values"]]

    if log_y:
        y_ticks = _log_ticks(min(values_all), max(values_all))
        y_lo, y_hi = y_ticks[0], y_ticks[-1]
        y_pix = [_map_log(t, y_lo, y_hi, PLOT_Y1, PLOT_Y0) for t in y_ticks]

        def ymap(value: float) -> float:
            return _map_log(float(value), y_lo, y_hi, PLOT_Y1, PLOT_Y0)

    else:
        y_ticks = _linear_ticks(0.0, max(values_all), target=5)
        y_lo, y_hi = y_ticks[0], y_ticks[-1]
        y_pix = [_map_linear(t, y_lo, y_hi, PLOT_Y1, PLOT_Y0) for t in y_ticks]

        def ymap(value: float) -> float:
            return _map_linear(float(value), y_lo, y_hi, PLOT_Y1, PLOT_Y0)

    out = _svg_open(spec)
    for py in y_pix:
        out.append(_grid_line(py))
    out.append(_axis_lines())
    for py, tick in zip(y_pix, y_ticks):
        out.append(_y_tick_text(py, _fmt_tick(tick)))

    slot = (PLOT_X1 - PLOT_X0) / float(n)
    group_w = slot * 0.72
    inner = group_w / float(m)
    for j, item in enumerate(series):
        color = PALETTE[j % len(PALETTE)]
        bar_w = inner * 0.84
        if m == 1:
            bar_w = min(bar_w, 64.0)
        for i, value in enumerate(item["values"]):
            center = PLOT_X0 + slot * (i + 0.5)
            if m == 1:
                bar_x = center - bar_w / 2.0
            else:
                bar_x = center - group_w / 2.0 + inner * j + (inner - bar_w) / 2.0
            y_top = ymap(float(value))
            height = PLOT_Y1 - y_top
            if height <= 0.01:
                continue
            out.append(
                f'<rect x="{_f(bar_x)}" y="{_f(y_top)}" width="{_f(bar_w)}" '
                f'height="{_f(height)}" fill="{color}"/>'
            )

    for i, label in enumerate(x):
        center = PLOT_X0 + slot * (i + 0.5)
        out.append(
            f'<text x="{_f(center)}" y="{PLOT_Y1 + 16}" text-anchor="middle" '
            f'font-size="10" fill="#444444">{_esc(label)}</text>'
        )

    for ref in spec.get("ref_lines", []) or []:
        if "y" not in ref:
            continue
        yp = min(max(ymap(float(ref["y"])), PLOT_Y0), PLOT_Y1)
        out.append(
            f'<line x1="{PLOT_X0}" y1="{_f(yp)}" x2="{PLOT_X1}" y2="{_f(yp)}" '
            f'stroke="#666666" stroke-width="1" stroke-dasharray="5,4"/>'
        )
        if ref.get("label"):
            out.append(
                f'<text x="{PLOT_X0 + 6}" y="{_f(max(yp - 4.0, PLOT_Y0 + 10.0))}" '
                f'font-size="10" fill="#555555">{_esc(ref["label"])}</text>'
            )

    out.extend(_legend_lines(spec))
    out.extend(_axis_label_lines(spec))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_line_chart(spec: Dict[str, Any]) -> str:
    """Render a line chart (linear / log x / log y / categorical x) spec."""
    x = spec["x"]
    series = spec["series"]
    log_x = bool(spec.get("log_x", False))
    log_y = bool(spec.get("log_y", False))
    numeric_x = all(_is_num(v) for v in x)
    values_all = [float(v) for item in series for v in item["values"]]

    ymap: Any
    if log_y:
        y_ticks = _log_ticks(min(values_all), max(values_all))
        y_lo, y_hi = y_ticks[0], y_ticks[-1]
        y_pix = [_map_log(t, y_lo, y_hi, PLOT_Y1, PLOT_Y0) for t in y_ticks]

        def ymap(value: float) -> float:  # noqa: F811
            return _map_log(float(value), y_lo, y_hi, PLOT_Y1, PLOT_Y0)

    else:
        y_ticks = _linear_ticks(min(values_all), max(values_all), target=5)
        y_lo, y_hi = y_ticks[0], y_ticks[-1]
        y_pix = [_map_linear(t, y_lo, y_hi, PLOT_Y1, PLOT_Y0) for t in y_ticks]

        def ymap(value: float) -> float:  # noqa: F811
            return _map_linear(float(value), y_lo, y_hi, PLOT_Y1, PLOT_Y0)

    xmap: Optional[Any] = None
    x_ticks: List[Any] = []
    if log_x:
        xs_num = [float(v) for v in x]
        x_ticks = _log_ticks(min(xs_num), max(xs_num))
        x_lo, x_hi = x_ticks[0], x_ticks[-1]
        x_pix = [_map_log(t, x_lo, x_hi, PLOT_X0, PLOT_X1) for t in x_ticks]
        x_labels = [_fmt_tick(t) for t in x_ticks]

        def xmap(value: float) -> float:  # noqa: F811
            return _map_log(float(value), x_lo, x_hi, PLOT_X0, PLOT_X1)

        x_points = [xmap(v) for v in x]
    elif numeric_x:
        xs_num = [float(v) for v in x]
        uniq = sorted(set(xs_num))
        if 2 <= len(uniq) <= 8:
            x_ticks = uniq
        else:
            x_ticks = _linear_ticks(min(xs_num), max(xs_num), target=5)
        x_lo, x_hi = x_ticks[0], x_ticks[-1]
        x_pix = [_map_linear(t, x_lo, x_hi, PLOT_X0, PLOT_X1) for t in x_ticks]
        x_labels = [_fmt_tick(t) for t in x_ticks]

        def xmap(value: float) -> float:  # noqa: F811
            return _map_linear(float(value), x_lo, x_hi, PLOT_X0, PLOT_X1)

        x_points = [xmap(v) for v in x]
    else:
        count = len(x)
        x_pix = [PLOT_X0 + (PLOT_X1 - PLOT_X0) * (i + 0.5) / count for i in range(count)]
        x_labels = [str(v) for v in x]
        x_points = list(x_pix)

    out = _svg_open(spec)
    for py in y_pix:
        out.append(_grid_line(py))
    out.append(_axis_lines())
    for py, tick in zip(y_pix, y_ticks):
        out.append(_y_tick_text(py, _fmt_tick(tick)))
    for px, label in zip(x_pix, x_labels):
        if numeric_x:
            out.append(
                f'<line x1="{_f(px)}" y1="{PLOT_Y1}" x2="{_f(px)}" y2="{PLOT_Y1 + 4}" '
                f'stroke="#333333" stroke-width="1"/>'
            )
        out.append(
            f'<text x="{_f(px)}" y="{PLOT_Y1 + 16}" text-anchor="middle" '
            f'font-size="10" fill="#444444">{_esc(label)}</text>'
        )

    for si, item in enumerate(series):
        color = PALETTE[si % len(PALETTE)]
        pts = [
            (x_points[i], ymap(float(item["values"][i])))
            for i in range(len(item["values"]))
        ]
        coords = " ".join(f"{_f(px)},{_f(py)}" for px, py in pts)
        out.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>'
        )
        for px, py in pts:
            out.append(f'<circle cx="{_f(px)}" cy="{_f(py)}" r="3" fill="{color}"/>')

    for ref in spec.get("ref_lines", []) or []:
        if "y" in ref:
            yp = min(max(ymap(float(ref["y"])), PLOT_Y0), PLOT_Y1)
            out.append(
                f'<line x1="{PLOT_X0}" y1="{_f(yp)}" x2="{PLOT_X1}" y2="{_f(yp)}" '
                f'stroke="#666666" stroke-width="1" stroke-dasharray="5,4"/>'
            )
            if ref.get("label"):
                out.append(
                    f'<text x="{PLOT_X0 + 6}" y="{_f(max(yp - 4.0, PLOT_Y0 + 10.0))}" '
                    f'font-size="10" fill="#555555">{_esc(ref["label"])}</text>'
                )
        elif "x" in ref and xmap is not None:
            xp = min(max(xmap(float(ref["x"])), PLOT_X0), PLOT_X1)
            out.append(
                f'<line x1="{_f(xp)}" y1="{PLOT_Y0}" x2="{_f(xp)}" y2="{PLOT_Y1}" '
                f'stroke="#666666" stroke-width="1" stroke-dasharray="5,4"/>'
            )
            if ref.get("label"):
                out.append(
                    f'<text x="{_f(min(xp + 4.0, PLOT_X1 - 4.0))}" y="{PLOT_Y0 + 10}" '
                    f'font-size="10" fill="#555555">{_esc(ref["label"])}</text>'
                )

    out.extend(_legend_lines(spec))
    out.extend(_axis_label_lines(spec))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# write / check / format


def _load_specs(repo_root: Path) -> Tuple[List[Tuple[Path, Optional[Dict[str, Any]]]], List[str]]:
    data_dir = repo_root / DATA_REL
    if not data_dir.is_dir():
        return [], [f"data directory missing: {DATA_REL}"]
    files = sorted(data_dir.glob("*.json"))
    if not files:
        return [], [f"no figure specs found in {DATA_REL}"]
    specs: List[Tuple[Path, Optional[Dict[str, Any]]]] = []
    errors: List[str] = []
    for path in files:
        rel = str(path.relative_to(repo_root))
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{rel}: cannot parse JSON: {exc}")
            specs.append((path, None))
            continue
        specs.append((path, spec))
    return specs, errors


def _spec_errors(root: Path, path: Path, spec: Dict[str, Any]) -> List[str]:
    rel = str(path.relative_to(root))
    errors: List[str] = []
    fig_errors = validate_figure_spec(spec)
    if not fig_errors:
        fig_errors = verify_verbatim(spec, root)
    fid = spec.get("id") if isinstance(spec, dict) else None
    if isinstance(fid, str) and path.stem != fid:
        fig_errors.append(f"id {fid!r} does not match file name stem {path.stem!r}")
    for err in fig_errors:
        errors.append(f"{rel}: {err}")
    return errors


def write_figures(repo_root: Any) -> Dict[str, Any]:
    """Validate every spec, then render all SVGs; fail-closed (write nothing on any error)."""
    root = Path(repo_root).resolve()
    specs, errors = _load_specs(root)
    figures: List[str] = []
    rendered: List[Tuple[Path, str]] = []
    for path, spec in specs:
        if spec is None:
            continue
        spec_errors = _spec_errors(root, path, spec)
        if spec_errors:
            errors.extend(spec_errors)
            continue
        fid = spec["id"]
        figures.append(fid)
        svg = render_bar_chart(spec) if spec["kind"] == "bar" else render_line_chart(spec)
        rendered.append((root / FIGURES_REL / f"{fid}.svg", svg))
    result: Dict[str, Any] = {
        "schema": THESIS_FIGURE_SCHEMA_VERSION,
        "ok": not errors,
        "written": [],
        "figures": figures,
        "errors": errors,
    }
    if errors:
        return result
    figures_dir = root / FIGURES_REL
    figures_dir.mkdir(parents=True, exist_ok=True)
    for out_path, svg in rendered:
        out_path.write_text(svg, encoding="utf-8")
        result["written"].append(str(out_path.relative_to(root)))
    return result


def check_figures(repo_root: Any) -> Dict[str, Any]:
    """Fail-closed check: spec validity + verbatim + byte-identical re-render + orphans."""
    root = Path(repo_root).resolve()
    specs, errors = _load_specs(root)
    figures: List[str] = []
    stems = set()
    for path, spec in specs:
        stems.add(path.stem)
        if spec is None:
            continue
        spec_errors = _spec_errors(root, path, spec)
        if spec_errors:
            errors.extend(spec_errors)
            continue
        fid = spec["id"]
        expected = render_bar_chart(spec) if spec["kind"] == "bar" else render_line_chart(spec)
        svg_rel = f"{FIGURES_REL}/{fid}.svg"
        svg_path = root / FIGURES_REL / f"{fid}.svg"
        if not svg_path.is_file():
            errors.append(f"{DATA_REL}/{fid}.json: missing SVG {svg_rel}")
        else:
            actual = svg_path.read_text(encoding="utf-8")
            if not actual.strip():
                errors.append(f"{svg_rel}: SVG is empty")
            elif actual != expected:
                errors.append(
                    f"{svg_rel}: content drift from spec; rerun python3 -m thesis.cli figures --write"
                )
        figures.append(fid)
    figures_dir = root / FIGURES_REL
    if figures_dir.is_dir():
        for svg_path in sorted(figures_dir.glob("*.svg")):
            if svg_path.stem not in stems:
                errors.append(f"orphan SVG without data spec: {svg_path.relative_to(root)}")
    return {
        "schema": THESIS_FIGURE_SCHEMA_VERSION,
        "ok": not errors,
        "errors": errors,
        "figures": figures,
    }


def format_figures_human(result: Dict[str, Any]) -> str:
    """Render a write_figures() / check_figures() result as a human-readable report."""
    lines = [f"thesis figures ({result.get('schema', THESIS_FIGURE_SCHEMA_VERSION)})"]
    lines.append(f"figures: {len(result.get('figures', []))}")
    if "written" in result:
        lines.append(f"written: {len(result['written'])}")
        for rel in result["written"]:
            lines.append(f"  - {rel}")
    for err in result.get("errors", []):
        lines.append(f"  error: {err}")
    verdict = "PASS" if result.get("ok") else "FAIL"
    lines.append(f"RESULT: {verdict} ({len(result.get('errors', []))} errors)")
    return "\n".join(lines)
