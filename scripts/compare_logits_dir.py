#!/usr/bin/env python3
"""Compare two coordinator logits exports (logits_<request_id>.bin).

File format (rust distributed coordinator write_logits_file):
    u64le vocab_size, u64le num_chunks, then num_chunks * vocab_size f32le.

Per decode step reports: max|Δ|, mean|Δ|, argmax equality, and the top1-top2
margin of run A (the gate reference) as a noise-floor indicator.

Usage: compare_logits_dir.py <dir_a> <dir_b> [--json]
"""
import argparse
import array
import json
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # fall back to pure Python when numpy is not installed
    np = None


def read_logits(path: Path):
    """Return an ndarray (numpy) or a list of array('f') rows (fallback)."""
    data = path.read_bytes()
    vocab, chunks = struct.unpack_from("<QQ", data, 0)
    expected = vocab * chunks
    if np is not None:
        arr = np.frombuffer(data, dtype=np.float32, offset=16)
        if arr.size != expected:
            raise ValueError(f"{path}: expected {expected} floats, got {arr.size}")
        return arr.reshape(chunks, vocab)
    floats = array.array("f")
    floats.frombytes(data[16:16 + expected * 4])
    if sys.byteorder != "little":
        floats.byteswap()
    if len(floats) != expected:
        raise ValueError(f"{path}: expected {expected} floats, got {len(floats)}")
    return [floats[i * vocab:(i + 1) * vocab] for i in range(chunks)]


def compare_step(la, lb) -> dict:
    if np is not None:
        diff = np.abs(la - lb)
        top2 = np.partition(la, -2)[-2:]
        return {
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "argmax_a": int(la.argmax()),
            "argmax_b": int(lb.argmax()),
            "argmax_equal": bool(la.argmax() == lb.argmax()),
            "top1_top2_margin_a": float(top2[1] - top2[0]),
        }
    max_diff = 0.0
    sum_diff = 0.0
    argmax_a = 0
    argmax_b = 0
    best_a = second_a = float("-inf")
    best_b = float("-inf")
    for idx, (va, vb) in enumerate(zip(la, lb)):
        d = abs(va - vb)
        if d > max_diff:
            max_diff = d
        sum_diff += d
        if va > best_a:
            second_a, best_a, argmax_a = best_a, va, idx
        elif va > second_a:
            second_a = va
        if vb > best_b:
            best_b, argmax_b = vb, idx
    return {
        "max_abs_diff": max_diff,
        "mean_abs_diff": sum_diff / len(la),
        "argmax_a": argmax_a,
        "argmax_b": argmax_b,
        "argmax_equal": argmax_a == argmax_b,
        "top1_top2_margin_a": best_a - second_a,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    files_a = sorted(Path(args.dir_a).glob("logits_*.bin"))
    files_b = sorted(Path(args.dir_b).glob("logits_*.bin"))
    if not files_a or not files_b:
        print("ERROR: no logits_*.bin in one of the dirs", file=sys.stderr)
        return 2

    results = []
    for fa, fb in zip(files_a, files_b):
        a = read_logits(fa)
        b = read_logits(fb)
        shape_a = (len(a), len(a[0]) if len(a) else 0)
        shape_b = (len(b), len(b[0]) if len(b) else 0)
        if shape_a != shape_b:
            results.append({"pair": [fa.name, fb.name], "error": f"shape mismatch {shape_a} vs {shape_b}"})
            continue
        steps = []
        for i in range(len(a)):
            la, lb = a[i], b[i]
            step = {"step": i}
            step.update(compare_step(la, lb))
            steps.append(step)
        margins = [s["top1_top2_margin_a"] for s in steps]
        results.append({
            "pair": [fa.name, fb.name],
            "steps": steps,
            "all_argmax_equal": all(s["argmax_equal"] for s in steps),
            "worst_max_abs_diff": max(s["max_abs_diff"] for s in steps),
            "min_margin_a": min(margins),
            "mean_margin_a": sum(margins) / len(margins),
        })

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            if "error" in r:
                print(f"{r['pair']}: {r['error']}")
                continue
            noise_ratio = (r["worst_max_abs_diff"] / r["min_margin_a"]
                           if r["min_margin_a"] > 0 else float("inf"))
            print(f"{r['pair'][0]} vs {r['pair'][1]}: all_argmax_equal={r['all_argmax_equal']} "
                  f"worst_max|Δ|={r['worst_max_abs_diff']:.6g} "
                  f"margin(min/mean)={r['min_margin_a']:.6g}/{r['mean_margin_a']:.6g} "
                  f"noise/margin={noise_ratio:.4g}")
            for s in r["steps"]:
                flag = "" if s["argmax_equal"] else "  <-- ARGMAX DIVERGES"
                print(f"  step {s['step']:3d}: max|Δ|={s['max_abs_diff']:.6g} "
                      f"mean|Δ|={s['mean_abs_diff']:.6g} margin={s['top1_top2_margin_a']:.6g}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
