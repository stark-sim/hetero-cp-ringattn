"""Command-line entry for the E7 discrete-event simulator (010-e7-simulator).

Subcommands::

    python3 -m sim.cli calibrate [--repo-root DIR] [--out PATH]

``calibrate`` reads local measured raw (005/006/008/009, git-ignored under
``reports/*/raw/``) and writes ``raw/sim_calibration.json`` (schema
``e7-calibration-v0``).  Missing raw files are recorded under ``skipped`` and
never fail the run.

Later tasks add ``run`` (FR-1002), ``validate`` (FR-1003), ``sweep``
(FR-1004) and ``report`` (FR-1005).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from sim.calibrate import calibrate, write_calibration


def _repo_root_default() -> str:
    # sim/cli.py -> parents[1] is the repository root
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cmd_calibrate(args: argparse.Namespace, command: str) -> int:
    del command
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    out_path = args.out or os.path.join(
        repo_root, "reports/010-e7-simulator/raw/sim_calibration.json"
    )
    doc = calibrate(repo_root)
    write_calibration(doc, out_path)

    profiles = doc.get("profiles") or {}
    print(
        "calibrate: schema=%s profiles=%d skipped=%d warnings=%d"
        % (
            doc.get("schema"),
            len(profiles),
            len(doc.get("skipped") or []),
            len(doc.get("warnings") or []),
        )
    )
    for name in sorted(profiles):
        p = profiles[name]
        print(
            "  profile %-12s fit=%-19s n=%d intercept_ms=%s ms_per_token=%s "
            "decode_ms_per_step=%s"
            % (
                name,
                p.get("fit"),
                p.get("n", 0),
                p.get("intercept_ms"),
                p.get("ms_per_token"),
                p.get("decode_ms_per_step"),
            )
        )
    ring = doc.get("ring")
    if ring:
        print(
            "  ring: layers=%s wire_bptpl=%s bw_kBps=%s prefill_compute_ms=%s"
            % (
                ring.get("layers"),
                ring.get("wire_bytes_per_token_per_layer"),
                ring.get("effective_bandwidth_kbytes_per_s"),
                ring.get("prefill_compute_ms"),
            )
        )
    else:
        print("  ring: missing (see skipped)")
    cap = doc.get("capacity") or {}
    print(
        "  capacity: bytes_per_token=%s reserve_mb=%s"
        % (cap.get("bytes_per_token"), cap.get("reserve_mb"))
    )
    for item in doc.get("skipped") or []:
        print("  skipped %s: %s" % (item.get("item"), item.get("reason")))
    for warning in doc.get("warnings") or []:
        print("  warning: %s" % warning)
    print("wrote %s" % out_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m sim.cli",
        description=(
            "E7 discrete-event scheduler simulator (010-e7-simulator); "
            "outputs are model-level and tagged simulator:e7-discrete-event"
        ),
    )
    sub = parser.add_subparsers(dest="subcommand")

    cal = sub.add_parser(
        "calibrate",
        help=(
            "derive calibration parameters from measured 005/006/008/009 raw "
            "(FR-1001) -> e7-calibration-v0"
        ),
    )
    cal.add_argument(
        "--repo-root",
        default=None,
        help="repository root (default: parent of sim/)",
    )
    cal.add_argument(
        "--out",
        default=None,
        help="output JSON path (default: <repo>/reports/010-e7-simulator/raw/sim_calibration.json)",
    )
    cal.set_defaults(func=_cmd_calibrate)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    ns = parser.parse_args(raw_argv)
    if getattr(ns, "func", None) is None:
        parser.print_usage()
        return 2
    command = " ".join(["python3", "-m", "sim.cli"] + raw_argv)
    return int(ns.func(ns, command))


if __name__ == "__main__":
    sys.exit(main())
