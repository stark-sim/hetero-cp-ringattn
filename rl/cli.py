"""CLI: python3 -m rl.cli audit --repo-root DIR --out FILE.

Phases e6/report are added by S7-3/S7-4; only audit exists in S7-1.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m rl.cli", description="007 rl-scheduling CLI")
    sub = ap.add_subparsers(dest="cmd")
    p_audit = sub.add_parser("audit", help="FR-701 environment & backend reachability audit")
    p_audit.add_argument("--repo-root", default=os.getcwd())
    p_audit.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.cmd != "audit":
        ap.print_help(sys.stderr)
        return 2

    from rl.audit import run_audit

    repo_root = os.path.abspath(args.repo_root)
    out = args.out or os.path.join(repo_root, "reports", "007-rl-scheduling", "raw", "rl_backend_audit.json")
    doc = run_audit(repo_root)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")

    s = doc.get("summary", {})
    restored = ",".join(s.get("hosts_restored", [])) or "none"
    blocked_map = s.get("hosts_blocked") or {}
    blocked = ",".join("%s=%s" % (k, v) for k, v in blocked_map.items()) or "none"
    print("audit: hosts=%d restored=%s blocked=%s" % (int(s.get("hosts_total", 0)), restored, blocked))
    lr = s.get("learnability", {})
    print(
        "learnability: status=%s variant=%s pass_rate=%s signal=%s"
        % (lr.get("status"), lr.get("chosen_variant") or "-", lr.get("chosen_pass_rate"), lr.get("signal"))
    )
    arms = s.get("arms") or {}
    print("arms: " + " ".join("%s=%s" % (k, v) for k, v in arms.items()))
    print("wrote " + out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
