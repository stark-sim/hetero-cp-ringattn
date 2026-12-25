"""CLI: python3 -m rl.cli {audit,selftest,e6,report}.

audit    --repo-root DIR --out FILE  (FR-701, S7-1)
selftest [--json]                    (FR-702, S7-2)
e6       --repo-root DIR --raw-dir DIR [--arms a,b,c] [--skip-existing]
                                     (FR-703, S7-3)
report   --repo-root DIR [--out-dir DIR]
                                     (FR-704, S7-4)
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
    p_self = sub.add_parser("selftest", help="FR-702 scheduling primitives + rl-event-v0 selftest")
    p_self.add_argument("--json", action="store_true", help="print the full summary as json")
    p_e6 = sub.add_parser("e6", help="FR-703 three-arm A/B/C run (needs raw/rl_backend_audit.json)")
    p_e6.add_argument("--repo-root", default=os.getcwd())
    p_e6.add_argument("--raw-dir", default="")
    p_e6.add_argument("--arms", default="a,b,c", help="comma-separated arms from a,b,c")
    p_e6.add_argument("--skip-existing", action="store_true", help="reuse raw/rl_e6_<arm>.json + events when present")
    p_rep = sub.add_parser("report", help="FR-704 render summary.md (6 sections) + cmd.txt from raw")
    p_rep.add_argument("--repo-root", default=os.getcwd())
    p_rep.add_argument("--out-dir", default="")
    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        from rl.events import EVENT_KINDS
        from rl.scheduler import run_selftest

        doc = run_selftest()
        if args.json:
            print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
        else:
            print(
                "selftest: ok=%s events=%d accepted=%d discarded_stale=%d versions=%d current_version=%d deterministic=%s"
                % (
                    doc.get("ok"),
                    int(doc.get("events", 0)),
                    int(doc.get("accepted", 0)),
                    int(doc.get("discarded_stale", 0)),
                    int(doc.get("versions", 0)),
                    int(doc.get("current_version", 0)),
                    doc.get("deterministic"),
                )
            )
            counts = doc.get("counts", {})
            print("counts: " + " ".join("%s=%d" % (k, int(counts.get(k, 0))) for k in EVENT_KINDS))
        return 0 if doc.get("ok") else 1
    if args.cmd == "e6":
        from rl.e6 import E6Error, run_e6

        repo_root = os.path.abspath(args.repo_root)
        raw_dir = args.raw_dir or os.path.join(repo_root, "reports", "007-rl-scheduling", "raw")
        arms = [a for a in str(args.arms).split(",") if a.strip()]
        try:
            results = run_e6(
                repo_root,
                raw_dir,
                arms=arms,
                skip_existing=bool(args.skip_existing),
            )
        except E6Error as exc:
            print("e6 failed: %s" % (exc,), file=sys.stderr)
            return 1
        for arm in arms:
            s = results.get(arm.strip().lower()) or {}
            print(
                "arm %s: status=%s steps=%s accepted=%s discarded=%s staleness_max=%s staleness_mean=%s samples_per_s=%s learner_util=%s eval_first=%s eval_last=%s"
                % (
                    arm.strip().lower(),
                    s.get("status"),
                    s.get("steps"),
                    s.get("accepted"),
                    s.get("discarded"),
                    s.get("staleness_max"),
                    s.get("staleness_mean"),
                    s.get("samples_per_s"),
                    s.get("learner_util"),
                    s.get("eval_first"),
                    s.get("eval_last"),
                )
            )
        print("wrote " + raw_dir)
        return 0
    if args.cmd == "report":
        from rl.report import ARM_ORDER, write_report

        repo_root = os.path.abspath(args.repo_root)
        res = write_report(repo_root, out_dir=(args.out_dir or None))
        present = res.get("present") or {}
        flags = ["audit=yes" if present.get("audit") else "audit=skipped"]
        for arm in ARM_ORDER:
            flags.append("arm%s=%s" % (arm, "yes" if present.get(arm) else "skipped"))
        print("report: %s" % " ".join(flags))
        print("wrote %s" % res["summary"])
        print("wrote %s" % res["cmd"])
        return 0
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
