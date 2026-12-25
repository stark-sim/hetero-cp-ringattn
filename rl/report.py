"""FR-704 E6 report generator: raw JSON/JSONL -> summary.md + cmd.txt.

Reads the git-ignored raw files under ``reports/007-rl-scheduling/raw/``::

    rl_backend_audit.json   (rl-audit-v0, FR-701)
    rl_e6_{a,b,c}.json      (rl-run-v0, FR-703)
    rl_{a,b,c}_events.jsonl (rl-event-v0, FR-703)

and renders ``reports/007-rl-scheduling/summary.md`` with six sections
(1 environment & backend audit / 2 scheduling primitives + event counts and
timeline / 3 three-arm comparison table / 4 reward-steps curve / 5 honest
boundaries / 6 reproduce commands) plus ``cmd.txt``.  Derived observations
(ratios, eval deltas, histogram summaries, consistency checks) are computed
from raw here -- never hard-coded numbers.

All numbers are physical measurements on three real devices
(``data_source=measured:e6-rl``), but small-scale: single seed, 0.5B model,
16 steps, one learner GPU.  Missing raw files render as
``skipped：未找到 raw ...`` in the affected sections and never raise.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from rl import DATA_SOURCE
from rl.events import EVENT_KINDS, read_events

REPORT_DIR_REL = "reports/007-rl-scheduling"
RAW_DIR_REL = REPORT_DIR_REL + "/raw"
AUDIT_REL = RAW_DIR_REL + "/rl_backend_audit.json"
ARM_ORDER: Tuple[str, ...] = ("a", "b", "c")
ARM_RELS = {arm: RAW_DIR_REL + "/rl_e6_%s.json" % arm for arm in ARM_ORDER}
EVENT_RELS = {arm: RAW_DIR_REL + "/rl_%s_events.jsonl" % arm for arm in ARM_ORDER}
EVENT_KIND_ORDER: Tuple[str, ...] = tuple(EVENT_KINDS)

ARM_LABELS = {
    "a": "A 同构 co-located（同卡串行 rollout+learner）",
    "b": "B 解耦同构（white learner + laptop CUDA rollout）",
    "c": "C 解耦异构（white learner + CUDA/MPS·MLX rollout 池）",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_file(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit(repo_root: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        text = out.decode("utf-8", "replace").strip()
        return text or "unknown"
    except Exception:
        return "unknown"


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    text = ("%." + str(digits) + "f") % num
    if "." in text:
        text = text.rstrip("0").rstrip(".")
        if text in ("", "-0"):
            text = "0"
    return text


def _fmt_signed(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    sign = "+" if num >= 0 else ""
    return sign + _fmt(num, digits)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ", ".join(_cell(v) for v in value)
    text = str(value)
    if text == "":
        return "-"
    text = " ".join(text.split())
    return text.replace("|", "/")


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def _skipped_note(rel: str, hint: str) -> str:
    return "skipped：未找到 raw `%s`（先运行对应的 PHASE=%s；本节不伪造数值）。" % (rel, hint)


def _skipped_arms_note() -> str:
    return "skipped：未找到任何 arm raw（先运行 PHASE=e6；本节不伪造数值）。"


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _count_lines(path: str) -> int:
    n = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


# ---------------------------------------------------------------------------
# load_raw / derive
# ---------------------------------------------------------------------------


def load_raw(repo_root: str) -> Dict[str, Any]:
    """Load audit + three arm run docs + event-file stats (never raises)."""
    repo_root = os.path.abspath(repo_root)
    out: Dict[str, Any] = {
        "repo_root": repo_root,
        "present": {},
        "sha256": {},
        "paths": {},
        "audit": None,
        "arms": {},
        "events": {},
    }
    audit_path = os.path.join(repo_root, AUDIT_REL)
    out["paths"]["audit"] = audit_path
    audit = _load_json(audit_path)
    out["present"]["audit"] = audit is not None
    if audit is not None:
        out["sha256"]["audit"] = sha256_file(audit_path)
        out["audit"] = audit
    for arm in ARM_ORDER:
        arm_path = os.path.join(repo_root, ARM_RELS[arm])
        out["paths"][arm] = arm_path
        doc = _load_json(arm_path)
        out["present"][arm] = doc is not None
        if doc is not None:
            out["sha256"][arm] = sha256_file(arm_path)
            out["arms"][arm] = doc
        ev_path = os.path.join(repo_root, EVENT_RELS[arm])
        out["paths"]["events_" + arm] = ev_path
        ev_present = os.path.isfile(ev_path)
        out["events"][arm] = {
            "path": ev_path,
            "present": ev_present,
            "sha256": sha256_file(ev_path) if ev_present else None,
            "lines": _count_lines(ev_path) if ev_present else 0,
        }
    return out


def _counts_from_events(path: str) -> Tuple[Optional[Dict[str, int]], Optional[int]]:
    try:
        events = read_events(path)
    except Exception:
        return None, None
    counts: Dict[str, int] = {k: 0 for k in EVENT_KIND_ORDER}
    for ev in events:
        kind = ev.get("kind")
        if isinstance(kind, str):
            counts[kind] = counts.get(kind, 0) + 1
    return counts, len(events)


def _derive_arm(arm: str, doc: Dict[str, Any], ev_info: Dict[str, Any]) -> Dict[str, Any]:
    samples = doc.get("samples") or {}
    learner = doc.get("learner") or {}
    staleness = doc.get("staleness") or {}
    reward = doc.get("reward") or {}
    meta = doc.get("meta") or {}
    hparams = meta.get("hparams") or {}
    counts = doc.get("counts") or {}
    curve = [dict(p) for p in (reward.get("curve") or []) if isinstance(p, dict)]

    eval_list = [dict(x) for x in (reward.get("eval") or []) if isinstance(x, dict) and x.get("step") is not None]
    eval_list.sort(key=lambda x: int(x.get("step")))
    eval_vals = [v for v in (_num(x.get("eval_reward")) for x in eval_list) if v is not None]
    eval_initial = eval_vals[0] if eval_vals else None
    eval_final = eval_vals[-1] if eval_vals else None
    eval_delta = (
        round(eval_final - eval_initial, 6)
        if (eval_initial is not None and eval_final is not None)
        else None
    )

    step_busy = [int(x) for x in (learner.get("step_busy_ms") or []) if isinstance(x, (int, float))]
    mean_step_busy = round(sum(step_busy) / float(len(step_busy)), 2) if step_busy else None

    train_vals = [v for v in (_num(p.get("train_reward_mean")) for p in curve) if v is not None]
    train_first = train_vals[0] if train_vals else None
    train_last = train_vals[-1] if train_vals else None

    finished = samples.get("finished")
    accepted = samples.get("accepted")
    discarded = samples.get("discarded_stale")
    accepted_consistent: Optional[bool] = None
    if finished is not None and accepted is not None and discarded is not None:
        try:
            accepted_consistent = int(accepted) + int(discarded) == int(finished)
        except (TypeError, ValueError):
            accepted_consistent = None

    hist = {str(k): int(v) for k, v in (staleness.get("histogram") or {}).items()}
    disc_hist = {str(k): int(v) for k, v in (staleness.get("discarded_histogram") or {}).items()}
    discarded_count = staleness.get("discarded_count")
    if discarded_count is None:
        discarded_count = discarded

    ev_counts: Optional[Dict[str, int]] = None
    ev_n: Optional[int] = None
    ev_consistent: Optional[bool] = None
    if ev_info.get("present"):
        ev_counts, ev_n = _counts_from_events(ev_info.get("path") or "")
        if ev_counts is not None:
            keys = set(list(ev_counts.keys()) + list(counts.keys()))
            try:
                ev_consistent = all(
                    int(ev_counts.get(k, 0)) == int(counts.get(k, 0) or 0) for k in keys
                )
            except (TypeError, ValueError):
                ev_consistent = False

    return {
        "arm": arm,
        "present": True,
        "arm_name": meta.get("arm_name"),
        "model": meta.get("model"),
        "task_variant": meta.get("task_variant"),
        "commit": meta.get("commit"),
        "lr": meta.get("lr"),
        "seed": meta.get("seed"),
        "lora": meta.get("lora") or {},
        "hparams": hparams,
        "window_ms": doc.get("window_ms"),
        "steps": learner.get("steps_completed"),
        "counts": counts,
        "finished": finished,
        "accepted": accepted,
        "discarded": discarded,
        "discarded_count": discarded_count,
        "samples_per_s": samples.get("samples_per_s"),
        "busy_ms": learner.get("busy_ms"),
        "utilization": learner.get("utilization"),
        "mean_step_busy_ms": mean_step_busy,
        "step_busy_ms": step_busy,
        "staleness_max": staleness.get("max"),
        "staleness_mean": staleness.get("mean"),
        "staleness_p50": staleness.get("p50"),
        "staleness_p90": staleness.get("p90"),
        "histogram": hist,
        "discarded_histogram": disc_hist,
        "n_consumed": staleness.get("n_consumed"),
        "eval": eval_list,
        "eval_initial": eval_initial,
        "eval_final": eval_final,
        "eval_delta": eval_delta,
        "eval_initial_step": int(eval_list[0].get("step")) if eval_list else None,
        "eval_final_step": int(eval_list[-1].get("step")) if eval_list else None,
        "train_curve": curve,
        "train_first": train_first,
        "train_last": train_last,
        "max_staleness": hparams.get("max_staleness"),
        "mode": hparams.get("mode"),
        "prompts_per_lease": hparams.get("prompts_per_lease"),
        "rollout_lanes": hparams.get("rollout_lanes"),
        "backlog_limit_samples": hparams.get("backlog_limit_samples"),
        "short_steps": meta.get("short_steps") or [],
        "remote_calls": meta.get("remote_calls"),
        "rollout_workers": meta.get("rollout_workers") or [],
        "learner_meta": meta.get("learner") or {},
        "colocated": meta.get("colocated"),
        "degrade_notes": meta.get("degrade_notes") or [],
        "honesty_notes": meta.get("honesty_notes") or [],
        "accepted_consistent": accepted_consistent,
        "events_counts": ev_counts,
        "events_n": ev_n,
        "events_consistent": ev_consistent,
    }


def _val(arms: Dict[str, Any], arm: str, field: str) -> Any:
    a = arms.get(arm)
    return None if not a else a.get(field)


def _derive_obs(arms: Dict[str, Any]) -> Dict[str, Any]:
    present = [k for k in ARM_ORDER if arms.get(k)]

    def _ratio(x: Any, y: Any) -> Optional[float]:
        fx = _num(x)
        fy = _num(y)
        if fx is None or fy is None or fy <= 0:
            return None
        return round(fx / fy, 2)

    obs: Dict[str, Any] = {
        "present_arms": present,
        "sps_rank": [],
        "util_rank": [],
        "sps_ratio_a_over_b": _ratio(_val(arms, "a", "samples_per_s"), _val(arms, "b", "samples_per_s")),
        "sps_ratio_a_over_c": _ratio(_val(arms, "a", "samples_per_s"), _val(arms, "c", "samples_per_s")),
        "sps_ratio_b_over_c": _ratio(_val(arms, "b", "samples_per_s"), _val(arms, "c", "samples_per_s")),
        "sps_ratio_c_over_b": _ratio(_val(arms, "c", "samples_per_s"), _val(arms, "b", "samples_per_s")),
        "eval_initial_all_equal": None,
        "eval_final_all_equal": None,
        "accepted_consistent_all": None,
        "events_consistent_all": None,
        "hist_lags": [],
    }
    ranked = sorted(
        [(k, float(arms[k]["samples_per_s"])) for k in present if _num(arms[k].get("samples_per_s")) is not None],
        key=lambda kv: (-kv[1], kv[0]),
    )
    obs["sps_rank"] = [k for k, _ in ranked]
    ranked_u = sorted(
        [(k, float(arms[k]["utilization"])) for k in present if _num(arms[k].get("utilization")) is not None],
        key=lambda kv: (-kv[1], kv[0]),
    )
    obs["util_rank"] = [k for k, _ in ranked_u]

    if all(arms.get(k) for k in ARM_ORDER):
        inits = [arms[k]["eval_initial"] for k in ARM_ORDER]
        finals = [arms[k]["eval_final"] for k in ARM_ORDER]
        if all(v is not None for v in inits):
            obs["eval_initial_all_equal"] = len({round(float(v), 6) for v in inits}) == 1
        if all(v is not None for v in finals):
            obs["eval_final_all_equal"] = len({round(float(v), 6) for v in finals}) == 1

    cons = [arms[k]["accepted_consistent"] for k in present if arms[k].get("accepted_consistent") is not None]
    if cons:
        obs["accepted_consistent_all"] = all(cons)
    evc = [arms[k]["events_consistent"] for k in present if arms[k].get("events_consistent") is not None]
    if evc:
        obs["events_consistent_all"] = all(evc)

    lags = set()
    for k in present:
        for key in (arms[k].get("histogram") or {}).keys():
            try:
                lags.add(int(key))
            except (TypeError, ValueError):
                continue
    obs["hist_lags"] = sorted(lags)
    return obs


def derive(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Derive per-arm metrics and cross-arm observations from loaded raw."""
    arms_src = raw.get("arms") or {}
    events_src = raw.get("events") or {}
    arms: Dict[str, Any] = {}
    for arm in ARM_ORDER:
        doc = arms_src.get(arm)
        if not isinstance(doc, dict):
            arms[arm] = None
            continue
        arms[arm] = _derive_arm(arm, doc, events_src.get(arm) or {})
    return {"arms": arms, "obs": _derive_obs(arms)}


# ---------------------------------------------------------------------------
# summary.md sections
# ---------------------------------------------------------------------------


def _render_header(raw: Dict[str, Any], generated_at: str, commit: str) -> str:
    lines = [
        "# 007 rl-scheduling — E6 三组对照：co-located 同构 / 解耦同构 / 解耦+异构 rollout（RL 调度原型）",
        "",
        "- 生成时间（UTC）：%s" % generated_at,
        "- 代码基线：`%s`（零 Rust 改动：仅 rl/、scripts/、docs/、reports/；`rust/` 未修改）" % commit,
        "- 输出性质：`data_source=%s` —— 三设备真实运行实测（white RTX 4090 / laptop RTX 4060 / local-mac Apple Silicon MLX），但为小规模单 seed（Qwen2-0.5B、16 步、samples_per_step=64、一个 learner GPU），不作显著性结论"
        % DATA_SOURCE,
        "- 脚本：`scripts/run_e6_rl_scheduling.sh`（本次 PHASE=analyze）；复跑命令与完整环境见同目录 `cmd.txt`",
        "- 原始产物（`raw/`，已由 `.gitignore` 的 `reports/**/raw/` 忽略；本报告由 `PHASE=analyze` 从 raw 生成）：",
    ]
    present = raw.get("present") or {}
    sha = raw.get("sha256") or {}
    if present.get("audit"):
        lines.append(
            "- `raw/%s`（FR-701 环境与后端审计，sha256 `%s`）"
            % (os.path.basename(AUDIT_REL), sha.get("audit"))
        )
    else:
        lines.append("- `raw/%s`（FR-701 环境与后端审计，**缺失**）" % os.path.basename(AUDIT_REL))
    events = raw.get("events") or {}
    for arm in ARM_ORDER:
        if present.get(arm):
            lines.append(
                "- `raw/%s`（FR-703 臂 %s run，sha256 `%s`）"
                % (os.path.basename(ARM_RELS[arm]), arm.upper(), sha.get(arm))
            )
        else:
            lines.append("- `raw/%s`（FR-703 臂 %s run，**缺失**）" % (os.path.basename(ARM_RELS[arm]), arm.upper()))
        ev = events.get(arm) or {}
        if ev.get("present"):
            lines.append(
                "- `raw/%s`（FR-703 臂 %s 事件流，%d 行，sha256 `%s`）"
                % (os.path.basename(EVENT_RELS[arm]), arm.upper(), int(ev.get("lines") or 0), ev.get("sha256"))
            )
        else:
            lines.append("- `raw/%s`（FR-703 臂 %s 事件流，**缺失**）" % (os.path.basename(EVENT_RELS[arm]), arm.upper()))
    commits = []
    audit = raw.get("audit")
    if isinstance(audit, dict) and audit.get("repo_commit"):
        commits.append("audit `%s`" % audit.get("repo_commit"))
    for arm in ARM_ORDER:
        doc = (raw.get("arms") or {}).get(arm)
        meta = (doc or {}).get("meta") or {}
        if isinstance(doc, dict) and meta.get("commit"):
            commits.append("%s `%s`" % (arm.upper(), meta.get("commit")))
    if commits:
        lines.append("- raw 内记录 commit：%s" % " / ".join(commits))
    return "\n".join(lines)


def _audit_rollout_cell(ad: Dict[str, Any]) -> str:
    roll = ad.get("rollout")
    if isinstance(roll, dict):
        s = "%s/%s" % (roll.get("host") or "-", roll.get("backend") or "-")
        extra = []
        for key in ("runtime", "mode"):
            if roll.get(key):
                extra.append(str(roll.get(key)))
        if roll.get("shares_gpu_with_learner"):
            extra.append("shares_gpu_with_learner=true")
        if roll.get("peft") is False:
            extra.append("peft=false")
        if extra:
            s += " (" + ", ".join(extra) + ")"
        return s
    pool = ad.get("rollout_pool") or []
    items = []
    for p in pool:
        if not isinstance(p, dict):
            continue
        it = "%s/%s" % (p.get("host") or "-", p.get("backend") or "-")
        ex = []
        if p.get("runtime"):
            ex.append(str(p.get("runtime")))
        if p.get("peft") is False:
            ex.append("peft=false")
        if ex:
            it += " (" + ", ".join(ex) + ")"
        items.append(it)
    return ("pool: " + " + ".join(items)) if items else "-"


def _render_section1(raw: Dict[str, Any]) -> str:
    title = "## 1. 环境与后端审计（FR-701，`raw/rl_backend_audit.json`）"
    audit = raw.get("audit")
    if not isinstance(audit, dict):
        return title + "\n\n" + _skipped_note(AUDIT_REL, "audit")
    lines = [title, ""]
    task = audit.get("task") or {}
    summary = audit.get("summary") or {}
    lines.append(
        "- schema：`%s`；captured_at：%s；repo_commit：`%s`；model：`%s`；model_1_5b：`%s`"
        % (
            audit.get("schema"),
            audit.get("captured_at") or "-",
            audit.get("repo_commit") or "-",
            audit.get("model") or "-",
            audit.get("model_1_5b") or "-",
        )
    )
    if task:
        variants = task.get("variants") or []
        vtext = " / ".join(
            "%s [%s,%s]"
            % (
                v.get("name"),
                (v.get("range") or [None, None])[0],
                (v.get("range") or [None, None])[1],
            )
            for v in variants
        )
        lines.append(
            "- 任务：prompt `%s`；variants：%s；parse_rule：%s；reward_rule：%s；train_n=%s eval_n=%s seed=%s"
            % (
                task.get("prompt_template"),
                vtext or "-",
                task.get("parse_rule"),
                task.get("reward_rule"),
                task.get("train_n"),
                task.get("eval_n"),
                task.get("seed"),
            )
        )
    if summary:
        restored = summary.get("hosts_restored") or []
        blocked_map = summary.get("hosts_blocked") or {}
        blocked = ",".join("%s=%s" % (k, v) for k, v in blocked_map.items()) or "none"
        lr_s = summary.get("learnability") or {}
        arms_s = summary.get("arms") or {}
        lines.append(
            "- 汇总：hosts_total=%s restored=%s blocked=%s；restored_backends=%s；learnability variant=%s pass_rate=%s signal=%s；arms %s"
            % (
                summary.get("hosts_total"),
                ",".join(restored) or "none",
                blocked,
                ",".join(summary.get("restored_backends") or []) or "none",
                lr_s.get("chosen_variant") or "-",
                _fmt(lr_s.get("chosen_pass_rate"), 6),
                _fmt(lr_s.get("signal")),
                " ".join("%s=%s" % (k, v) for k, v in arms_s.items()) or "-",
            )
        )

    # 1.1 hosts
    hosts = audit.get("hosts") or []
    lines.extend(["", "### 1.1 主机与依赖（hosts）", ""])
    rows = []
    smoke_parts = []
    for h in hosts:
        if not isinstance(h, dict):
            continue
        status = h.get("status") or "-"
        if h.get("blocked_reason"):
            status = "%s (%s)" % (status, h.get("blocked_reason"))
        models = h.get("models") or {}
        models_cell = ", ".join("%s=%s" % (name, "yes" if ok else "no") for name, ok in models.items()) or "-"
        rows.append([
            _cell(h.get("name")),
            _cell(h.get("backend")),
            _cell(h.get("kind")),
            _cell(h.get("role")),
            _cell(status),
            _cell(h.get("gpu")),
            _cell(h.get("learner_ready")),
            _cell(h.get("rollout_ready")),
            _cell(models_cell),
        ])
        sm = h.get("smoke") or {}
        if isinstance(sm, dict) and sm:
            piece = "%s smoke=%s `%s`" % (
                h.get("name"),
                "ok" if sm.get("ok") else "fail",
                str(sm.get("output") or "").strip(),
            )
            msm = h.get("mlx_smoke")
            if isinstance(msm, dict) and msm:
                piece += " / mlx_smoke=%s `%s`" % (
                    "ok" if msm.get("ok") else "fail",
                    str(msm.get("output") or "").strip(),
                )
            smoke_parts.append(piece)
    if rows:
        lines.append(_md_table(
            ["host", "backend", "kind", "role", "status", "gpu", "learner_ready", "rollout_ready", "models"],
            rows,
        ))
        if smoke_parts:
            lines.append("")
            lines.append("- smoke：%s" % "；".join(smoke_parts))
    else:
        lines.append("- hosts：skipped（audit.hosts 为空）")

    # 1.2 environments
    lines.extend(["", "### 1.2 落点环境（learner_env / rollout_env）", ""])
    env_rows = []
    for h in hosts:
        if not isinstance(h, dict):
            continue
        by_exe = {}
        for e in h.get("envs") or []:
            if isinstance(e, dict) and e.get("exe"):
                by_exe[e.get("exe")] = e
        ro_exe = h.get("rollout_env") or ""
        seen = set()
        for key, label in (("learner_env", "learner"), ("rollout_env", "rollout")):
            exe = h.get(key) or ""
            if not exe or exe in seen:
                continue
            seen.add(exe)
            if label == "learner" and exe == ro_exe:
                label = "learner+rollout"
            e = by_exe.get(exe) or {}
            env_rows.append([
                _cell(h.get("name")),
                label,
                _cell(exe),
                _cell(e.get("torch")),
                _cell(e.get("transformers")),
                _cell(e.get("peft")),
                _cell(e.get("cuda")),
                _cell(e.get("mlx")),
                _cell(e.get("mlx_lm")),
            ])
    if env_rows:
        lines.append(_md_table(
            ["host", "role", "exe", "torch", "transformers", "peft", "cuda", "mlx", "mlx_lm"],
            env_rows,
        ))
        lines.append("")
        lines.append(
            "- 注：`ERR:...` 表示该环境缺包；local-mac 无 torch/peft，rollout 走 mlx_lm（`rl/rollout_mlx.py`）；"
            "learner 仅在 white CUDA（手写 torch LoRA 注入，见 §5）；pearl 为 ROCm/HIP 候选环境，未用于本轮三臂。"
        )
    else:
        lines.append("- 环境：skipped（learner_env / rollout_env 为空）")

    # 1.3 learnability
    lr = audit.get("learnability") or {}
    lines.extend(["", "### 1.3 可学习性探针（base task pass rate）", ""])
    if not lr:
        lines.append("- skipped：audit.learnability 为空")
    else:
        probe = lr.get("probe") or {}
        lines.append(
            "- 探针：status=%s；host=%s；device=%s；probe.device=%s；eval_n=%s；seed=%s；max_new_tokens=%s；parse_rule=%s；elapsed_s=%s"
            % (
                lr.get("status"),
                lr.get("host"),
                lr.get("device"),
                probe.get("device") or "-",
                lr.get("eval_n"),
                lr.get("seed"),
                lr.get("max_new_tokens"),
                lr.get("parse_rule"),
                _fmt(lr.get("elapsed_s"), 2),
            )
        )
        lines.append(
            "- 选择：chosen_variant=%s；chosen_pass_rate=%s；signal=%s；reason=%s"
            % (
                lr.get("chosen_variant") or "-",
                _fmt(lr.get("chosen_pass_rate"), 6),
                _fmt(lr.get("signal")),
                lr.get("reason") or "-",
            )
        )
        ranges = {}
        for v in task.get("variants") or []:
            rng = v.get("range") or []
            if len(rng) == 2:
                ranges[v.get("name")] = "[%s, %s]" % (rng[0], rng[1])
        variants = probe.get("variants") or []
        if variants:
            rows = []
            for v in variants:
                rows.append([
                    _cell(v.get("name")),
                    ranges.get(v.get("name"), "-"),
                    _cell(v.get("n")),
                    _cell(v.get("n_correct")),
                    _fmt(v.get("pass_rate"), 6),
                    "yes" if v.get("name") == lr.get("chosen_variant") else "",
                ])
            lines.append("")
            lines.append(_md_table(["variant", "range", "n", "n_correct", "pass_rate", "chosen"], rows))
            chosen = None
            for v in variants:
                if v.get("name") == lr.get("chosen_variant"):
                    chosen = v
                    break
            samples = (chosen or {}).get("samples") or []
            if samples:
                lines.append("")
                lines.append(
                    "- chosen variant（%s）前 %d 条样本（probe.samples）："
                    % (lr.get("chosen_variant"), min(3, len(samples)))
                )
                lines.append("")
                srows = []
                for s in samples[:3]:
                    srows.append([
                        _cell(s.get("prompt_id")),
                        _cell(s.get("prompt")),
                        _cell(s.get("answer")),
                        "`%s`" % _cell(s.get("completion")),
                        _cell(s.get("parsed")),
                        _cell(s.get("correct")),
                    ])
                lines.append(_md_table(["prompt_id", "prompt", "answer", "completion", "parsed", "correct"], srows))

    # 1.4 arms placement
    dec = audit.get("decisions") or {}
    lines.extend(["", "### 1.4 三臂落点与降级（decisions.arms）", ""])
    lines.append(
        "- 同构定义：%s；异构定义：%s"
        % (dec.get("homogeneous_definition") or "-", dec.get("heterogeneous_definition") or "-")
    )
    arm_dec = dec.get("arms") or {}
    if arm_dec:
        lines.append("")
        rows = []
        notes = []
        for name, ad in arm_dec.items():
            if not isinstance(ad, dict):
                continue
            learner = ad.get("learner") or {}
            learner_cell = "%s/%s" % (learner.get("host") or "-", learner.get("backend") or "-")
            if learner.get("gpu"):
                learner_cell += " (%s)" % learner.get("gpu")
            rows.append([
                _cell(name),
                _cell(ad.get("status")),
                _cell(learner_cell),
                _cell(_audit_rollout_cell(ad)),
                _cell(ad.get("max_staleness")),
                _cell("; ".join(ad.get("degrade_notes") or []) or "-"),
            ])
            if ad.get("note"):
                notes.append("- %s 备注：%s" % (name, ad.get("note")))
        lines.append(_md_table(["arm", "status", "learner", "rollout", "max_staleness", "degrade_notes"], rows))
        if notes:
            lines.append("")
            for n in notes:
                lines.append(n)
    else:
        lines.append("- decisions.arms：skipped（为空）")
    return "\n".join(lines)


def _render_section2(raw: Dict[str, Any], derived: Dict[str, Any]) -> str:
    arms = derived.get("arms") or {}
    obs = derived.get("obs") or {}
    evs = raw.get("events") or {}
    lines = ["## 2. 调度原语与版本/租约/staleness 机制（FR-702）", ""]
    lines.append(
        "- 事件模型（`rl-event-v0`，`rl/events.py`）：%d 类事件 `%s`；事件带 `seq`（从 0 起严格递增）与 `ts_ms`（非降），由 `validate_stream` 校验。"
        % (len(EVENT_KIND_ORDER), "` / `".join(EVENT_KIND_ORDER))
    )
    lines.append(
        "- 版本与租约：learner 每完成一步发布新 adapter 版本（`version_publish`）并递增 `current_version`；"
        "rollout 批以租约（lease）下发，租约绑定 `version` 与 `prompt_ids`（`ttl_ms` 过期回收），样本带 `policy_version`。"
    )
    lines.append(
        "- staleness 与丢弃：learner 取样本时 `lag = current_version − policy_version`；`lag ≤ max_staleness`（A=0，B/C=2）"
        "接受并计入 `staleness.histogram`，否则丢弃并记 `sample_discard_stale`（`discarded_histogram` 按 lag 计数）。"
    )
    ev_parts = []
    for arm in ARM_ORDER:
        info = evs.get(arm) or {}
        if info.get("present"):
            ev_parts.append(
                "%s `raw/%s` %d 行（sha256 `%s`）"
                % (
                    arm.upper(),
                    os.path.basename(EVENT_RELS[arm]),
                    int(info.get("lines") or 0),
                    info.get("sha256"),
                )
            )
        else:
            ev_parts.append("%s skipped（缺失）" % arm.upper())
    lines.append("- 事件流文件（`rl-event-v0`）：" + "；".join(ev_parts))
    ec = obs.get("events_consistent_all")
    if ec is not None:
        lines.append(
            "- 事件流一致性：`rl.events` 重放事件流逐 kind 计数与 run json `counts` %s。"
            % ("全部一致" if ec else "**不一致**（见 §3.4）")
        )

    lines.extend(["", "### 2.1 事件计数（按 kind）", ""])
    have = [arm for arm in ARM_ORDER if arms.get(arm)]
    if not have:
        lines.append(_skipped_arms_note())
    else:
        rows = []
        for kind in EVENT_KIND_ORDER:
            row = [kind]
            total = 0
            for arm in ARM_ORDER:
                a = arms.get(arm)
                if not a:
                    row.append("skipped")
                    continue
                val = int((a.get("counts") or {}).get(kind, 0) or 0)
                row.append(str(val))
                total += val
            row.append(str(total))
            rows.append(row)
        total_row = ["**events 行数（jsonl）**"]
        total_lines = 0
        for arm in ARM_ORDER:
            info = evs.get(arm) or {}
            if info.get("present"):
                n = int(info.get("lines") or 0)
                total_lines += n
                total_row.append(str(n))
            else:
                total_row.append("skipped")
        total_row.append(str(total_lines))
        rows.append(total_row)
        lines.append(_md_table(["kind", "A", "B", "C", "合计"], rows))
        if len(have) < len(ARM_ORDER):
            lines.append("")
            lines.append("- 注：缺臂列写 skipped，合计仅计存在臂。")

    lines.extend(["", "### 2.2 时间线摘要", ""])
    if have:
        rows = []
        for arm in ARM_ORDER:
            a = arms.get(arm)
            if not a:
                rows.append([arm.upper()] + ["skipped"] * 7)
                continue
            counts = a.get("counts") or {}
            rows.append([
                arm.upper(),
                _cell(a.get("window_ms")),
                _cell(counts.get("version_publish")),
                _cell(a.get("steps")),
                _fmt(a.get("mean_step_busy_ms"), 2),
                _cell(counts.get("lease_grant")),
                _cell(counts.get("rollout_start")),
                _cell(counts.get("sample_discard_stale")),
            ])
        lines.append(_md_table(
            [
                "arm",
                "window_ms",
                "versions published",
                "learner steps",
                "mean step busy_ms",
                "leases granted",
                "rollout starts",
                "discarded stale",
            ],
            rows,
        ))
    else:
        lines.append("- 时间线：skipped（无 arm raw）")

    lines.extend(["", "### 2.3 背压、short steps 与丢弃 lag 分布", ""])
    if have:
        bp_parts = []
        ss_parts = []
        disc_parts = []
        for arm in ARM_ORDER:
            a = arms.get(arm)
            if not a:
                continue
            if a.get("backlog_limit_samples") is not None:
                lim = a["backlog_limit_samples"]
                extra = ""
                sps = (a.get("hparams") or {}).get("samples_per_step")
                try:
                    if sps:
                        extra = "（= %s × samples_per_step）" % _fmt(int(lim) / float(sps))
                except (TypeError, ValueError, ZeroDivisionError):
                    extra = ""
                bp_parts.append("%s=%s%s" % (arm.upper(), lim, extra))
            elif a.get("mode") == "co_located_serial":
                bp_parts.append("%s 串行无并发池（mode=co_located_serial）" % arm.upper())
            else:
                bp_parts.append("%s 无该字段（单 lane 或背压补丁前完成）" % arm.upper())
            if a.get("short_steps"):
                ss_parts.append(
                    "%s: %s"
                    % (
                        arm.upper(),
                        ", ".join(
                            "step %s n_samples %s" % (x.get("step"), x.get("n_samples"))
                            for x in a["short_steps"]
                            if isinstance(x, dict)
                        ),
                    )
                )
            else:
                ss_parts.append("%s 无" % arm.upper())
            dhist = a.get("discarded_histogram") or {}
            if int(a.get("discarded_count") or 0) > 0:
                disc_parts.append(
                    "%s %s"
                    % (
                        arm.upper(),
                        ", ".join(
                            "lag %s × %s" % (k, v)
                            for k, v in sorted(dhist.items(), key=lambda kv: int(kv[0]))
                        ),
                    )
                )
            else:
                disc_parts.append("%s 无" % arm.upper())
        lines.append("- 背压（backpressure）`hparams.backlog_limit_samples`：%s。" % "；".join(bp_parts))
        lines.append("- short_steps：%s。" % "；".join(ss_parts))
        lines.append("- 丢弃 lag 分布（`staleness.discarded_histogram`）：%s。" % "；".join(disc_parts))
    else:
        lines.append("- skipped（无 arm raw）")
    return "\n".join(lines)


def _render_section3(raw: Dict[str, Any], derived: Dict[str, Any]) -> str:
    arms = derived.get("arms") or {}
    obs = derived.get("obs") or {}
    lines = [
        "## 3. 三组对照表（FR-703 指标：samples/s、learner 利用率、staleness 分布、discarded、versions、window）",
        "",
    ]
    have = [arm for arm in ARM_ORDER if arms.get(arm)]
    if not have:
        return "\n".join(lines + [_skipped_arms_note()])
    first = arms[have[0]]
    hp = first.get("hparams") or {}
    lora = first.get("lora") or {}
    targets = ",".join(lora.get("targets") or [])
    lines.append(
        "- 统一超参（raw `meta.hparams`）：steps=%s prompts_per_step=%s group_size=%s samples_per_step=%s max_new_tokens=%s temperature=%s top_p=%s eval_every=%s；LoRA `%s` r=%s alpha=%s targets=%s；lr=%s seed=%s model=%s task=%s"
        % (
            hp.get("steps"),
            hp.get("prompts_per_step"),
            hp.get("group_size"),
            hp.get("samples_per_step"),
            hp.get("max_new_tokens"),
            hp.get("temperature"),
            hp.get("top_p"),
            hp.get("eval_every"),
            lora.get("format") or "-",
            lora.get("r"),
            lora.get("alpha"),
            targets or "-",
            first.get("lr"),
            first.get("seed"),
            first.get("model"),
            first.get("task_variant"),
        )
    )
    diff_parts = []
    for arm in ARM_ORDER:
        a = arms.get(arm)
        if not a:
            diff_parts.append("%s skipped" % arm.upper())
            continue
        ah = a.get("hparams") or {}
        seg = []
        for k in ("mode", "max_staleness", "prompts_per_lease", "rollout_lanes", "backlog_limit_samples"):
            if k in ah and ah[k] is not None:
                seg.append("%s=%s" % (k, ah[k]))
        diff_parts.append("%s {%s}" % (arm.upper(), ", ".join(seg)))
    lines.append("- 三臂差异参数：%s" % ("；".join(diff_parts)))

    lines.extend(["", "### 3.1 三臂指标对照", ""])
    rows = []
    for arm in ARM_ORDER:
        a = arms.get(arm)
        if not a:
            rows.append([arm.upper()] + ["skipped"] * 12)
            continue
        counts = a.get("counts") or {}
        st = "%s / %s / %s / %s" % (
            _fmt(a.get("staleness_mean"), 4),
            _cell(a.get("staleness_p50")),
            _cell(a.get("staleness_p90")),
            _cell(a.get("staleness_max")),
        )
        rows.append([
            arm.upper(),
            _cell(a.get("arm_name") or ARM_LABELS.get(arm)),
            _cell(a.get("max_staleness")),
            _cell(a.get("window_ms")),
            _cell(a.get("finished")),
            _cell(a.get("accepted")),
            _cell(a.get("discarded")),
            _fmt(a.get("samples_per_s"), 4),
            _cell(a.get("busy_ms")),
            _fmt(a.get("utilization"), 4),
            st,
            _cell(counts.get("version_publish")),
            _cell(counts.get("lease_grant")),
        ])
    lines.append(_md_table(
        [
            "arm",
            "setup",
            "max_staleness",
            "window_ms",
            "finished",
            "accepted",
            "discarded",
            "samples_per_s",
            "busy_ms",
            "learner_utilization",
            "staleness mean/p50/p90/max",
            "versions",
            "leases",
        ],
        rows,
    ))

    lines.extend(["", "### 3.2 staleness 直方图（consumed 样本，按 lag）", ""])
    lags = obs.get("hist_lags") or []
    if lags:
        rows = []
        for lag in lags:
            row = [str(lag)]
            for arm in ARM_ORDER:
                a = arms.get(arm)
                if not a:
                    row.append("skipped")
                else:
                    row.append(str(int((a.get("histogram") or {}).get(str(lag), 0))))
            rows.append(row)
        lines.append(_md_table(["lag", "A", "B", "C"], rows))
        lines.append("")
        lines.append("- 丢弃样本不计入；A 为同卡串行（mode=co_located_serial，事件流由重放构造），staleness 恒 0。")
    else:
        lines.append("- skipped（histogram 为空）")

    lines.extend(["", "### 3.3 丢弃（sample_discard_stale）", ""])
    rows = []
    for arm in ARM_ORDER:
        a = arms.get(arm)
        if not a:
            rows.append([arm.upper(), "skipped", "skipped"])
            continue
        dhist = a.get("discarded_histogram") or {}
        hist_cell = ", ".join(
            "lag %s × %s" % (k, v) for k, v in sorted(dhist.items(), key=lambda kv: int(kv[0]))
        ) or "（无）"
        rows.append([arm.upper(), _cell(a.get("discarded_count")), _cell(hist_cell)])
    lines.append(_md_table(["arm", "discarded_count", "discarded_histogram"], rows))

    lines.extend(["", "### 3.4 派生观察（由 raw 现算，不写死）", ""])
    ranked = obs.get("sps_rank") or []
    if ranked:
        detail = ", ".join("%s %s" % (k.upper(), _fmt(arms[k].get("samples_per_s"), 4)) for k in ranked)
        ratio_bits = []
        for label, key in (
            ("a/b", "sps_ratio_a_over_b"),
            ("a/c", "sps_ratio_a_over_c"),
            ("b/c", "sps_ratio_b_over_c"),
            ("c/b", "sps_ratio_c_over_b"),
        ):
            v = obs.get(key)
            if v is not None:
                ratio_bits.append("%s=%s" % (label, _fmt(v, 2)))
        lines.append("- samples_per_s 排序：%s；比值 %s。" % (detail, "、".join(ratio_bits) or "-"))
    urank = obs.get("util_rank") or []
    if urank:
        udetail = ", ".join("%s %s" % (k.upper(), _fmt(arms[k].get("utilization"), 4)) for k in urank)
        lines.append(
            "- learner 利用率排序：%s；A 的 busy_ms 仅计 learner update（串行），B/C 的 busy_ms 含 ssh 往返与 adapter base64 传输（见 §5）。"
            % udetail
        )
    rc_bits = []
    for arm in ARM_ORDER:
        a = arms.get(arm)
        if not a:
            continue
        rc = a.get("remote_calls")
        if isinstance(rc, dict):
            workers = rc.get("rollout_by_worker") or {}
            wparts = []
            for wid, w in workers.items():
                if not isinstance(w, dict):
                    continue
                wparts.append(
                    "%s %s calls / %s samples (mean %s ms, %s/%s)"
                    % (
                        wid,
                        w.get("calls"),
                        w.get("samples"),
                        _fmt(w.get("elapsed_ms_mean"), 2),
                        w.get("backend"),
                        w.get("runtime"),
                    )
                )
            rc_bits.append(
                "%s rollout { %s }；learner calls=%s train_ms_mean=%s elapsed_ms_mean=%s"
                % (
                    arm.upper(),
                    "; ".join(wparts) or "-",
                    rc.get("n_learner_calls"),
                    _fmt(rc.get("learner_train_ms_mean"), 2),
                    _fmt(rc.get("learner_elapsed_ms_mean"), 2),
                )
            )
    if rc_bits:
        lines.append("- 远程调用（`meta.remote_calls`）：%s。" % "；".join(rc_bits))
    st_bits = []
    for arm in have:
        a = arms[arm]
        hist = a.get("histogram") or {}
        hist_txt = ", ".join(
            "lag %s: %s" % (k, v) for k, v in sorted(hist.items(), key=lambda kv: int(kv[0]))
        ) or "-"
        st_bits.append(
            "%s { %s }（mean %s，max %s，%s 条丢弃）"
            % (
                arm.upper(),
                hist_txt,
                _fmt(a.get("staleness_mean"), 4),
                _cell(a.get("staleness_max")),
                _cell(a.get("discarded")),
            )
        )
    lines.append("- staleness 分布：%s。" % "；".join(st_bits))
    ev_bits = []
    for arm in have:
        a = arms[arm]
        ev_bits.append(
            "%s %s→%s (Δ %s)"
            % (
                arm.upper(),
                _fmt(a.get("eval_initial"), 6),
                _fmt(a.get("eval_final"), 6),
                _fmt_signed(a.get("eval_delta")),
            )
        )
    eq_bits = []
    if obs.get("eval_initial_all_equal") is not None:
        eq_bits.append("initial 全等=%s" % ("true" if obs["eval_initial_all_equal"] else "false"))
    if obs.get("eval_final_all_equal") is not None:
        eq_bits.append("final 全等=%s" % ("true" if obs["eval_final_all_equal"] else "false"))
    lines.append(
        "- eval initial→final：%s%s。"
        % ("；".join(ev_bits), ("；" + "，".join(eq_bits)) if eq_bits else "")
    )
    acc_bits = []
    for arm in have:
        a = arms[arm]
        acc_bits.append(
            "%s accepted %s + discarded %s == finished %s（%s）"
            % (
                arm.upper(),
                _cell(a.get("accepted")),
                _cell(a.get("discarded")),
                _cell(a.get("finished")),
                "成立" if a.get("accepted_consistent") else "不成立",
            )
        )
    lines.append("- 样本守恒：%s。" % "；".join(acc_bits))
    ev_cons = []
    for arm in have:
        a = arms[arm]
        if a.get("events_consistent") is None:
            ev_cons.append("%s events 未核对" % arm.upper())
        else:
            ev_cons.append(
                "%s %s（%s 条事件）"
                % (
                    arm.upper(),
                    "一致" if a["events_consistent"] else "不一致",
                    a.get("events_n") if a.get("events_n") is not None else "?",
                )
            )
    lines.append("- 事件流重放：%s。" % "；".join(ev_cons))
    return "\n".join(lines)


def _render_section4(raw: Dict[str, Any], derived: Dict[str, Any]) -> str:
    arms = derived.get("arms") or {}
    have = [arm for arm in ARM_ORDER if arms.get(arm)]
    lines = ["## 4. reward–steps 曲线（initial vs final eval reward、train mean）", ""]
    if not have:
        return "\n".join(lines + [_skipped_arms_note()])
    lines.append(
        "- 口径：train 每步 64 条（16 prompt × group_size 4），train mean 为步内样本 reward 均值；"
        "每 4 步在固定 32 题 eval 集上评（eval_n=32，±1 题 = 0.03125 reward）；task=`%s`。"
        % (arms[have[0]].get("task_variant") or "-")
    )

    lines.extend(["", "### 4.1 eval reward（initial vs final，每 4 步）", ""])
    eval_steps_set = set()
    for arm in have:
        for x in arms[arm].get("eval") or []:
            if isinstance(x, dict) and x.get("step") is not None:
                eval_steps_set.add(int(x.get("step")))
    eval_steps = sorted(eval_steps_set)
    if eval_steps:
        by_arm = {}
        for arm in have:
            by_arm[arm] = {
                int(x.get("step")): x
                for x in (arms[arm].get("eval") or [])
                if isinstance(x, dict) and x.get("step") is not None
            }
        rows = []
        for step in eval_steps:
            row = [str(step)]
            for arm in ARM_ORDER:
                if not arms.get(arm):
                    row.append("skipped")
                    continue
                item = by_arm.get(arm, {}).get(step)
                if not item:
                    row.append("-")
                    continue
                val = _fmt(item.get("eval_reward"), 6)
                if item.get("eval_passed") is not None and item.get("eval_n") is not None:
                    val += " (%s/%s)" % (item.get("eval_passed"), item.get("eval_n"))
                row.append(val)
            rows.append(row)
        lines.append(_md_table(["step", "A eval", "B eval", "C eval"], rows))
        lines.append("")
        for arm in have:
            a = arms[arm]
            lines.append(
                "- %s：initial=%s（step %s）→ final=%s（step %s），Δ %s。"
                % (
                    arm.upper(),
                    _fmt(a.get("eval_initial"), 6),
                    _cell(a.get("eval_initial_step")),
                    _fmt(a.get("eval_final"), 6),
                    _cell(a.get("eval_final_step")),
                    _fmt_signed(a.get("eval_delta")),
                )
            )
    else:
        lines.append("- eval：skipped（raw reward.eval 为空）")

    lines.extend(["", "### 4.2 train reward mean 与 eval 逐步表", ""])
    max_len = max(len(arms[arm].get("train_curve") or []) for arm in have)
    if max_len:
        rows = []
        for idx in range(max_len):
            row = [str(idx + 1)]
            for arm in ARM_ORDER:
                a = arms.get(arm)
                if not a:
                    row.extend(["skipped", "skipped"])
                    continue
                curve = a.get("train_curve") or []
                point = curve[idx] if idx < len(curve) else None
                if not isinstance(point, dict):
                    row.extend(["-", "-"])
                    continue
                row.append(_fmt(point.get("train_reward_mean"), 6))
                row.append(_fmt(point.get("eval_reward"), 6) if point.get("eval_reward") is not None else "-")
            rows.append(row)
        lines.append(_md_table(
            ["step", "A train", "A eval", "B train", "B eval", "C train", "C eval"],
            rows,
        ))
        lines.append("")
        tf_bits = []
        for arm in have:
            a = arms[arm]
            tf_bits.append("%s %s→%s" % (arm.upper(), _fmt(a.get("train_first"), 6), _fmt(a.get("train_last"), 6)))
        lines.append("- train mean（first→last）：%s。" % "；".join(tf_bits))
    else:
        lines.append("- train curve：skipped（raw reward.curve 为空）")
    return "\n".join(lines)


def _render_section5(raw: Dict[str, Any], derived: Dict[str, Any]) -> str:
    arms = derived.get("arms") or {}
    have = [arm for arm in ARM_ORDER if arms.get(arm)]
    first = arms[have[0]] if have else {}
    model = first.get("model") or "Qwen2-0.5B"
    lines = ["## 5. 诚实边界", ""]
    lines.append(
        "- 规模与显著性：单 seed（seed=%s）、单模型 %s、%s 步、samples_per_step=%s、一个 learner GPU；n=1 无重复、无置信区间、无统计显著性；eval_n=32，±1 题即 ±0.03125 reward。"
        % (
            first.get("seed") if first.get("seed") is not None else 7,
            model,
            ((first.get("hparams") or {}).get("steps")) if first else 16,
            ((first.get("hparams") or {}).get("samples_per_step")) if first else 64,
        )
    )
    lines.append(
        "- 不宣称 RL 算法创新：learner 为手写 torch LoRA（`rl-lora-v0`，r=8 / alpha=16，targets q/k/v/o，无 peft）"
        "+ GRPO-lite 组内归一化优势；不含 PPO/DPO 或既有 RL 框架的对照实验。"
    )
    lines.append(
        "- 三臂同时变动多个因素（同卡串行 vs 跨机同后端 vs 跨机+跨后端），samples_per_s / 利用率 / staleness "
        "只作描述性并列、不作因果结论；网络（Tailscale）与机器负载波动在 n=1 下无法分离。"
    )
    rc_detail = []
    for arm in ARM_ORDER:
        a = arms.get(arm)
        rc = a.get("remote_calls") if a else None
        if isinstance(rc, dict):
            rc_detail.append(
                "%s learner_elapsed_ms_mean=%s vs learner_train_ms_mean=%s"
                % (
                    arm.upper(),
                    _fmt(rc.get("learner_elapsed_ms_mean"), 2),
                    _fmt(rc.get("learner_train_ms_mean"), 2),
                )
            )
    if rc_detail:
        lines.append(
            "- 口径差异：A 的 busy_ms 仅计 learner update（co-located 串行，事件流由重放构造，staleness 恒 0）；"
            "B/C 的 busy_ms = learner_step_start→learner_step_finish，含 ssh 往返与 adapter base64 传输（remote_calls：%s）。"
            % "；".join(rc_detail)
        )
    else:
        lines.append(
            "- 口径差异：A 的 busy_ms 仅计 learner update（co-located 串行）；"
            "B/C 的 busy_ms = learner_step_start→learner_step_finish，含 ssh 往返与 adapter base64 传输。"
        )
    lines.append(
        "- 模型规模：Qwen2.5-1.5B-Instruct 在全部主机 not_available（audit `model_1_5b`），M3.2 的 1.5B LoRA 未覆盖；本轮全部 0.5B。"
    )
    lines.append(
        "- 数据面：rollout 不走 HCP 数据面/ring，adapter 以 base64 经 ssh 在主机间传输；零 Rust 改动。"
        "pearl（HIP/ROCm）已恢复为候选但未用于本轮三臂；laptop 无 peft，rollout adapter 以手写 LoRA 注入（语义不变，原样见 meta.degrade_notes）。"
    )
    c = arms.get("c")
    if c:
        if int(c.get("discarded_count") or 0) > 0:
            dhist = c.get("discarded_histogram") or {}
            hist_txt = ", ".join(
                "lag %s × %s" % (k, v) for k, v in sorted(dhist.items(), key=lambda kv: int(kv[0]))
            )
            pct = None
            try:
                if c.get("finished"):
                    pct = 100.0 * float(c.get("discarded_count")) / float(c.get("finished"))
            except (TypeError, ValueError, ZeroDivisionError):
                pct = None
            lines.append(
                "- Arm C 丢弃归因：当前 raw 中 C 丢弃 %s 条（%s%s），来自较慢 rollout lane 旧版本租约的样本"
                "在按完成顺序入池的 FIFO 队列中排在较新版本样本之后（S7-3 事件流分析），超过 max_staleness=%s 被滤除；未放宽阈值。"
                % (
                    _cell(c.get("discarded_count")),
                    hist_txt or "-",
                    ("，占 finished 的 %.2f%%" % pct) if pct is not None else "",
                    _cell(c.get("max_staleness")),
                )
            )
        if c.get("short_steps"):
            bits = ", ".join(
                "step %s n_samples %s" % (x.get("step"), x.get("n_samples"))
                for x in c["short_steps"]
                if isinstance(x, dict)
            )
            lines.append("- Arm C short steps：%s（lag>max_staleness 丢弃后余下样本不足每步 64 条）。" % bits)
        if c.get("backlog_limit_samples") is not None:
            lines.append(
                "- Arm C 过程记录：首跑无背压时 rollout 产出远超 learner、约半数样本因 lag > max_staleness 被丢弃"
                "（S7-3 开发期记录，raw 未保留）；引入背压 `backlog_limit_samples=%s`（见 C meta.hparams 与 honesty_notes）"
                "后重跑得到当前 raw，丢弃降至 %s。"
                % (c.get("backlog_limit_samples"), _cell(c.get("discarded_count")))
            )
    b = arms.get("b")
    if b and b.get("backlog_limit_samples") is None:
        lines.append(
            "- Arm B 为单 rollout lane，在背压补丁前完成（meta.hparams 无 backlog_limit_samples、honesty_notes 无背压条目），本轮丢弃 %s。"
            % _cell(b.get("discarded"))
        )
    lines.append(
        "- raw/ 被 `.gitignore`（`reports/**/raw/`）忽略；本报告全部数值由 `PHASE=analyze` 从 raw 现算（sha256 见头部），"
        "缺失 raw 的节写 skipped、不伪造数值。"
    )
    lines.append("- raw 记录的降级与诚实注记（meta.degrade_notes / meta.honesty_notes，逐臂原样）：")
    if not have:
        lines.append("  - skipped（无 arm raw）")
    for arm in ARM_ORDER:
        a = arms.get(arm)
        if not a:
            continue
        dn = a.get("degrade_notes") or []
        hn = a.get("honesty_notes") or []
        lines.append(
            "  - arm %s degrade_notes（%d）：%s" % (arm.upper(), len(dn), "; ".join(dn) if dn else "（无）")
        )
        for note in hn:
            lines.append("  - arm %s honesty_notes：%s" % (arm.upper(), note))
    return "\n".join(lines)


def _render_section6(repo_root: str) -> str:
    lines = [
        "## 6. 复现命令",
        "",
        "```bash",
        "cd %s" % repo_root,
        "bash -n scripts/run_e6_rl_scheduling.sh",
        "python3 -m py_compile rl/*.py rl/tests/*.py",
        "python3 -m unittest discover -s rl/tests -p 'test_*.py'",
        "python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'",
        "python3 -m unittest discover -s sim/tests -p 'test_*.py'",
        "",
        "# 1) 环境与后端审计（FR-701）-> raw/rl_backend_audit.json",
        "PHASE=audit bash scripts/run_e6_rl_scheduling.sh",
        "# 2) 三组对照实跑（FR-703）-> raw/rl_e6_{a,b,c}.json + raw/rl_{a,b,c}_events.jsonl",
        "PHASE=e6 bash scripts/run_e6_rl_scheduling.sh",
        "# 3) 报告生成（FR-704，复用已有 raw）",
        "SKIP_AUDIT=1 SKIP_E6=1 PHASE=analyze bash scripts/run_e6_rl_scheduling.sh",
        "# 或整链：PHASE=all bash scripts/run_e6_rl_scheduling.sh  （audit -> e6 -> analyze；SKIP_AUDIT=1 / SKIP_E6=1 复用已有 raw）",
        "# 产物：reports/007-rl-scheduling/{summary.md,cmd.txt}；raw sha256 见本报告头部",
        "```",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Render entry points
# ---------------------------------------------------------------------------


def render_summary(
    repo_root: str,
    raw: Optional[Dict[str, Any]] = None,
    derived: Optional[Dict[str, Any]] = None,
    generated_at: Optional[str] = None,
    commit: Optional[str] = None,
) -> str:
    """Render the six-section ``summary.md`` text (deterministic given inputs)."""
    repo_root = os.path.abspath(repo_root or ".")
    if raw is None:
        raw = load_raw(repo_root)
    if derived is None:
        derived = derive(raw)
    if generated_at is None:
        generated_at = _utc_now()
    if commit is None:
        commit = _git_commit(repo_root)
    parts = [
        _render_header(raw, generated_at, commit),
        _render_section1(raw),
        _render_section2(raw, derived),
        _render_section3(raw, derived),
        _render_section4(raw, derived),
        _render_section5(raw, derived),
        _render_section6(repo_root),
    ]
    return "\n\n".join(parts) + "\n"


def render_cmd(
    repo_root: str,
    raw: Optional[Dict[str, Any]] = None,
    derived: Optional[Dict[str, Any]] = None,
    generated_at: Optional[str] = None,
    commit: Optional[str] = None,
) -> str:
    """Render ``cmd.txt`` (repro commands + current key results)."""
    repo_root = os.path.abspath(repo_root or ".")
    if raw is None:
        raw = load_raw(repo_root)
    if derived is None:
        derived = derive(raw)
    if generated_at is None:
        generated_at = _utc_now()
    if commit is None:
        commit = _git_commit(repo_root)
    arms = derived.get("arms") or {}
    lines = [
        "# 007 rl-scheduling / S7-4 — E6 RL 调度三组对照 复跑命令（FR-701..FR-704）",
        "# 运行时间: %s（脚本 PHASE=analyze）" % generated_at,
        "# 代码基线: %s（零 Rust 改动：仅 rl/、scripts/、docs/、reports/；rust/ 未修改）" % commit,
        "# 原始产物写入 reports/007-rl-scheduling/raw/ (已由 .gitignore 的 reports/**/raw/ 忽略)。",
        "# 全部数值为三设备真实运行实测（data_source=%s；小规模单 seed：0.5B、16 步、1 learner GPU）。"
        % DATA_SOURCE,
        "",
        "## 0. 输入（只读本地 raw，不触网）",
        "#   audit <- 4 主机 ssh/本地探针 + base-task 可学习性 probe（缺失 -> skipped）",
        "#   a/b/c <- raw/rl_e6_{a,b,c}.json (rl-run-v0) + raw/rl_{a,b,c}_events.jsonl (rl-event-v0)（缺失 -> skipped）",
        "",
        "## 1. 静态检查",
        "cd %s" % repo_root,
        "bash -n scripts/run_e6_rl_scheduling.sh",
        "python3 -m py_compile rl/*.py rl/tests/*.py",
        "python3 -m unittest discover -s rl/tests -p 'test_*.py'",
        "python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'",
        "python3 -m unittest discover -s sim/tests -p 'test_*.py'",
        "",
        "## 2. 分阶段",
        "PHASE=audit bash scripts/run_e6_rl_scheduling.sh   # -> raw/rl_backend_audit.json",
        "PHASE=e6 bash scripts/run_e6_rl_scheduling.sh      # -> raw/rl_e6_{a,b,c}.json + raw/rl_{a,b,c}_events.jsonl",
        "PHASE=analyze bash scripts/run_e6_rl_scheduling.sh # -> reports/007-rl-scheduling/{summary.md,cmd.txt}",
        "",
        "## 3. 报告生成（FR-704，复用已有 raw）",
        "SKIP_AUDIT=1 SKIP_E6=1 PHASE=analyze bash scripts/run_e6_rl_scheduling.sh",
        "# 或整链：PHASE=all bash scripts/run_e6_rl_scheduling.sh  （audit -> e6 -> analyze；SKIP_AUDIT=1 / SKIP_E6=1 复用已有 raw）",
        "# 产物：reports/007-rl-scheduling/{summary.md,cmd.txt}",
        "",
        "## 4. 本次关键结果（摘要，详见 summary.md）",
    ]
    audit = raw.get("audit")
    if isinstance(audit, dict):
        s = audit.get("summary") or {}
        lr_s = s.get("learnability") or {}
        restored = s.get("hosts_restored") or []
        blocked = s.get("hosts_blocked") or {}
        arms_s = s.get("arms") or {}
        lines.append(
            "#   audit: schema=%s hosts=%s restored=%d blocked=%d variant=%s pass_rate=%s signal=%s arms %s"
            % (
                audit.get("schema"),
                s.get("hosts_total"),
                len(restored),
                len(blocked),
                lr_s.get("chosen_variant") or "-",
                _fmt(lr_s.get("chosen_pass_rate"), 6),
                _fmt(lr_s.get("signal")),
                " ".join("%s=%s" % (k, v) for k, v in arms_s.items()) or "-",
            )
        )
    else:
        lines.append("#   audit: skipped（raw/rl_backend_audit.json 未找到）")
    for arm in ARM_ORDER:
        a = arms.get(arm)
        if not a:
            lines.append("#   arm %s: skipped（raw/rl_e6_%s.json 未找到）" % (arm, arm))
            continue
        lines.append(
            "#   arm %s: window_ms=%s steps=%s accepted=%s discarded=%s staleness max=%s mean=%s samples_per_s=%s util=%s eval %s->%s"
            % (
                arm,
                _cell(a.get("window_ms")),
                _cell(a.get("steps")),
                _cell(a.get("accepted")),
                _cell(a.get("discarded")),
                _cell(a.get("staleness_max")),
                _fmt(a.get("staleness_mean"), 4),
                _fmt(a.get("samples_per_s"), 4),
                _fmt(a.get("utilization"), 4),
                _fmt(a.get("eval_initial"), 6),
                _fmt(a.get("eval_final"), 6),
            )
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Write summary.md + cmd.txt
# ---------------------------------------------------------------------------


def _write_text(path: str, text: str) -> str:
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text.rstrip("\n") + "\n")
    return path


def write_report(
    repo_root: str,
    out_dir: Optional[str] = None,
    raw: Optional[Dict[str, Any]] = None,
    derived: Optional[Dict[str, Any]] = None,
    generated_at: Optional[str] = None,
    commit: Optional[str] = None,
) -> Dict[str, Any]:
    """Write ``summary.md`` + ``cmd.txt`` under ``out_dir`` (default report dir)."""
    repo_root = os.path.abspath(repo_root)
    if raw is None:
        raw = load_raw(repo_root)
    if derived is None:
        derived = derive(raw)
    if generated_at is None:
        generated_at = _utc_now()
    if commit is None:
        commit = _git_commit(repo_root)
    if out_dir is None:
        out_dir = os.path.join(repo_root, REPORT_DIR_REL)
    summary_text = render_summary(
        repo_root,
        raw=raw,
        derived=derived,
        generated_at=generated_at,
        commit=commit,
    )
    cmd_text = render_cmd(
        repo_root,
        raw=raw,
        derived=derived,
        generated_at=generated_at,
        commit=commit,
    )
    summary_path = _write_text(os.path.join(out_dir, "summary.md"), summary_text)
    cmd_path = _write_text(os.path.join(out_dir, "cmd.txt"), cmd_text)
    return {
        "summary": summary_path,
        "cmd": cmd_path,
        "present": dict(raw.get("present") or {}),
        "sha256": dict(raw.get("sha256") or {}),
    }
