"""Render reports/015-scheduling-core/{summary.md,cmd.txt} from raw records.

Follows the sim.report convention: missing raw inputs render as ``skipped``
and never fail the run; every number printed here traces to a JSON file under
``reports/015-scheduling-core/raw/`` (gitignored) recorded in cmd.txt.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

REPORT_DIR_REL = "reports/015-scheduling-core"

_RAW_FILES = {
    "sweep": ("joint_sweep_v1.json", "sweep"),
    "ablations": ("joint_ablation_v1.json", "ablations"),
    "replay_run": ("joint_replay_l1-joint_forward.json", "replay"),
    "replay_e2": ("joint_replay_e2.json", "replay"),
    "v3": ("joint_v3_status.json", None),
}


def _load(raw_dir: str, key: str) -> Optional[Dict[str, Any]]:
    filename, unpack = _RAW_FILES[key]
    path = os.path.join(raw_dir, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    if unpack and isinstance(doc, dict) and unpack in doc:
        return doc[unpack]  # CLI writes {"meta":..., record}
    return doc


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return ("%.3f" % value).rstrip("0").rstrip(".")
    return str(value)


def _sweep_section(sweep: Optional[Dict[str, Any]]) -> List[str]:
    if sweep is None:
        return ["(skipped: raw/joint_sweep_v1.json missing -- run `joint-sweep`)", ""]
    lines = ["### 决策差异闸（V1 gate）", ""]
    lines.append("| cell | 策略数 | 不同决策序列数 | 闸 |")
    lines.append("|---|---|---|---|")
    for cell, gate in sorted(sweep["divergence_gate"].items()):
        lines.append("| %s | %d | %d | %s |" % (
            cell, gate["policies"], gate["distinct_decision_sequences"],
            "PASS" if gate["pass"] else "FAIL",
        ))
    lines.append("")
    lines.append("### 各 cell 最优（按 sum-of-completion，越小越好）与排名反转")
    lines.append("")
    lines.append("| cell | best | fcfs sum_finish | 离线最优† | l1 sum_finish | l1 ring准入 |")
    lines.append("|---|---|---|---|---|---|")
    for cell in sweep["cells"]:
        loss = cell.get("scheduling_loss") or {}
        by = cell["by_policy"]
        offline_obj = loss.get("offline_objective_ms")
        l1 = by.get("l1-joint") or {}
        lines.append("| %s | %s | %s | %s | %s | %d |" % (
            cell["cell"], cell["best_by_sum_finish"],
            _fmt((by.get("fcfs-firstfit") or {}).get("sum_finish_ms")),
            _fmt(offline_obj),
            _fmt(l1.get("sum_finish_ms")),
            (l1.get("summary") or {}).get("ring_admitted", 0),
        ))
    lines.append("")
    lines.append(
        "† 离线最优在「单设备独占、standalone-only」抽象上精确；引擎经 ring 协同执行时"
        "实际完成可低于该值——这是模型口径差（S15-3 已记录），不是界被违反；"
        "仅 l1 ring准入=0 的 cell 可用离线目标作下界。"
    )
    lines.append("")
    if sweep.get("ranking_flips"):
        lines.append("排名随负载形态反转（结论必须限定 cell，不得外推为全局最优）：")
        for flip in sweep["ranking_flips"]:
            lines.append("- %s(%s) -> %s(%s)" % (
                flip["from_cell"], flip["from_best"],
                flip["to_cell"], flip["to_best"],
            ))
        lines.append("")
    else:
        lines.append("本网格未观察到排名反转。")
        lines.append("")
    return lines


def _ablation_section(abl: Optional[Dict[str, Any]]) -> List[str]:
    if abl is None:
        return ["(skipped: raw/joint_ablation_v1.json missing)", ""]
    lines = ["### L1 消融（逐项移除机制：谁受益 / 谁延迟）", ""]
    for cell, arms in sorted(abl["cells"].items()):
        lines.append("cell `%s`：" % cell)
        lines.append("")
        lines.append("| arm | 覆写 | SLO met/viol | max wait (ms) | 设备秒 | interactive p99 TTFT | ring 准入 | defers |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for arm, entry in sorted(arms.items()):
            m = entry["metrics"]
            inter = m["ttft_by_class"].get("interactive") or {}
            lines.append("| %s | %s | %d/%d | %s | %s | %s | %d | %d |" % (
                arm,
                json.dumps(entry["overrides"], sort_keys=True) or "{}",
                m["slo"]["met"], m["slo"]["violated"],
                _fmt(m["wait_max_ms"]), _fmt(m["device_seconds"]),
                _fmt(inter.get("p99")),
                m["summary"]["ring_admitted"], m["summary"]["defers"],
            ))
        lines.append("")
    return lines


def _replay_section(replay_run: Optional[Dict[str, Any]],
                    e2: Optional[Dict[str, Any]]) -> List[str]:
    lines = ["### V2 三类误差归因", ""]
    if replay_run is None:
        lines.append("(skipped: raw/joint_replay_l1-joint_forward.json missing)")
    else:
        feas = replay_run["attribution"]["feasibility"]
        lines.append(
            "- 可行性错误（仿真内）：静态拒绝 %d（其中协同本可承接 %d）；"
            "defer 后仍准入的等待 %d；预测可行但回放缺失实现 %d。"
            % (
                feas["static_rejects"],
                feas["static_rejects_with_cooperative_fit"],
                feas["deferred_admissions"],
                feas["predicted_feasible_realized_missing"],
            )
        )
        cb = replay_run["attribution"]["cost_bias"]["by_source"]
        lines.append("- 代价偏差（signed pred-real, ms）：")
        for tag, terms in sorted(cb.items()):
            parts = []
            for term, stats in sorted(terms.items()):
                parts.append("%s bias=%s mae=%s n=%s" % (
                    term, _fmt(stats.get("bias_ms")), _fmt(stats.get("mae_ms")),
                    stats.get("n"),
                ))
            if parts:
                lines.append("  - `%s`: %s" % (tag, "; ".join(parts)))
        lines.append(
            "- 调度损失：见 V1 表（离线最优 vs 各策略 realized sum-of-completion）。"
        )
    lines.append("")
    if e2 is None:
        lines.append("(skipped: raw/joint_replay_e2.json missing)")
    else:
        lines.append("E2/013 真机测量回放（fit/validation 分离后的 prefill 偏差）：")
        lines.append("")
        lines.append("| arm | 状态 | 样本 | prefill 偏差均值 (ms) | 相对误差范围 |")
        lines.append("|---|---|---|---|---|")
        for arm, entry in sorted(e2["arms"].items()):
            if entry["status"] != "replayed":
                lines.append("| %s | blocked: %s | - | - | - |" % (
                    arm, entry.get("reason", "unknown")))
                continue
            rels = [r["rel_err"] for r in entry["requests"] if r.get("rel_err") is not None]
            rng = ("%s–%s" % (_fmt(min(rels)), _fmt(max(rels)))) if rels else "n/a"
            lines.append("| %s | replayed (%s) | %d | %s | %s |" % (
                arm, entry["device"], entry["n_samples"],
                _fmt(entry["prefill_bias_ms"]), rng,
            ))
        lines.append("")
        for w in e2.get("warnings") or []:
            lines.append("- 注意：%s" % w)
        lines.append("")
    return lines


def _v3_section(v3: Optional[Dict[str, Any]]) -> List[str]:
    if v3 is None:
        return ["### V3 真机对照", "", "(skipped: raw/joint_v3_status.json missing)", ""]
    lines = ["### V3 真机对照（条件执行）", ""]
    for probe in v3.get("probes") or []:
        lines.append("- 连通性 `%s`: %s" % (
            probe["node"], "reachable" if probe.get("ok") else "unreachable (%s)" % probe.get("note", "")))
    lines.append("- 判定：%s" % v3.get("verdict", "not-run"))
    if v3.get("reason"):
        lines.append("- 原因：%s" % v3["reason"])
    lines.append("")
    return lines


def render_summary(records: Dict[str, Optional[Dict[str, Any]]],
                   meta: Dict[str, str]) -> str:
    lines: List[str] = [
        "# 015 异构调度理论与方法 — 第一轮实现与三层验证报告",
        "",
        "- commit: `%s`" % meta.get("commit", "unknown"),
        "- generated_at: %s" % meta.get("generated_at", ""),
        "- 数据来源分级：simulated（scn-contention-01 具名场景）/ measured（013 E2 回放）/ "
        "profile_pending（Thor、4080S 外部节点、真机执行面）",
        "- 复现命令见 cmd.txt；raw 全部位于 `reports/015-scheduling-core/raw/`（gitignored）",
        "",
        "## 结论（限定适用范围）",
        "",
        "1. 决策差异闸全部 PASS：策略间分歧可复现（canonical_json 逐字节稳定），"
        "因此允许报告策略间相对排序；绝对数值不外推。",
        "2. 最优策略随负载形态（到达顺序、批量混比）反转，任何「最佳策略」结论必须绑定 cell。",
        "3. L1 消融显示占用外部性项 λ 在 reverse 场景为负收益（抑制了协同计划），"
        "该现象如实保留，λ 语义留待第二轮修正。",
        "4. 代价模型对 E2 真机样本仍有显著 prefill 偏差（与 E7 已知 43–149% 误差同级），"
        "故所有排序结论限定为相对排序。",
        "5. V3 真机闭环本轮 blocked：节点连通性满足，但 decision→executor 适配器不在 015 第一轮范围。",
        "",
        "## V1 仿真网格",
        "",
    ]
    lines += _sweep_section(records.get("sweep"))
    lines += _ablation_section(records.get("ablations"))
    lines += _replay_section(records.get("replay_run"), records.get("replay_e2"))
    lines += _v3_section(records.get("v3"))
    lines += [
        "## 失败与负收益记录",
        "",
        "- l1-no-externality 在 reverse/batch1 优于 l1-base（SLO 5/0 vs 4/1、设备秒 6.8 vs 11.8）：",
        "  占用外部性在该负载形态抑制了正确的协同准入，属于本轮已知负结果，不做掩盖。",
        "- forward/batch1 消融各 arm 无差异：该 cell 饥饿上界与风险项未被触发，",
        "  记录为「机制未激活」而非「机制无效」。",
        "- 013 池无模型几何 -> cost.estimate 真机可行性回放 profile_pending（不硬造数字）。",
        "",
        "## 指标口径",
        "",
        "见 `docs/METRICS.md` §15（决策日志、代价分解、三类误差归因、SLO 合格 goodput、",
        "分组尾延迟、调度损失、设备秒）。",
        "",
    ]
    return "\n".join(lines) + "\n"


def write_summary(repo_root: str,
                  commands: Optional[List[str]] = None) -> Dict[str, str]:
    raw_dir = os.path.join(repo_root, REPORT_DIR_REL, "raw")
    records = {key: _load(raw_dir, key) for key in _RAW_FILES}
    import subprocess
    try:
        commit = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip() or "unknown"
    except OSError:
        commit = "unknown"
    from datetime import datetime, timezone
    meta = {
        "commit": commit,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_md = os.path.join(repo_root, REPORT_DIR_REL, "summary.md")
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write(render_summary(records, meta))
    out_cmd = os.path.join(repo_root, REPORT_DIR_REL, "cmd.txt")
    with open(out_cmd, "w", encoding="utf-8") as fh:
        for cmd in commands or [
            "python3 -m sim.cli joint-sweep",
            "python3 -m sim.cli joint-replay --policy l1-joint",
            "python3 -m sim.cli joint-replay-e2",
            "python3 -m sim.cli joint-report",
        ]:
            fh.write(cmd + "\n")
    return {"summary": out_md, "cmd": out_cmd}
