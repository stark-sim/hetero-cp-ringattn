"""Render reports/015-round2/{summary.md,cmd.txt} from raw records.

Follows the sim.report convention: missing raw inputs render as ``skipped``
and never fail the run; every number printed here traces to a JSON file under
``reports/015-round2/raw/`` (gitignored) recorded in cmd.txt.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

REPORT_DIR_REL = "reports/015-round2"

_RAW_FILES = {
    "sweep": ("joint_sweep_v1.json", "sweep"),
    "flexible": ("joint_sweep_v1.json", "flexible"),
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
            cell["cell"], ", ".join(cell["best_by_sum_finish"]) or "无全量完成策略",
            _fmt((by.get("fcfs-firstfit") or {}).get("sum_finish_ms")),
            _fmt(offline_obj),
            _fmt(l1.get("sum_finish_ms")),
            (l1.get("summary") or {}).get("ring_admitted", 0),
        ))
    lines.append("")
    lines.append("† 离线目标仅适用于全部完成的单域独占方案。协同、拒绝或未完成时不报损失。")
    lines.append("仅在完成同一批任务的策略中按完成时刻总和列出所有并列者。")
    lines.append("每次只改到达轨迹或批量数，逐对比较完成时刻之和，排除平局。"
                 "严格换序的策略对与场景组合共 %d 项，详见 raw 中 ranking_flips。" %
                 len(sweep["ranking_flips"]))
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
    lines = ["## V2 误差归因", ""]
    if replay_run is None:
        lines.append("(skipped: raw/joint_replay_l1-joint_forward.json missing)")
    else:
        feas = replay_run["attribution"]["feasibility"]
        lines.append(
            "- 可行性错误（仿真内）：静态拒绝 %d（其中协同本可承接 %d）；"
            "延后决策次数 %d；预测可行但回放缺失实现 %d。"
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
        lines.append("E2/013 真机测量回放（按实验组拟合，仅统计留出样本）：")
        lines.append("")
        lines.append("| arm | 状态 | 样本 | prefill 偏差均值 (ms) | 相对误差范围 |")
        lines.append("|---|---|---|---|---|")
        for arm, entry in sorted(e2["arms"].items()):
            if entry["status"] != "replayed":
                lines.append("| %s | blocked: %s | - | - | - |" % (
                    arm, entry.get("reason", "unknown")))
                continue
            rels = [r["rel_err"] for r in entry["requests"] if r["split"] == "validation" and r.get("rel_err") is not None]
            rng = ("%s–%s" % (_fmt(min(rels)), _fmt(max(rels)))) if rels else "n/a"
            lines.append("| %s | replayed (%s) | %d | %s | %s |" % (
                arm, entry["device"], entry["n_validation"],
                _fmt(entry["prefill_bias_ms"]), rng,
            ))
        lines.append("")
        for w in e2.get("warnings") or []:
            lines.append("- 注意：%s" % w)
        lines.append("")
    return lines


def _v3_section(v3: Optional[Dict[str, Any]]) -> List[str]:
    if v3 is None:
        return ["## V3 真机对照", "", "(skipped: raw/joint_v3_status.json missing)", ""]
    lines = ["## V3 真机对照（条件执行）", ""]
    if v3.get("runs"):
        lines.extend([
            "%s · %s · torch %s · transformers %s" % (
                v3["model"], v3["dtype"], v3["torch"], v3["transformers"]),
            "",
            "单机常驻 CPU 与 MPS 共享内存，每个策略运行同一批突发请求一次，"
            "按固定 token 预算贪心解码。首 token 计时到本机读取结果。"
            "预热和执行顺序未交错，时长仅用于验证执行流程。",
            "",
            "| 策略 | 完成 / 提交 | CPU / MPS 派发数 | 批次耗时 ms | 结束占用数 |",
            "|---|---|---|---|---|",
        ])
        outputs = {}
        for run in v3["runs"]:
            finished = [r for r in run["requests"] if r["status"] == "finished"]
            for r in finished:
                outputs.setdefault(r["task_id"], set()).add(tuple(r["output_ids"]))
            lines.append("| %s | %d / %d | %d / %d | %.1f | %d |" % (
                run["policy"], len(finished), len(v3["tasks"]),
                run["assigned"].get("cpu", 0), run["assigned"].get("mps", 0),
                run["wall_ms"], len(run["occupancy_after"])))
        lines += ["", "各组已完成请求中有 %d 个请求的 token 序列出现差异。" %
                  sum(len(values) > 1 for values in outputs.values()), ""]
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
        "# 015 第二轮联合调度评测",
        "",
        "- 工作树基线 %s，报告生成时间 %s" % (meta.get("commit", "unknown"), meta.get("generated_at", "")),
        "- 仿真与回放命令见 cmd.txt。原始记录在本目录 raw/，不入库。",
        "",
        "## 结论边界",
        "",
        "V1 使用合成资源和按分片估计的计算时间，不能证明真实加速。V2 的仿真误差受共享模型假设影响。"
        "小样本 p99 只作描述。缺失记录跳过。",
        "",
        "## V1 负载与决策",
        "",
    ]
    if records.get("sweep"):
        lines.append("主实验参数 %s" % json.dumps(records["sweep"].get("engine_kwargs"), sort_keys=True))
        lines.append("")
    lines += _sweep_section(records.get("sweep"))
    if records.get("flexible"):
        lines += ["## V1 补充场景 scn-flexible-02", "",
                  "批任务可独立放在 A 或 B，交互请求的单域达标选择只有 B。", ""]
        lines += _sweep_section(records["flexible"])
    lines += ["## 原场景 scn-contention-01", ""]
    lines += _ablation_section(records.get("ablations"))
    lines += _replay_section(records.get("replay_run"), records.get("replay_e2"))
    lines += _v3_section(records.get("v3"))
    lines.append("统计口径见 docs/METRICS.md §15 第二轮修订。")
    return "\n".join(lines) + "\n"


def write_summary(repo_root: str,
                  commands: Optional[List[str]] = None) -> Dict[str, str]:
    raw_dir = os.path.join(repo_root, REPORT_DIR_REL, "raw")
    os.makedirs(raw_dir, exist_ok=True)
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
            *(["HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false ~/.venv-vllm-metal/bin/python -B -m experiments.bench.resident"]
              if records.get("v3", {}) and records["v3"].get("runs") else []),
            "python3 -m sim.cli joint-report",
        ]:
            fh.write(cmd + "\n")
    return {"summary": out_md, "cmd": out_cmd}
