# 007 rl-scheduling — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S7-open 规格开启**：`docs/specs/007-rl-scheduling/{spec,plan,tasks}.md` + `docs/specs/README.md` 规格行 + 000 `tasks.md` M3 注记 + 子图 task/decision/evidence（动机剖析六问）。
  - DoD：spec/plan/tasks 落盘且互相一致；README 加 007 active 行；000 M3 注记 007；子图 task 节点（DEPENDS_ON 002）、decision（PART_OF + preference GOVERNS）、evidence（SUPPORTS）；主仓 commit + 子图 graph commit 均 push。
- [x] **S7-1 环境与后端可达性审计（FR-701）**：`scripts/run_e6_rl_scheduling.sh`（`PHASE=audit` 部分）+ `rl/{__init__,audit,remote,task}.py` + `rl/cli.py audit` → `raw/rl_backend_audit.json`（rl-audit-v0）。
  - DoD：`bash -n` OK；`PHASE=audit` exit 0（ssh 不可达/缺包写 `blocked:<reason>` 不崩）；white/laptop/local-mlx/pearl 依赖与模型核对；base 可学习性 pass rate 非 0 非全 1（否则降难度/换题并记录）；A/B/C 落点与降级结论写入 audit。
- [x] **S7-2 调度原语与事件 schema（FR-702）**：`rl/{events,scheduler}.py` + `rl/cli.py` 接入 + `rl/tests/test_events.py`、`rl/tests/test_scheduler.py`。
  - DoD：`py_compile` OK；`unittest discover -s rl/tests` 全绿；`rl-event-v0` 校验器拒绝非法事件；lease 生命周期 / staleness 过滤与丢弃 / 版本发布 / 配额状态机单测覆盖；确定性；零外部依赖。
- [ ] **S7-3 E6 三组对照（FR-703）**：`rl/{learner,rollout,e6}.py`（+ `rl/rollout_mlx.py`/`rl/adapter_convert.py` 若 MPS restored）+ `PHASE=e6` 实跑 A/B/C → `raw/rl_e6_{a,b,c}.json` + `raw/rl_{a,b,c}_events.jsonl` + `rl/tests/test_e6.py`。
  - DoD：三臂 run json + 事件流齐备；A staleness=0；B/C 有 staleness 分布（discard 或如实说明未触发）；samples_per_s / learner 利用率 / reward 曲线可核对；blocked/降级如实写入 meta 与 audit。
- [ ] **S7-4 报告与文档（FR-704）**：`rl/report.py` + `PHASE=analyze` → `reports/007-rl-scheduling/{summary.md（6 节）,cmd.txt}`；`docs/METRICS.md` §13；000 M3.1/M3.2 注记；`rl/tests/test_report.py`。
  - DoD：`SKIP_AUDIT=1 SKIP_E6=1 PHASE=analyze` exit 0；报告 6 节数值与 raw 可核对、相对路径、缺 raw 写 skipped、诚实边界；METRICS §13 写入；unittest（rl + bench ≥166 + sim 168）不回归；零 Rust 改动。
- [ ] **S7-Z 收尾**：000 `tasks.md` M3.1/M3.2 勾选/注记、`plan.md` M3 注记、`docs/specs/README.md`（007 closed）、spec 007 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。（2026-12-25 开启）
  - DoD：007 closed；主仓/子图 commit push；根图 evidence 落盘。

## 汇总（完成后填）

| 任务 | Commit（主仓 / graph） | 验证命令 | 结果 |
|---|---|---|---|
| S7-open | — | — | — |
| S7-1（FR-701） | — | — | — |
| S7-2（FR-702） | — | — | — |
| S7-3（FR-703） | — | — | — |
| S7-4（FR-704） | — | — | — |
| S7-Z | — | — | — |
