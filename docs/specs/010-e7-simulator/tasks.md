# 010 e7-simulator — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S10-open 规格开启**：`docs/specs/010-e7-simulator/{spec,plan,tasks}.md` + `docs/specs/README.md` 规格行 + 000 `tasks.md` M2.5 注记 + 子图 task/decision/evidence（动机剖析六问）。
  - DoD：spec/plan/tasks 落盘且互相一致；README 加 010 active 行；000 M2.5 注记 010；子图 task 节点（DEPENDS_ON 005/006/008/009）、decision（PART_OF + preference GOVERNS）、evidence（SUPPORTS）；主仓 commit + 子图 graph commit 均 push。
- [x] **S10-1 校准模块（FR-1001）**：`sim/__init__.py`、`sim/calibrate.py`、`sim/cli.py calibrate`、`scripts/run_e7_simulator.sh`（`PHASE=calibrate` 部分）→ `raw/sim_calibration.json`（e7-calibration-v0）+ `sim/tests/test_calibrate.py`。
  - DoD：`bash -n` OK；`PHASE=calibrate` exit 0；3 个 profile（mac-mps / laptop-4060 / white-4090）拟合（含 n、残差、fit 类型）、ring 参数（bw 145.438、wire 3584、layers 24、compute median）、capacity（12288 B/token、reserve 1536）、sources + sha256、skipped 逻辑；缺 raw 时 exit 0 不崩；单测全绿。
- [x] **S10-2 离散事件引擎与策略（FR-1002）**：`sim/config.py`、`sim/model.py`、`sim/policy.py`、`sim/engine.py`、`sim/cli.py run` + `sim/tests/test_engine.py`。
  - DoD：trace → `bench-event-v1` events（validate_event 通过）+ `aggregate` 报表；cp1 / ring / adaptive 三 dispatch 与 fcfs / capacity-greedy / slo-aware 三策略语义与 policy.rs 同构；容量 reject（capacity_exceeded）、slots 配额、ring chunk capacity-aware；确定性（同输入逐字节一致）；单测覆盖（策略排序、ring 时间公式、容量拒绝、slot 阻塞）。
- [x] **S10-3 2 节点验证误差（FR-1003）**：`sim/validate.py`、`sim/cli.py validate`、`scripts/run_e7_simulator.sh`（`PHASE=validate`）→ `raw/sim_validation.json`（e7-validation-v0）+ `sim/tests/test_validate.py`。
  - DoD：`PHASE=validate` exit 0；3 臂（ring/cp1/adaptive）sim vs 005 measured 字段误差（abs/rel）+ per-request TTFT/TPOT；009 single 自洽验证；trace sha 校验（61c6a6cc）；误差如实（不调参）；缺 raw 写 skipped。
- [ ] **S10-4 策略空间 sweep（FR-1004）**：`sim/sweep.py`、`sim/cli.py sweep`、`scripts/run_e7_simulator.sh`（`PHASE=sweep`）→ `raw/sim_sweep.json`（e7-sweep-v0）+ `sim/tests/test_sweep.py`。
  - DoD：`PHASE=sweep` exit 0；5 维度（workers/hetero/bandwidth/long_ratio/quota）× 3 dispatch 臂 + policy 表（3 policy × 2 dispatch）；每点 metrics 子集完整（goodput/TTFT p50/p99/TPOT p50/slo_met/completed/window_ms/rejected）；确定性；单测覆盖网格与结构。
- [ ] **S10-5 报告与文档（FR-1005）**：`sim/report.py`、`sim/cli.py report`、`scripts/run_e7_simulator.sh`（`PHASE=analyze`）→ `reports/010-e7-simulator/{summary.md,cmd.txt}`（6 节）；`docs/METRICS.md` §12；`sim/tests/test_report.py`。
  - DoD：`SKIP_*=1 PHASE=analyze` exit 0；summary.md 6 节（校准/验证误差/sweep 表/策略对照/诚实边界/复现）数值与 raw 可核对、相对路径、缺 raw 写 skipped；METRICS §12 写入；既有 166 tests 不回归；零 Rust 改动。
- [ ] **S10-Z 收尾**：000 `tasks.md` M2.5 勾选/注记、`plan.md` M2 注记、`docs/specs/README.md`（010 closed）、spec 010 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。（2026-12-25）

## 汇总（完成后填）

| 任务 | Commit（主仓 / graph） | 验证命令 | 结果 |
|---|---|---|---|
| S10-open | — | — | — |
| S10-1（FR-1001） | — | — | — |
| S10-2（FR-1002） | — | — | — |
| S10-3（FR-1003） | — | — | — |
| S10-4（FR-1004） | — | — | — |
| S10-5（FR-1005） | — | — | — |
| S10-Z | — | — | — |
