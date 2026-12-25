# 008 e3-capacity-scan — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S8-open 规格开启**：`docs/specs/008-e3-capacity-scan/{spec,plan,tasks}.md` + `docs/specs/README.md` 规格行 + 000 `tasks.md` M2.3 注记/M3 编号说明 + 子图 task/decision/evidence（动机剖析六问）。
  - DoD：spec/plan/tasks 落盘且互相一致；README 加 008 active 行；000 M2.3 注记 008；子图 task 节点（DEPENDS_ON 005）、decision（PART_OF + preference GOVERNS）、evidence（SUPPORTS）；主仓 commit + 子图 graph commit 均 push。
- [x] **S8-1 容量模型与扫描（FR-801）**：`experiments/bench/capacity.py`（几何/预算/tickets、`plan_chunk_sizes` 均分 + 最大余数、`frozen_assignee_sequence`/`service_layer_capacities_sd`、`standalone_layer_capacities`、`evaluate_demand`/`CapacityExceeded`/`evaluate_standalone_demand`、`capacity_scan`/`ceilings`/`ledger_concurrency`/`context_limit`）+ `cli.py capacity-scan` + `tests/test_capacity.py`。
  - DoD：单测覆盖 005 ring req1 `d_kv=[13824,10752]`、004 standalone/拒绝、一字节边界、分片手算、phase、扫描单调与 ceilings；`py_compile` OK；`unittest discover` 全绿（115 tests 基线不回归）。
- [x] **S8-2 准入日志解析与核对（FR-802）**：`parse_coordinator_capacity_log`、`check_admission_log` + `cli.py capacity-check` + `tests/test_capacity.py` 增量（解析/复算/拒绝/mismatch 非零退出）。
  - DoD：单测覆盖三类日志行、unparsed 计数、standalone/service 复算、rejected 核对、缺 raw skipped；对 004/005 本地 raw 日志实跑 `capacity-check` 得 `mismatches=0`（或如实记录差异）；`unittest discover` 全绿；`mismatches>0` 非零退出。
- [x] **S8-3 脚本与 E3 报告（FR-803）**：`scripts/run_e3_capacity_scan.sh`（`PHASE=model|probe|analyze|all`、`SKIP_PROBE`）+ `reports/008-e3-capacity-scan/{cmd.txt,summary.md}`（5 节：输入快照、容量扫描表/ceilings/聚合比/模型级标注、账本核对表、物理探针表、结论摘要 + 诚实边界）。
  - DoD：`bash -n` OK；`PHASE=model` exit 0；`PHASE=probe` 按协议记录（有硬件 exit 0 或诚实记录阻塞/失败）；`SKIP_PROBE=1 PHASE=analyze` exit 0；报告数值与 raw 可逐项核对；`raw/` 不入库；零 Rust 改动。
- [x] **S8-4 文档口径（FR-804）**：`docs/METRICS.md` §10（公式/参数来源/单位/tickets/SD 账本/账本并发≠实现并发/三类墙/探针协议/诚实边界）；000 `tasks.md` M2.3 注记 008。
  - DoD：METRICS §10 写入且与实现一致；000 M2.3 注记占位（收尾勾选）。
- [ ] **S8-Z 收尾**：000 `tasks.md` M2.3 勾选/注记、`plan.md` M2 注记、`docs/specs/README.md`（008 closed）、spec 008 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。

## 汇总（完成后填）

（S8-Z 完成后填写各 FR 提交、验证命令与结果）
