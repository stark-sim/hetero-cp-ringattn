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
- [x] **S8-Z 收尾**：000 `tasks.md` M2.3 勾选/注记、`plan.md` M2 注记、`docs/specs/README.md`（008 closed）、spec 008 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。

## 汇总（完成后填）

S8-Z 汇总（2026-12-25）

| FR | 任务 | 提交 | 验证结果 |
|---|---|---|---|
| FR-801 | S8-1 | `f384e37`（graph `772277c`） | `experiments/bench/capacity.py`（Qwen2-0.5B 几何 bptpl=512、预算/tickets、`plan_chunk_sizes` 均分 + 最大余数法、`frozen_assignee_sequence`/`service_layer_capacities_sd`、`standalone_layer_capacities`、`evaluate_demand`/`evaluate_standalone_demand`、`capacity_scan`/`ceilings`/`ledger_concurrency`）+ `cli.py capacity-scan` + `tests/test_capacity.py`；`py_compile` OK；`unittest discover` 全绿（006 基线 115 不回归） |
| FR-802 | S8-2 | `7b3bfa0`（graph `9f3f9c9`） | `parse_coordinator_capacity_log` + `check_admission_log` + `cli.py capacity-check` + `tests/test_capacity.py` 增量（三类日志行/unparsed/standalone+service 复算/rejected/缺 raw skipped/mismatch 非零退出）；对 004/005 raw 日志实跑 `mismatches=0`；`unittest discover` 全绿 |
| FR-803 | S8-3 | `36ab1b5`（graph `fd9cd8c`） | `scripts/run_e3_capacity_scan.sh`（`PHASE=model\|probe\|analyze\|all`、`SKIP_PROBE`）+ `reports/008-e3-capacity-scan/{cmd.txt,summary.md}`（5 节）；`bash -n` OK；`PHASE=model` exit 0（4 份历史日志 checked=19 mismatches=0）；默认探针 4/4 ok；`SKIP_PROBE=1 PHASE=analyze` exit 0；`raw/` 不入库；零 Rust 改动 |
| FR-803 | S8-3x | `58896cc`（graph `97616a4`） | 扩展物理探针 ladder 512..32,768（timeout 420s，concurrency=1，max_tokens=1，reserve 1536）7/7 ok，动态握手 raw=[8192,6587] tickets=[6656,5051]；prefill 5,183/8,745/17,444/34,898/71,465/160,591/358,898 ms；最高档 32,768 wall 359.8s / decode 0.87s / p_kv=402,653,184 B；analyze 重跑：5 份日志（004-cp1 4 + 005 各 5 + probe 8）checked=27 mismatches=0；measured rescan raw=[8192,6587] → 567,977/862,037/998,996（1.7589×）；生成器动态文案 `PROBE_HI`/`_HI_GE_30K` + §3 相对路径 `_rel` + probe 展示配置取 probe raw config；spec 008 问题陈述/非目标同步 S8-3x 实证修正 |
| FR-804 | S8-4 | `6f00eea`（graph `97616a4`） | `docs/METRICS.md` §10（10.1 单位/几何/预算、10.2 分片与 SD 账本、10.3 扫描与 ceilings + 账本并发≠实现并发、10.4 日志核对、10.5 三类墙/探针协议/S8-3x 实测基线/诚实边界）；000 `tasks.md` M2.3 注记；`unittest discover` 166 tests OK（零代码改动） |
| 收尾 | S8-Z | 本提交 | 000 `tasks.md` M2.3 勾选、`plan.md` M2 注记；`docs/specs/README.md` 008 closed；spec 008 标 closed；子图 + 根图 graph-memory evidence |

验证命令与结果（2026-12-25）：

- `python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py` → OK
- `python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` → `166 tests OK`（006 基线 115 不回归）
- `bash -n scripts/run_e3_capacity_scan.sh` → OK
- `PHASE=model bash scripts/run_e3_capacity_scan.sh` → exit 0（离线容量扫描 + 4 份历史日志 checked=19 mismatches=0）
- `PROBE_LENGTHS="512 1024 2048 4096 8192 16384 32768" PROBE_TIMEOUT_S=420 bash scripts/run_e3_capacity_scan.sh`（PHASE=all）→ 探针 7/7 ok；analyze exit 0；再跑 `SKIP_PROBE=1 PHASE=analyze bash scripts/run_e3_capacity_scan.sh` → exit 0（5 份日志 checked=27 mismatches=0；报告与 raw 一致）
- `git diff 3f2b5cd..HEAD -- rust/` → 空（008 零 Rust 改动）
