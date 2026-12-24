# 002 bench-harness-v0 — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence。

## 指标字典与 harness v0

- [x] **B0-1** `docs/METRICS.md`：`bench-event-v1` schema + 指标精确定义 + E1–E7 字段映射 + 报告模板（P0.3 / FR-205）。
  - DoD：字段名与 `experiments/bench/` 实现逐一对应。
- [x] **B0-2** `trace_gen.py` + `schema.py`：确定性混合负载 trace 与事件校验（FR-201/202）。
  - DoD：同 seed 字节一致；非法事件被拒绝；单测通过。
- [x] **B0-3** `metrics.py` + `report.py`：聚合、分位、goodput、SLO、SHA-256 报告（FR-203/204）。
  - DoD：手工样例精确值测试（error/rejected/SLO 违约/空输入）通过；报告含元数据头与哈希。
- [x] **B0-4** `cli.py` + `tests/test_bench.py` + `experiments/bench/README.md`：CLI 往返与全套单测（FR-206）。
  - DoD：`py_compile` OK；`python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` 全绿；`gen-trace → aggregate` 往返通过。

## M0.3 两域冒烟记录

- [x] **B0-5** 两域最小复现（FR-207）：执行或记录阻塞，产物落 `reports/m0.3-two-domain-smoke/`。
  - DoD：`summary.md` 记录命令/commit/结果或阻塞原因；不伪造成功。
  - 结果：通过（Mac MPS + laptop 4060 CUDA，`SEQ_LEN=256`/3 decode，script rc=0；4096 首跑过慢中止归档 `aborted-seq4096/`）。

## 收尾

- [ ] **B0-Z** 更新 `000-thesis-program/tasks.md`（P0.3/M0.2 勾选）+ 图记忆 evidence（commit 与命令）。
