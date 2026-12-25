# 006 e4-overhead-bandwidth — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S6-1 日志解析与开销分解（FR-601）**：`experiments/bench/overhead.py`（`parse_ring_worker_log`、`phase_breakdown`、`summarize_ring_blocks`）+ `cli.py` `overhead` 子命令 + `tests/test_overhead.py`。
  - DoD：单测覆盖日志配对/block 切分/fail-closed（悬空、层号非法、block 数不匹配）/阶段差分/缺坐标 `None`/负差值报错；`py_compile` OK；`unittest discover` 全绿（67 tests 基线不回归）。
- [x] **S6-2 GQA wire 模型与带宽敏感（FR-602）**：`experiments/bench/wire.py`（几何字节、膨胀因子、观测核对、有效带宽标定、扫描、crossover、decode 单步模型）+ `tests/test_wire.py`；`overhead` 报告整合 wire 核对与扫描。
  - DoD：公式与非法参数单测；观测 bytes=peer_tokens×512×7 核对；标定/扫描/crossover 手工值与无解分支；`py_compile` OK；`unittest discover` 全绿。
- [x] **S6-3 E4 分析脚本与报告（FR-603）**：`scripts/run_e4_overhead_analysis.sh`（`PHASE=ring|analyze|all`、`SKIP_RING`）+ `reports/006-e4-overhead-bandwidth/{cmd.txt,summary.md}`（阶段分解、comm/compute 分解、wire 核对、标定、扫描、crossover、诚实边界）。
  - DoD：`bash -n` OK；`SKIP_RING=1 PHASE=analyze`（或 `PHASE=all`）exit 0；报告数值与 raw 日志可逐项核对；`raw/` 不入库；无 Rust 改动。
- [ ] **S6-4 文档口径（FR-604）**：`docs/METRICS.md` 增 §9（字节来源/阶段分解/带宽敏感口径）；000 `tasks.md` M2.2 注记 006。
  - DoD：METRICS §9 写入且与实现一致；000 M2.2 注记占位（收尾勾选）。
- [ ] **S6-Z 收尾**：000 `tasks.md` M2.2 勾选/注记、`plan.md` M2 注记、`docs/specs/README.md`（006 closed）、spec 006 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。

## 汇总（完成后填）

（S6-Z 填写：FR / 任务 / 提交 / 验证结果表与验证命令列表。）

## 验证命令（每任务）

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
bash -n scripts/run_e4_overhead_analysis.sh
```
