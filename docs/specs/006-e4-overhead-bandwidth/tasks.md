# 006 e4-overhead-bandwidth — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S6-1 日志解析与开销分解（FR-601）**：`experiments/bench/overhead.py`（`parse_ring_worker_log`、`phase_breakdown`、`summarize_ring_blocks`）+ `cli.py` `overhead` 子命令 + `tests/test_overhead.py`。
  - DoD：单测覆盖日志配对/block 切分/fail-closed（悬空、层号非法、block 数不匹配）/阶段差分/缺坐标 `None`/负差值报错；`py_compile` OK；`unittest discover` 全绿（67 tests 基线不回归）。
- [x] **S6-2 GQA wire 模型与带宽敏感（FR-602）**：`experiments/bench/wire.py`（几何字节、膨胀因子、观测核对、有效带宽标定、扫描、crossover、decode 单步模型）+ `tests/test_wire.py`；`overhead` 报告整合 wire 核对与扫描。
  - DoD：公式与非法参数单测；观测 bytes=peer_tokens×512×7 核对；标定/扫描/crossover 手工值与无解分支；`py_compile` OK；`unittest discover` 全绿。
- [x] **S6-3 E4 分析脚本与报告（FR-603）**：`scripts/run_e4_overhead_analysis.sh`（`PHASE=ring|analyze|all`、`SKIP_RING`）+ `reports/006-e4-overhead-bandwidth/{cmd.txt,summary.md}`（阶段分解、comm/compute 分解、wire 核对、标定、扫描、crossover、诚实边界）。
  - DoD：`bash -n` OK；`SKIP_RING=1 PHASE=analyze`（或 `PHASE=all`）exit 0；报告数值与 raw 日志可逐项核对；`raw/` 不入库；无 Rust 改动。
- [x] **S6-4 文档口径（FR-604）**：`docs/METRICS.md` 增 §9（字节来源/阶段分解/带宽敏感口径）；000 `tasks.md` M2.2 注记 006。
  - DoD：METRICS §9 写入且与实现一致；000 M2.2 注记占位（收尾勾选）。
- [x] **S6-Z 收尾**：000 `tasks.md` M2.2 勾选/注记、`plan.md` M2 注记、`docs/specs/README.md`（006 closed）、spec 006 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。

## 汇总（完成后填）

S6-Z 汇总（2026-12-25）

| FR | 任务 | 提交 | 验证结果 |
|---|---|---|---|
| FR-601 | S6-1 | `e1c4397`（graph `6c2401e`） | `experiments/bench/overhead.py`（`parse_ring_worker_log` 两行配对 + layer 回绕切 block + 悬空/层号/层数 fail-closed；`phase_breakdown` 四坐标差、缺坐标 `None`、负差值报错；`summarize_ring_blocks` 对齐已完成请求、层数校验、加权汇总 recv/compute/ratio/share）+ `cli.py overhead` + `tests/test_overhead.py`（21 tests）；`py_compile` OK；`unittest discover` 88 tests OK（005 基线 67 不回归） |
| FR-602 | S6-2 | `2b513eb`（graph `16505ed`） | `experiments/bench/wire.py`（几何 512 B/token/层、7× 膨胀、展开 3584 B；`check_wire_for_block` 观测核对；`calibrate_bandwidth` 过原点最小二乘 + aggregate/median/逐点误差；`predict_ring_ms`/`sweep_bandwidth`/`crossover_bandwidth_kbytes_per_s`；decode 模型 43008/6144 B）+ `build_wire_section` 整合进 overhead 报告（剔除 `avg recv=0.00ms` 舍入层并计数 `excluded_non_positive_samples`）+ `cli.py --cp1-trace` + `tests/test_wire.py`（26 tests）；`py_compile` OK；`unittest discover` 114 tests OK |
| FR-603 | S6-3 | `7dd8ee0`（graph `dd09338`） | `experiments/bench/overhead.py` 增逐层分布字段（recv/compute min/median/max、`peak_recv_layer`、`layer_events`）+ 报告 Per-layer 表；`scripts/run_e4_overhead_analysis.sh`（`PHASE=ring\|analyze\|all`、`SKIP_RING=1` 复用 005 raw）；`reports/006-e4-overhead-bandwidth/{cmd.txt,summary.md}`（`raw/` 不入库）；`bash -n` OK；115 tests OK；`SKIP_RING=1 PHASE=analyze` exit 0；无 Rust 改动 |
| FR-604 | S6-4 | `ad635c9`（graph `1444f66`） | `docs/METRICS.md` §9（§9.1 字节/阶段证据来源、§9.2 GQA wire 模型、§9.3 标定/扫描/crossover 模型口径与边界）；000 `tasks.md` M2.2 注记；115 tests OK（零代码改动） |
| 收尾 | S6-Z | 本提交 | 000 `tasks.md` M2.2 勾选、`plan.md` M2 注记；`docs/specs/README.md` 006 closed；spec 006 标 closed；子图 + 根图 graph-memory evidence |

验证命令与结果（2026-12-25）：

- `python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py` → OK
- `python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` → `115 tests OK`
- `bash -n scripts/run_e4_overhead_analysis.sh` → OK
- `SKIP_RING=1 PHASE=analyze bash scripts/run_e4_overhead_analysis.sh` → exit 0（复用 005 S5-4 raw；wire 核对 expanded_matches=True / two_worker_chunk_sum_matches=True / 膨胀 7×；标定 145.438 kB/s，n=186，剔除 0.00ms 舍入层 6 条；crossover 展开 1187.6–4875.8 kB/s、紧凑 169.7–696.5 kB/s；模型口径，见 `reports/006-e4-overhead-bandwidth/summary.md`）
- `git diff 3f2b5cd..HEAD -- rust/` → 空（006 零 Rust 改动）

## 验证命令（每任务）

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
bash -n scripts/run_e4_overhead_analysis.sh
```
