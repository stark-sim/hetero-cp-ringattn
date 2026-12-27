# 附录 A 复现包

本附录给出论文证据的一条命令级复现入口、清单与基线。复现包只覆盖已入库（tracked）的文件；`reports/**/raw/` 一律被 `.gitignore` 忽略、不入库，依赖本地 raw 的步骤在缺失时显式记为 `blocked` / `skipped`，不伪造结果。

## A.1 一条命令

```bash
# 离线验证（默认，不改 tracked 文件）
bash scripts/reproduce_thesis.sh

# 离线验证 + 可离线重跑的实验（E7 需要本地 005 raw）
MODE=experiments bash scripts/reproduce_thesis.sh

# 含真机实验（需 005–009 对应主机可达；不设 RUN_REMOTE=1 时 E2–E6 记 blocked）
MODE=experiments RUN_REMOTE=1 bash scripts/reproduce_thesis.sh
```

- **`MODE=verify`（默认）**：`python3 -m thesis.cli manifest --check` → `python3 -m thesis.cli check` → `python3 -m thesis.cli figures --check` → `py_compile`（thesis / experiments/bench / sim / rl）→ `unittest`（bench、sim、rl、thesis）→ 关键脚本 `bash -n`。全程离线，不修改任何 tracked 文件。
- **`MODE=experiments`**：E7 通过 `REPORTS_ROOT=<tmp>/repro_reports PHASE=all bash scripts/run_e7_simulator.sh` 离线重跑（前置：本地 gitignored `reports/005-e2-dispatch-comparison/raw` 存在，否则记 `blocked:no_local_raw`）；E2–E6 只有 `RUN_REMOTE=1` 才触发真机，否则记 `blocked:<reason>`；E3 模型扫描、E4 分析（`SKIP_RING=1 PHASE=analyze`）等只读本地 raw 的步骤可按脚本分阶段执行。
- **结果文件**：`repro_run.json`（默认 `tmp/repro_run.json`，可用 `REPRO_OUT` 覆盖），schema 含 `git_head`、`python`、`uname`、`started_at`、`finished_at`、`results[{id, status, reason, command, exit_code, duration_ms}]`；`blocked` / `skipped` 不伪装为通过，全部条目跑完即 exit 0。

## A.2 清单

- `reports/REPRO_MANIFEST.md` 与 `reports/repro_manifest.json`（schema 版本 `repro-manifest-v0`）：由 `python3 -m thesis.cli manifest --write` 生成、`--check` 校验；覆盖 9 份规范报告（E0 + E1–E7），每条记录实验号、`reports/<id>/summary.md` 相对路径、入库 commit、SHA-256、`data_source` 与重跑命令；m0.3 无 raw，标注 `no_raw`；只覆盖 tracked 文件，raw 不入库。
- **一致性检查**：`python3 -m thesis.cli check [--json]`（入口 `thesis/cli.py`，schema 版本 `thesis-consistency-v0`），fail-closed 七条规则：outline 章节清单与 `docs/thesis/chapters/` 文件一致；`docs/thesis/claims.md` 引用的报告存在且 tracked；每条 claim 的短 commit 在 git 历史可解析；claim 的关键数字逐字出现在对应 summary.md；验收映射覆盖 000 spec §5 全部 5 项；章节中引用的 `reports/.../summary.md` 路径均存在；第 7 条 citations-and-figures：`docs/thesis/references.md` 的 `[n]` 编号唯一连续、正文 `[n]` 引用与文献表一一对应且无遗留占位、章节图链接与 `docs/thesis/figures/data/*.json` ↔ `*.svg` 清单一致（复用 `figures --check` 的 verbatim + 逐字节重渲染）。
- **图表校验**：`python3 -m thesis.cli figures --write|--check`（入口 `thesis/cli.py`，schema 版本 `thesis-figure-v0`）：10 张图（`docs/thesis/figures/data/*.json` → `docs/thesis/figures/*.svg`）；`--check` 校验每个 verbatim 数字 token 逐字出现在 `reports/<id>/summary.md` 且重渲染与已入库 SVG 逐字节一致；漂移 → 非 0 exit。

## A.3 规范报告与入库 commit

| 实验 | 报告 | 入库 commit | data_source |
|---|---|---|---|
| E0 最小复现 | `reports/m0.3-two-domain-smoke/summary.md` | `9721aa9` | measured |
| E1（003） | `reports/003-scheduler-v1-smoke/summary.md` | `85873f2` | measured（+ G2 model-level） |
| E1（004） | `reports/004-cp1-smoke/summary.md` | `3f2b5cd` | measured（+ adaptive model-level） |
| E2 | `reports/005-e2-dispatch-comparison/summary.md` | `9e37128` | measured |
| E4 | `reports/006-e4-overhead-bandwidth/summary.md` | `7dd8ee0` | measured + model-level |
| E6 | `reports/007-rl-scheduling/summary.md` | `04837ce` | measured |
| E3 | `reports/008-e3-capacity-scan/summary.md` | `58896cc` | model-level + measured |
| E5 | `reports/009-e5-homogeneous-baseline/summary.md` | `6ed481b` | measured |
| E7 | `reports/010-e7-simulator/summary.md` | `966288e` | simulator |

## A.4 实验脚本

| 实验 | 脚本 | 主要 `PHASE` / 环境变量 |
|---|---|---|
| E0 | `scripts/run_cross_node_2domain_smoke.sh` | 需两域主机 |
| 003 | `scripts/run_scheduler_v1_smoke.sh` | 需两域主机 |
| 004 | `scripts/run_cp1_smoke.sh` | 需两域主机 |
| E2 | `scripts/run_e2_dispatch_compare.sh` | `PHASE=all` |
| E3 | `scripts/run_e3_capacity_scan.sh` | `PHASE=model\|probe\|analyze\|all` |
| E4 | `scripts/run_e4_overhead_analysis.sh` | `SKIP_RING=1 PHASE=analyze`（复用 005 raw） |
| E5 | `scripts/run_e5_homogeneous_baseline.sh` | `PHASE=audit\|smoke\|single\|homog\|analyze\|all` |
| E6 | `scripts/run_e6_rl_scheduling.sh` | `PHASE=audit\|e6\|analyze\|all` |
| E7 | `scripts/run_e7_simulator.sh` | `PHASE=calibrate\|validate\|sweep\|analyze\|all`（只读本地 raw，不触网） |

## A.5 测试基线与零 Rust 改动

- 单测基线：`experiments/bench/tests` 166 项、`sim/tests` 168 项、`rl/tests` 99 项、`thesis/tests` 57 项（consistency 7 条规则正反 / manifest / figures；`python3 -m unittest discover -s thesis/tests`）。
- **零 Rust 改动**：实验阶段（005–010）与复现包（011/012）均未修改 `rust/`；`cargo test --lib` 基线 261 passed 不变，release 二进制沿用 004 构建。复现包只新增 Python 口径工具（`thesis/`）、脚本与文档。
- raw 边界：`raw/` 不入库；E7 复跑需要本地 gitignored raw（005 / 006 / 009），缺失时对应节写 `skipped`；E2–E6 真机阶段以 `RUN_REMOTE=1` 显式开启，`blocked` 状态如实写入 `repro_run.json`。
