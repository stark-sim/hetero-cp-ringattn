# 005 e2-dispatch-comparison — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S5-1 runtime 事件生产者（FR-501）**：`experiments/bench/runtime.py` + `cli.py` `runtime-events` 子命令 + `tests/test_runtime.py`。
  - DoD：单测覆盖成功/拒绝（不发 error）/解码错误/缺省与显式映射/时钟对齐/`output_tokens=decode_steps+1`/全事件通过 `validate_event`/与 `aggregate` 端到端；`unittest discover` 全绿（既有 31 tests 不回归）；`py_compile` OK。
- [x] **S5-2 trace 驱动 HTTP 混合负载驱动器（FR-502）**：`experiments/bench/driver.py` + `cli.py` `drive` 子命令 + `tests/test_driver.py`。
  - DoD：`plan_schedule` / `load_prompts` fail-closed / `parse_coord_request_id` / `--dry-run` 单测全绿；stdlib only；不依赖真实服务。
- [x] **S5-3 对照渲染与 E2 脚本（FR-503）**：`experiments/bench/compare.py`（`compare-arms`）+ `tests/test_compare.py` + `scripts/run_e2_dispatch_compare.sh`。
  - DoD：`compare_reports`/`render_compare_markdown` 单测（缺失 `n/a`、字段精确值）；`bash -n` OK；脚本 `PHASE=compare` 可用已有报告运行；无 Rust 改动。
- [x] **S5-4 两域三臂实跑与报告（FR-503 / FR-504）**：`PHASE=all` 两域实跑；产出 `reports/005-e2-dispatch-comparison/{cmd.txt,summary.md}`；`docs/METRICS.md` §8 更新。
  - DoD：实跑 exit 0（或诚实记录阻塞）；`summary.md` 含 commit / trace 参数 / 各臂指标表 / 三臂对比表 / 事件映射说明 / 诚实边界（2 域 ring ≡ 固定 CP=2、adaptive 预期 ≡ cp1、小样本无显著性、时钟对齐）；`raw/` 不入库；`unittest discover` + `py_compile` 全绿。
- [x] **S5-Z 收尾**：000 `tasks.md` M2.1 勾选/注记、`docs/specs/README.md`（005 closed）、spec 005 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。

## 汇总（完成后填）

S5-Z 汇总（2026-12-25）

| FR | 任务 | 提交 | 验证结果 |
|---|---|---|---|
| FR-501 | S5-1 | `7b12dc2`（graph `dd87675`） | `experiments/bench/runtime.py` `coord_trace_to_events`（arrival@enqueued、rejected@completed 不发 error、admitted@formed、first_token@prefill_accepted、finished `output_tokens=decode_steps+1`、时钟平移 ts≥0、跳过未映射记录、不发 prefill/decode 阶段事件与 bytes）+ `cli.py runtime-events` + `tests/test_runtime.py`；`py_compile` OK；`unittest discover` 42 tests OK（002 基线 31 不回归） |
| FR-502 | S5-2 | `7b7616d`（graph `b5fc433`） | `experiments/bench/driver.py`（`plan_schedule`、`load_prompts` fail-closed、`parse_coord_request_id`、`run_drive`、`--dry-run`/`--max-wall-s`）+ `cli.py drive` + `tests/test_driver.py`；纯 stdlib；`py_compile` OK；`unittest discover` 57 tests OK |
| FR-503 | S5-3 | `d3f3a99`（graph `a456d6b`） | `experiments/bench/compare.py`（`compare_reports`/`render_compare_markdown`/`compare-arms`，`bench-compare-v0` 18 字段、缺失 `n/a` 不补算）+ `tests/test_compare.py` + `scripts/run_e2_dispatch_compare.sh`（`PHASE=all|ring|cp1|adaptive|compare`，端口 29710/29711/29712/18190，RESERVE 默认 1536，REMOTE_TOUCHED 防 compare 触网）；`py_compile` OK；67 tests OK；`bash -n` OK；无 Rust 改动 |
| FR-503 / FR-504 | S5-4 | `9e37128`（graph `7dd4713`） | `PHASE=all bash scripts/run_e2_dispatch_compare.sh` 两域三臂实跑 exit 0（15:54:59–15:57:49 CST，基线 `a456d6b`）：每臂 4/4 completed、0 error/rejected、16 events matched 4/skipped 0；对照（`bench-compare-v0`）：ring goodput 0.020 / slo_met 2 / TTFT p50 39460 ms / window 100379 ms，cp1 0.555 / 3 / 1570 / 5406，adaptive 0.875 / 4 / 934 / 4569；ring 全 `cp_degree=2` hops 24/24、worker `[ring_attention]` 192/192；cp1 与 adaptive 全 `cp_degree=1` hops 0/0、Standalone 3/1+3/1、ring 命令 0（adaptive 未触发 ring 回退）；产出 `reports/005-e2-dispatch-comparison/{cmd.txt,summary.md}`（`raw/` 不入库）；`docs/METRICS.md` §7 更新 + 新增 §8.1；无 Rust 改动 |
| 收尾 | S5-Z | 本提交 | 000 `tasks.md` M2.1 勾选/注记、`plan.md` M2 注记；`docs/specs/README.md` 005 closed；spec 005 标 closed；子图 + 根图 graph-memory evidence |

验证命令（2026-12-25）：

- `python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py` → OK
- `python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` → `67 tests OK`
- `bash -n scripts/run_e2_dispatch_compare.sh` → OK
- `PHASE=all bash scripts/run_e2_dispatch_compare.sh` → exit 0（两域 Mac MPS + laptop GPU；结果与诚实边界见 `reports/005-e2-dispatch-comparison/summary.md`）
- `git diff 3f2b5cd..HEAD -- rust/` → 空（005 无 Rust 改动）

## 验证命令（每任务）

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
bash -n scripts/run_e2_dispatch_compare.sh
```
