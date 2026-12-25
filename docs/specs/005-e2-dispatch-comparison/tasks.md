# 005 e2-dispatch-comparison — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S5-1 runtime 事件生产者（FR-501）**：`experiments/bench/runtime.py` + `cli.py` `runtime-events` 子命令 + `tests/test_runtime.py`。
  - DoD：单测覆盖成功/拒绝（不发 error）/解码错误/缺省与显式映射/时钟对齐/`output_tokens=decode_steps+1`/全事件通过 `validate_event`/与 `aggregate` 端到端；`unittest discover` 全绿（既有 31 tests 不回归）；`py_compile` OK。
- [x] **S5-2 trace 驱动 HTTP 混合负载驱动器（FR-502）**：`experiments/bench/driver.py` + `cli.py` `drive` 子命令 + `tests/test_driver.py`。
  - DoD：`plan_schedule` / `load_prompts` fail-closed / `parse_coord_request_id` / `--dry-run` 单测全绿；stdlib only；不依赖真实服务。
- [x] **S5-3 对照渲染与 E2 脚本（FR-503）**：`experiments/bench/compare.py`（`compare-arms`）+ `tests/test_compare.py` + `scripts/run_e2_dispatch_compare.sh`。
  - DoD：`compare_reports`/`render_compare_markdown` 单测（缺失 `n/a`、字段精确值）；`bash -n` OK；脚本 `PHASE=compare` 可用已有报告运行；无 Rust 改动。
- [ ] **S5-4 两域三臂实跑与报告（FR-503 / FR-504）**：`PHASE=all` 两域实跑；产出 `reports/005-e2-dispatch-comparison/{cmd.txt,summary.md}`；`docs/METRICS.md` §8 更新。
  - DoD：实跑 exit 0（或诚实记录阻塞）；`summary.md` 含 commit / trace 参数 / 各臂指标表 / 三臂对比表 / 事件映射说明 / 诚实边界（2 域 ring ≡ 固定 CP=2、adaptive 预期 ≡ cp1、小样本无显著性、时钟对齐）；`raw/` 不入库；`unittest discover` + `py_compile` 全绿。
- [ ] **S5-Z 收尾**：000 `tasks.md` M2.1 勾选/注记、`docs/specs/README.md`（005 closed）、spec 005 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。

## 汇总（完成后填）

（S5-Z 填写：FR / 任务 / 提交 / 验证结果表与验证命令列表。）

## 验证命令（每任务）

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
bash -n scripts/run_e2_dispatch_compare.sh
```
