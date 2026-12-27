# 013 capacity-calibration — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit / 命令）。

## 任务

- [x] **S13-open 规格开启**：`docs/specs/013-capacity-calibration/{spec,plan,tasks}.md` + `docs/specs/README.md` 013 行 + 根图 task/decision/GOVERNS（`task-thesis-plan-013-feasibility-20261227` / `decision-thesis-plan-013-scope-20261227`）。
  - DoD：spec/plan/tasks 一致；README 加 013 active；根图节点与边存在。
- [x] **S13-1 画像模块与采集（FR-1301）**：`experiments/bench/calibration.py` 的设备/链路解析 + `cli.py calibration-profile` + `tests/test_calibration.py` 增量；`scripts/run_013_capacity_calibration.sh PHASE=profile` 采集 4 台设备与 6 对链路 → `raw/device_profile.json`、`raw/link_profile.json`。
  - DoD：单测覆盖四模型几何、MPS 规则、ping/iperf/pipe 解析、缺失字段 fail-closed；`py_compile` OK；4/4 设备画像落盘（不可达标 blocked）；链路面覆盖 Mac/white/pearl/laptop 互测并注明方法与方向。
- [x] **S13-2 端到端计时修正（FR-1302）**：`calibration.py correct_timing/summarize_timing` + `cli.py timing-correct` + 单测；对 E2 ring/cp1/adaptive 三臂复算 → `raw/e2_timing_correction.{json,md}`。
  - DoD：单测手算夹具与 fail-closed；三臂 `coordinator_ttft_ms` 与原 bench report TTFT 一致（自检通过）；客户端感知 TTFT / 入队前等待 / 排队 / prefill / decode / service / wall 全列；不覆盖原报告。
- [x] **S13-3 五要素账本与策略/准入误差（FR-1303）**：`calibration.py build_capacity_ledger` + `cli.py capacity-ledger` + 单测；结合 device profile 与 004/005/008 raw 日志 → `raw/capacity_ledger.{json,md}`。
  - DoD：4 设备 × 4 模型五要素齐全；输出增长 max_tokens {1,2,16,128}；绑定墙（ledger/model_context/tie）正确；策略对比（单域/均分/容量感知/安全拒绝）与 `beyond_model_context` 标注；准入预测误差来自真实日志核对（checked/mismatches/skipped）。
- [~] **S13-4 真机探针与三类样例（FR-1304，E8 首批）**：`scripts/run_013_capacity_calibration.sh PHASE=probe`；P1 white 单域 0.5B-1M ladder、P2 white 单域 3B（512 + 32769 模型墙）、条件 P3 两域（white+pearl 若二进制可用）→ `raw/probe/`、`raw/probe_results.json`。
  - DoD：每档记录 HTTP/finish_reason/usage/prefill/service/峰值显存/释放检查/确定性；失败如实记录；三类样例表覆盖类内原因与 kind（measured/existing/model_level/mechanism_validation/blocked）。
  - 首批状态：P1/P2/P3 均已实测并落盘（pearl 采样修复后 68/153 样本），P1 确定性通过，全部 `cleanup_confirmed=true`/residual 0/无残留进程。**未达成**（记 `[~]`）：① 物理容量正样例仅 `model_level`（当前设备×模型库存上下文内正窗口数 = 0）；配置限额/暂时繁忙仅 `blocked`；P2 32769 客户端错误+KV 释放但 worker 在 `worker.rs:273` panic，非进程级安全拒绝且 `failed_requests=0`。
- [x] **S13-5 脚本与报告 + 口径（FR-1305）**：`PHASE=analyze` 生成 `reports/013-capacity-calibration/{summary.md,cmd.txt}`；`docs/METRICS.md` §14；`bash -n` OK；全量单测回归。
  - DoD：报告 6 节齐全且数字可回溯 raw；诚实边界逐条；`unittest discover -s experiments/bench/tests` 全绿（166 基线 + 新增不回归）；零 Rust 改动。
- [x] **S13-Z 收尾**：tasks 勾选/汇总、README 013 状态、spec 状态、子图 + 根图 evidence、提交。
  - DoD：任务表与实际状态一致（未达成项 `[~]` 并说明）；evidence 节点 source 含 commit/命令；提交（如用户授权）。

## 汇总（完成后填）

- **FR**：FR-1301（画像）完成；FR-1302（计时修正）完成；FR-1303（五要素账本/策略/准入误差）完成；FR-1304（真机探针与三类样例）首批完成、S13-4 记 `[~]`（见上）；FR-1305（报告/口径）完成。
- **任务**：S13-open/S13-1/S13-2/S13-3/S13-5/S13-Z `[x]`；S13-4 `[~]`。
- **提交**：本实现/文档提交（`docs(013): close first batch of capacity calibration`）+ 紧随的图记忆提交（`graph: 013 S13-Z evidence — capacity calibration first batch`）；零 Rust 改动；raw 不入库。
- **验证**：`bash -n scripts/run_013_capacity_calibration.sh` OK；8 个内嵌 Python heredoc compile OK；`python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py` OK；`python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'` 189 tests OK（基线 166 + 新增 23）；`test_calibration.py` 23 OK；`git diff -- rust/` 为空。最终 raw 复算：device 4 台、link 6 对、E2 三臂 timing self-check ok、ledger 10 行、strategy 上下文内物理容量正窗口 0、admission checked=41/mismatches=0/skipped=0、probe 4 配置全部 completed 且 release cleanup_confirmed=true/residual 0/无残留进程。
