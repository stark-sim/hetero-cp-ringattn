# 009 e5-homogeneous-baseline — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S9-open 规格开启**：`docs/specs/009-e5-homogeneous-baseline/{spec,plan,tasks}.md` + `docs/specs/README.md` 规格行 + 000 `tasks.md` M2.4 注记 + 子图 task/decision/evidence（动机剖析六问）。
  - DoD：spec/plan/tasks 落盘且互相一致；README 加 009 active 行；000 M2.4 注记 009；子图 task 节点（DEPENDS_ON 005）、decision（PART_OF + preference GOVERNS）、evidence（SUPPORTS）；主仓 commit + 子图 graph commit 均 push。
- [x] **S9-1 后端可达性审计（FR-901）**：`scripts/run_e5_homogeneous_baseline.sh`（`PHASE=audit` 部分：本机 MPS + ssh 探测 white/laptop/pearl/sd-1/sd-2/a100-4x + NPU 归档 + 可选 smoke）→ `raw/e5_backend_audit.json`。
  - DoD：`bash -n` OK；`PHASE=audit` exit 0（ssh 不可达/超时记 `blocked:<reason>` 不崩）；3/4 后端口径给出结论（MPS/CUDA/HIP restored 证据或 blocked 原因，NPU archived）；raw 可逐项核对。
- [x] **S9-2 最强单域基线（FR-902）**：`PHASE=single` 实跑（white RTX 4090 首选：git 同步 + CUDA release 构建 + coordinator+1 worker CP=1 服务 + 同 trace drive + metrics/runtime-events/aggregate/bench-report；失败回退 laptop RTX 4060 单域）；产物 `raw/e5_single_*`。
  - DoD：trace 与 005 默认完全一致（seed=7 n=4）；`raw/e5_single_bench_report.json` 含 goodput/TTFT p50/p99/TPOT/completed；`meta` 标注 host/device/model/precision；失败路径写 blocked JSON 且报告如实记录。
- [x] **S9-3 同构多卡 TP 尝试与归档边界（FR-903）**：`PHASE=homog` 检查 sd-1/sd-2/a100-4x；不可达/模型不匹配 → `raw/e5_homog_blocked.json`；可达则同 trace 实跑；归档引用 `docs/A100_VALIDATION_REPORT.md`。
  - DoD：`PHASE=homog` exit 0；blocked JSON 或实测 raw 二者其一；不重试刷结果、不上 7B 当 E5 性能。
- [x] **S9-4 报告与文档（FR-904）**：`PHASE=analyze` 生成 `reports/009-e5-homogeneous-baseline/{cmd.txt,summary.md}`（5 节）；`docs/METRICS.md` §11；000 `tasks.md` M2.4 注记 009。
  - DoD：`SKIP_*=1 PHASE=analyze` exit 0；报告 5 节数值与 raw 可核对、报告相对路径、诚实边界（同负载/同模型/同精度约束、硬件差异非因果）；METRICS §11 写入；unittest ≥166 不回归；零 Rust 改动。
- [x] **S9-Z 收尾**：000 `tasks.md` M2.4 勾选/注记、`plan.md` M2 注记、`docs/specs/README.md`（009 closed）、spec 009 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence。（2026-12-25 完成）

## 汇总（完成后填）

| 任务 | Commit（主仓 / graph） | 验证命令 | 结果 |
|---|---|---|---|
| S9-open | `05e53a4` / `cd1decb` | spec/plan/tasks 落盘；README 009 active；000 M2.4 注记 | OK |
| S9-1（FR-901） | `31c0786` / `c144473` | `bash -n scripts/run_e5_homogeneous_baseline.sh`；`PHASE=audit`；`PHASE=smoke` | exit 0；3/4 后端 restored（mps local-mac、cuda white 4090 / laptop 4060、hip pearl gfx1200；smoke 4439 / 3908 / 6963 ms ok）；npu archived（36 条归档引用）；sd-1/sd-2 blocked:ssh_timeout、a100-4x blocked:ssh_auth+7B |
| S9-2（FR-902） | `2d068d6` / `0a53af7` | `PHASE=single`（white 4090 git sync `c144473` + cargo build + coordinator+1 worker CP=1 + drive 同 trace） | goodput 1.9259/s、TTFT p50 24.50 / p99 186.14 ms、TPOT p50 13.00 / p99 20.76 ms、4/4 finished slo_met 4、window 2077 ms、capacity 22406/20870 MiB；trace sha 61c6a6cc matches_005=True；laptop 回退路径修 2 bug 后开发期实测 0.4798/s（正式 raw 仅 white） |
| S9-3（FR-903） | `16621ba` / `797a108` | `PHASE=homog` | exit 0；raw/e5_homog_blocked.json 3 条（sd-1 ssh_timeout、sd-2 ssh_timeout、a100-4x ssh_auth+model_0_5b=false）；归档 docs/A100_VALIDATION_REPORT.md；不重试 |
| S9-4（FR-904） | `6ed481b` / `8d12ffc` | `SKIP_AUDIT=1 SKIP_SINGLE=1 SKIP_HOMOG=1 PHASE=analyze`；`bash -n`；`py_compile`；`unittest discover` | exit 0；reports/009-e5-homogeneous-baseline/{summary.md（5 节）,cmd.txt}；docs/METRICS.md §11；166 tests OK；零 Rust 改动 |
| S9-Z | 本 commit / 见 graph | 000 M2.4 勾选+注记、000 plan M2 注记、README 009 closed、spec 009 closed、汇总表、子图+根图 evidence | 009 closed |
