# 002 bench-harness-v0 — 指标字典 + 混合负载 bench harness v0

状态：closed（2026-12-24 完成；B0-Z 汇总见 tasks.md，图记忆 evidence-bench-harness-v0-20261224）
来源：`docs/specs/000-thesis-program/tasks.md` 的 P0.3 / M0.2（M0.3 记录并入）。
目的：在调度器 v1（`003-scheduler-v1`）之前，把 E1–E7 的字段级指标字典、混合负载 trace 生成、统一 JSONL 事件日志与聚合/报告脚本落地为可离线单测、可复现的实验基座；并记录两域最小复现冒烟（或阻塞）。

## 1. 问题

当前各项验证脚本各自打印结果、字段不统一，无法横向比较调度策略或汇总论文表格：
- 缺混合短/长请求 trace 生成器（确定性、可复跑）；
- 缺统一事件日志 schema（延迟/TTFT/TPOT/显存/字节/注入计数无法对齐）；
- 缺指标聚合与报告模板（goodput、分位、接纳率、SHA-256 复现头）。

## 2. 用户与场景

| 场景 | 触发 | 期望 |
|---|---|---|
| S1 负载生成 | 调度对照实验前 | 给定 seed/规模/短长比/长度范围输出确定性 JSONL trace |
| S2 事件记录 | 运行时或仿真器产出请求事件 | 写入统一 `bench-event-v1` JSONL，字段可缺省但不得伪造 |
| S3 指标汇总 | 实验结束 | 一条命令聚合 trace+events 输出 JSON 与 Markdown 摘要（含元数据头与 SHA-256） |
| S4 复现 | 论文复跑 | 同 seed 同输入两次生成字节一致；报告记录 commit/命令/参数 |

## 3. 功能需求（FR）

- **FR-201 混合负载 trace 生成器**（`experiments/bench/trace_gen.py`）：给定 `seed`、`num_requests`、`long_ratio`、短/长 prompt 与 max_output_tokens 范围、到达率/间隔，输出确定性 JSONL trace；请求字段 `request_id`、`arrival_ms`、`kind`（`short`/`long`）、`prompt_tokens`、`max_output_tokens`、可选 `slo_ttft_ms`/`slo_tpot_ms`；同参数+seed 两次输出字节一致。
  - 验收：确定性测试；字段/范围/比例（统计容差）测试；合法 JSONL。
- **FR-202 统一事件 JSONL schema**（`experiments/bench/schema.py`）：版本 `bench-event-v1`；必填 `v`、`ts_ms`、`request_id`、`event`；`event` 枚举 `arrival|admitted|rejected|prefill_start|prefill_end|first_token|decode_start|decode_end|finished|error`；可选 payload（`kind`、`domain`、`tokens`、`output_tokens`、`bytes_in`、`bytes_out`、`peak_mem_mb`、`inject_count`、`error`、`reason`）缺省为 null/省略，不得伪造；校验器拒绝缺必填/未知 event/非递增类型错误。
  - 验收：合法/非法样例单测。
- **FR-203 指标聚合器**（`experiments/bench/metrics.py`）：输入 trace（JSONL）+ events（JSONL），按请求聚合：
  - 计数：total / finished / error / rejected；
  - 长请求接纳率（admitted 或 finished 的长请求 / 长请求总数）与完成率；
  - TTFT = `first_token.ts_ms - arrival.ts_ms`；TPOT = `(finished.ts_ms - first_token.ts_ms) / (output_tokens - 1)`（`output_tokens<=1` 时为 null）；均值与 P50/P90/P99（线性插值分位，明确定义）；
  - goodput = 满足 SLO（若提供 `slo_ttft_ms`/`slo_tpot_ms` 则同时满足；未提供则视为满足）的 finished 请求数 / 观测窗口秒数（观测窗口 = 最晚事件 ts − 最早 arrival ts，至少 1ms）；
  - 资源/字节：`peak_mem_mb` 取 events 最大值；`bytes_in`/`bytes_out` 对 finished 请求事件求和；`inject_count` 求和；
  - 未采集字段输出 null，不估算不伪造。
  - 验收：手工小样例精确值（含 1 error、1 rejected、1 SLO 违约）；空输入/全 error/缺事件不崩溃且输出可解释。
- **FR-204 报告模板**（`experiments/bench/report.py`）：Markdown 报告 = 元数据头（生成时间、commit、命令、模型、硬件、参数）+ 指标表 + 输入产物路径与 SHA-256；同时支持 JSON 输出。
  - 验收：渲染含元数据与各指标；SHA-256 与文件内容一致。
- **FR-205 指标字典**（`docs/METRICS.md`）：E1–E7 与指标/字段映射、事件 schema、分位与 goodput 精确定义、报告模板；P0.3 的交付物。
  - 验收：与 harness 实现一致（字段名逐一对应）。
- **FR-206 CLI 与单测**（`experiments/bench/cli.py`、`experiments/bench/tests/test_bench.py`）：纯 Python 3.9、零第三方依赖；`python3 -m experiments.bench.cli gen-trace ...`、`aggregate ...`；`python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` 全绿。
  - 验收：CLI 往返（gen-trace → aggregate → 输出 JSON/MD）测试通过。
- **FR-207 两域最小复现记录（M0.3）**：跑通或记录阻塞：Mac MPS worker + laptop 4060 worker 经现有 coordinator 路径；产出 `reports/m0.3-two-domain-smoke/` 命令与原始日志（或不可达/缺环境时的阻塞说明 + 本地替代证据）。
  - 验收：报告存在且可追溯（命令、时间、commit、结果或阻塞原因）。

## 4. 非目标

- 不实现调度器策略、队列、准入、弹性组（`003-scheduler-v1` 负责）。
- 不把 v0 聚合器绑定到具体 runtime：v0 只定义 schema、提供显式标注的合成事件夹具（用于管道单测），真实运行时埋点随 003 接入。
- 不做 E6 RL 指标（staleness/reward，仅预留 `inject_count` 等通用字段）与 E7 仿真器。
- 不伪造未采集数据：缺省一律 null 并在报告标注。

## 5. 验收总则

- `python3 -m py_compile experiments/bench/*.py` 通过。
- `python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` 全绿（无第三方依赖，Python 3.9）。
- 每个任务一个 commit，tasks.md 勾选，图记忆写 evidence（source 含 commit 与命令）。
