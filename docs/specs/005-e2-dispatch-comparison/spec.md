# 005 e2-dispatch-comparison — E2 混合负载调度对照与 runtime bench 事件生产

状态：closed（2026-12-25 完成；S5-Z 汇总见 tasks.md，图记忆 evidence-e2-dispatch-comparison-s5-4-20261225 / evidence-e2-dispatch-comparison-s5-z-20261225）
来源：`docs/specs/000-thesis-program/tasks.md` M2.1（E2 调度策略对照）+ 002 bench harness v0（缺 runtime 事件生产者）+ 003/004（`--dispatch-mode ring/cp1/adaptive` 已落地，004 冒烟给出单点对照）。
目的：把 E2「混合负载 goodput、TTFT P50/P99、长请求成功率」从概念表变成可复现的两域实测报告：补齐 coordinator trace → `bench-event-v1` 的运行时生产者与 trace 驱动的 HTTP 负载驱动器，再用同一 trace 对照 004 的三种派发模式，并诚实界定可测臂与不可测臂。

## 1. 问题

- 002 交付了 trace 生成、`bench-event-v1` schema、metrics/report 聚合，但没有任何 runtime producer；003/004 冒烟只有 curl 手写请求与 `summary.md` 手工摘要，未接入统一指标。
- coordinator 的 `RequestTrace` 不是 `bench-event-v1`，且其时间坐标有两处必须显式映射才不误导：
  - `prefill_accepted_elapsed_ms` 是 prefill 完成、首 token 被采出的时刻（近似 TTFT 终点）；
  - `first_token_elapsed_ms` 只在首个 decode step 返回后打点（对应第 2 个 token）；若直接当作 bench `first_token` 会把 TTFT 多算约 1 个 decode step。
- 无按 `arrival_ms` 排程的混合负载驱动器；到达并发、拒绝/错误处理、request_id 对齐（HTTP 响应 `id = hcp-completion-<N>` ↔ trace 字符串 id）都未实现。
- E2 计划四臂（静态大 ring / 仅 CP=1 池 / 池+固定 CP=2 / 池+自适应 CP）中，「池+固定 CP=2」是 004 明确的非目标（未实现）；且当前可用部署恰好是 N=2（Mac MPS + laptop CUDA），固定 CP=2 与整环 ring 同拓扑（都占全部 2 域、`cp_degree=2`），无法作为独立臂区分。
- 物理约束：两域链路（Tailscale 0.1–0.2 MB/s）下 ring 单请求约 1 分钟量级，样本量注定小；长 prompt 物理 ring 回退不可行（004 已记录）。

## 2. 用户与场景

| 场景 | 触发 | 期望 |
|---|---|---|
| S1 runtime 事件产出 | 一次 coordinator 运行（`--trace-jsonl`）+ 请求映射 | 一条命令把 trace 转成 `bench-event-v1`，`aggregate` 出 JSON/MD 报告；未采集字段不伪造 |
| S2 混合负载驱动 | `trace_gen` 生成的混合 trace + 预生成 prompt 文件 | 按到达时间并发发 HTTP 请求，收集响应与 request map；单请求超时/错误/被拒不影响其余 |
| S3 三臂对照 | 同一 trace（固定 seed）在两域上分别以 `--dispatch-mode ring` / `cp1` / `adaptive` 运行 | 各臂 metrics + 三臂对照表（goodput、TTFT P50/P99、long 接受/完成率、completed/rejected/error） |
| S4 诚实解读 | 论文与报告 | 写明 2 域下 ring ≡ 固定 CP=2、adaptive 预期 ≡ cp1（当所有请求单域可容纳）、小样本无统计显著性、时间源与对齐规则 |

## 3. 功能需求（FR）

- **FR-501 runtime trace → bench-event-v1 生产者**
  - `experiments/bench/runtime.py`：纯函数 `coord_trace_to_events(trace_records, coord_records, id_map=None) -> List[dict]`。
  - request_id 映射：优先 `id_map`（`request_map.jsonl`：trace 字符串 id ↔ coordinator 数字 id）；缺省按 `r{coord_id-1:05d}`；映射不到 trace 的 coordinator 记录跳过（不生成事件）。
  - 事件映射（单时钟 = coordinator 相对 ms；整体平移使最早 `arrival` 等于 trace 首条 `arrival_ms`；所有 `ts_ms` 必须 ≥ 0 且经 `validate_event`）：

    | coordinator trace 字段/状态 | bench 事件 |
    |---|---|
    | `enqueued_elapsed_ms` | `arrival` |
    | `group_state == "rejected"` 或 `reject_reason` 非空（注意被拒记录同时带 `error`） | `rejected` @ `completed_elapsed_ms`（0 则用 enqueued），`reason = reject_reason`；**不**再发 `error` |
    | `error` 非空且非 rejected | `error` @ `completed_elapsed_ms`，`error = ...` |
    | `group_formed_elapsed_ms` > 0 或 `prefill_accepted_elapsed_ms` > 0（非 rejected） | `admitted` @ formed（0 则 prefill_accepted） |
    | `prefill_accepted_elapsed_ms` > 0（非 rejected） | `first_token` @ `prefill_accepted_elapsed_ms`（**不**用 `first_token_elapsed_ms`） |
    | `finish_reason` 非空且无 `error`（非 rejected） | `finished` @ `completed_elapsed_ms`，`output_tokens = decode_steps + 1`（与 HTTP `usage.completion_tokens` 一致） |

  - 不输出 `prefill_start/prefill_end/decode_start/decode_end`（trace 无独立坐标）；不写 `bytes_in/bytes_out`（trace 只有设备 KV 预留/释放字节，不是线上传输字节；宁缺勿造，报告渲染 `n/a`）。
  - CLI：`python3 -m experiments.bench.cli runtime-events --trace ... --coord-trace ... --out ... [--map ...]`。
  - 验收：单测覆盖成功/拒绝/错误/映射缺省/时钟对齐/`output_tokens` 推导/负 ts 拒绝/全事件通过 `validate_event`；trace + 生成 events 经 `aggregate` 得到符合手工预期的指标。

- **FR-502 trace 驱动的 HTTP 混合负载驱动器**
  - `experiments/bench/driver.py`（Python 3.9 stdlib only）：`plan_schedule(trace_records) -> list`（按 `arrival_ms` 的发送计划）与 `parse_coord_request_id(response_obj) -> Optional[int]`（解析 `id="hcp-completion-N"`）为纯函数。
  - CLI：`python3 -m experiments.bench.cli drive --trace ... --base-url ... --prompt-dir ... --out-dir ... [--timeout-s 600] [--max-wall-s 900] [--dry-run]`。
  - 行为：按 `arrival_ms` 相对首请求的偏移并发投递 `/v1/completions`（`{"prompt", "max_tokens", "temperature": 0.0}`，与 004 冒烟请求体一致）；`prompt` 从 `prompt_<prompt_tokens>.txt` 读取，缺失即启动失败；记录每条响应（`http_code`、`coord_request_id`、`wall_ms`、`usage`、`finish_reason`、`driver_error`）到 `responses.jsonl`，并写 `request_map.jsonl`；HTTP 200 但 `finish_reason == "error"` 或 text 以 `[error:` 开头按失败记录，不中断其他请求；超时按 `--timeout-s` 记 `driver_error`。
  - 验收：`plan_schedule` 到达偏移与顺序单测；`parse_coord_request_id` 单测；prompt 缺失 fail-closed；`--dry-run` 只打印计划不发送；无真实服务也可测。

- **FR-503 E2 三臂对照脚本与对比表**
  - `experiments/bench/compare.py`（或 CLI 子命令 `compare-arms`）：读多份 bench report JSON + 臂名，输出对照 JSON/Markdown。字段：`counts.total/finished/error/rejected/completed_rate/long_total/long_acceptance_rate/long_completion_rate`、`throughput.goodput_per_s/slo_met/slo_violated`、`latency.ttft_ms.{count,p50,p99}`、`latency.tpot_ms.{count,p50,p99}`、`window_ms`、`meta.commit/data_source`；缺失渲染 `n/a`，不补算。
  - `scripts/run_e2_dispatch_compare.sh`（沿用 004 两域启停模板：Mac MPS + laptop GPU、动态握手容量、独立端口；`PHASE=all|ring|cp1|adaptive|compare`）：
    - 固定一份小规模混合 trace（seed 写入报告；短请求 + 相对长请求，均单域可容纳、`max_output` 小、总量在 ring 可接受墙钟内；`slo_*` 仅用于 goodput 定义）；
    - 为 trace 中出现的不同 `prompt_tokens` 预生成 `prompt_<n>.txt`；
    - 每臂启动一次服务（`--dispatch-mode <arm> --scheduling-policy fcfs --trace-jsonl raw/<arm>_trace.jsonl`）→ driver 运行 → 停服务 → `runtime-events` + `aggregate` 出 `raw/<arm>_bench_report.{json,md}`；
    - 三臂聚合后 `compare-arms` 出 `raw/e2_compare.{json,md}`。
  - 验收：`scripts/run_e2_dispatch_compare.sh` 两域实跑 exit 0（或诚实记录阻塞）；`reports/005-e2-dispatch-comparison/{cmd.txt,summary.md}` 含 commit、命令、指标表与诚实边界；`python3 -m unittest discover -s experiments/bench/tests` 全绿（含新单测）。

- **FR-504 文档同步与诚实边界**
  - `docs/METRICS.md` §8 更新：runtime producer 由 005 接入（记录转换规则与不伪造字段）；000 tasks M2.1 注记（2 域下固定 CP=2 ≡ ring；adaptive 在小负载预计 ≡ cp1）。
  - `reports/005-e2-dispatch-comparison/summary.md` 必须写明：
    1. 2 域部署下「池+固定 CP=2」与「静态大 ring」同拓扑（都占 2 域，`cp_degree=2`），本实验以 `ring` 表示该臂；
    2. 所测 trace 所有请求单域可容纳 → `adaptive` 与 `cp1` 预期等效（结构性预期，如实测不符则如实记录）；adaptive 的 ring 回退仍为模型级/单测证据（004 S4-5）；
    3. ring 臂受 Tailscale 0.1–0.2 MB/s 拖累、样本小，**无统计显著性声明**；统计推断留 E7 仿真/后续更大样本；
    4. TTFT 时间坐标映射（`prefill_accepted_elapsed_ms`）与事件对齐规则；client wall time 仅作旁证。

## 4. 非目标（明确不做）

- 不实现「池+固定 CP=2」的独立派发（004 非目标；N>2 或单域内 CP=2 分片不在本规格）。
- 不改 Rust 生产逻辑/协议/worker（发现明确 bug 应单独开任务并留记录）；不做新调度策略。
- 不做物理长 prompt（30k/100k+）ring 回退实跑；不做 E3 容量扫描、E4 带宽限速曲线、E5 同构基线、E7 仿真器（各里程碑另开规格）。
- 不做显著性检验/置信区间；不做流式 SSE 采集（`first_token` 取 coordinator trace）。

## 5. 验收总则

- Python：`python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` 全绿（不低于既有 31 tests）；新模块纯 stdlib / Python 3.9；`python3 -m py_compile` OK。
- 脚本：`bash -n scripts/run_e2_dispatch_compare.sh` OK；实跑产出报告且不伪造未采集字段。
- 每个任务一个 commit + tasks 勾选 + graph-memory 记 evidence（source 含 commit 与命令）。
- 报告含 commit、命令、指标表、诚实边界；未实证不写成结论。
