# METRICS — 异构调度实验指标字典与事件 schema

状态：v0（2026-12-24，`002-bench-harness-v0` / P0.3 交付物）
实现：[`experiments/bench/`](../experiments/bench/README.md)（纯 Python 3.9，零第三方依赖）
版本常量：事件 schema `bench-event-v1`，指标 schema `bench-metrics-v0`

本文件是 E1–E7 实验的字段级契约：trace 记录格式、事件日志格式、指标精确定义与报告模板。
所有字段名与 `experiments/bench/{trace_gen,schema,metrics,report}.py` 中的实现逐一对应；
修改实现必须先改本文件。

## 1. 诚实边界（强约束）

- **未采集字段一律输出 `null`，不估算、不插值、不伪造**。报告表渲染为 `n/a`。
- v0 聚合器不绑定具体 runtime：`bench-event-v1` 事件可由真实 worker、仿真器或测试夹具产出；
  夹具必须显式标记（见 §7），不得把 `data_source=synthetic-fixture` 的报告写入论文实测表格。
- 时间统一为**整数毫秒**（`ts_ms` / `arrival_ms`）；字节为 bytes；显存为 MB（`peak_mem_mb`）。
- 本字典只定义字段与公式；E1–E7 的数据来源随各实验实现（`003-scheduler-v1` 及后续 spec）。

## 2. Trace JSONL（`FR-201`）

每行一条请求记录（JSON 对象，`keys` 排序、紧凑分隔符、LF 换行，同配置+seed 字节一致）：

| 字段 | 类型 | 必填 | 含义 |
|---|---|---|---|
| `request_id` | string | 是 | 请求 ID，生成器输出 `r00000`… |
| `arrival_ms` | int | 是 | 到达时间戳（ms），非递减 |
| `kind` | string | 是 | `short` 或 `long` |
| `prompt_tokens` | int | 是 | 输入 token 数 |
| `max_output_tokens` | int | 是 | 输出 token 上限 |
| `slo_ttft_ms` | int | 否 | 长请求 TTFT SLO 阈值（仅 long 记录） |
| `slo_tpot_ms` | int | 否 | 长请求 TPOT SLO 阈值（仅 long 记录） |

生成模型（`TraceConfig`）：到达间隔服从指数分布（均值 `1000 / arrival_rate_per_s` ms，首条位于 `start_ms`），
`kind` 以概率 `long_ratio` 取 `long`；prompt / output token 在配置范围内均匀整数采样；
随机源仅 `random.Random(seed)`，消费顺序固定（到达 → kind → prompt → output）。

## 3. 事件 JSONL（`bench-event-v1`，`FR-202`）

### 3.1 必填字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `v` | string | 固定 `"bench-event-v1"`，不匹配即拒绝 |
| `ts_ms` | int ≥ 0 | 事件时间戳（ms） |
| `request_id` | string | 非空，对应 trace 记录 |
| `event` | string | 枚举见 §3.3 |

### 3.2 可选 payload（缺省即省略；不得为凑字段编造）

| 字段 | 类型 | 单位 | 说明 |
|---|---|---|---|
| `kind` | `"short"` \| `"long"` | — | 请求类别（冗余标注） |
| `domain` | string | — | 执行域标签，如 `mac-mps:0`、`laptop-cuda:0` |
| `tokens` | int ≥ 0 | tokens | 事件关联 token 数（如 prefill 的 prompt 数） |
| `prompt_tokens` | int ≥ 0 | tokens | 输入 token 数 |
| `output_tokens` | int ≥ 0 | tokens | 输出 token 数（`finished` 事件上用于 TPOT） |
| `bytes_in` | number ≥ 0 | bytes | 该请求接收的 KV / 线上字节（`finished` 上计和） |
| `bytes_out` | number ≥ 0 | bytes | 该请求发出的 KV / 线上字节（`finished` 上计和） |
| `peak_mem_mb` | number ≥ 0 | MB | 观测到的峰值设备显存 |
| `inject_count` | int ≥ 0 | 次 | 注入的对端块 / 探针计数（扰动实验，E4） |
| `error` | string | — | `error` 事件的错误信息 |
| `reason` | string | — | `rejected` 等事件的原因 |

校验规则：未知字段/未知 event/版本不符/类型错误（bool 不算 int）/负值/空 `request_id` 一律抛
`EventValidationError`；`load_events` 错误信息带 `path:行号`；`make_event` 跳过值为 `None` 的 payload。

### 3.3 事件枚举（10 种）

`arrival`、`admitted`、`rejected`、`prefill_start`、`prefill_end`、`first_token`、
`decode_start`、`decode_end`、`finished`、`error`

典型生命周期：

- 短请求：`arrival → admitted → prefill_start → prefill_end → first_token → decode_start → decode_end → finished`
- 被拒绝：`arrival → rejected`（`reason` 可选）
- 失败：`arrival → admitted → … → error`

## 4. 指标精确定义（`bench-metrics-v0`，`FR-203`）

输入：trace（JSONL）+ events（JSONL）。按 `request_id` 关联；trace 中每条记录是分母基准。
输出为一棵 JSON（字段如下），同时是报告渲染的数据源。

### 4.1 观测窗口 `window_ms`

```
ts_pool = {trace[i].arrival_ms} ∪ {event.ts_ms for all events}
window_ms = max(1, max(ts_pool) - min(ts_pool))      # 空输入时为 1
```

注意：不在 trace 中的事件（`notes.unmatched_events`）不进入任何请求统计，但其 `ts_ms` 计入窗口上界。

### 4.2 计数与比率（`counts`）

| 字段 | 定义 |
|---|---|
| `total` | trace 请求总数 |
| `finished` | 存在 `finished` 事件的请求数 |
| `error` | 存在 `error` 事件的请求数 |
| `rejected` | 存在 `rejected` 事件的请求数 |
| `completed_rate` | `finished / total`；`total == 0` 时为 `null` |
| `long_total` | trace 中 `kind == "long"` 的请求数 |
| `long_accepted` | 长请求中「存在 `admitted` 或 `finished` 事件」的数量 |
| `long_acceptance_rate` | `long_accepted / long_total`；`long_total == 0` 时为 `null` |
| `long_finished` | 长请求中存在 `finished` 事件的数量 |
| `long_completion_rate` | `long_finished / long_total`；`long_total == 0` 时为 `null` |

### 4.3 延迟分位（`latency.ttft_ms` / `latency.tpot_ms`）

每个统计块：`{count, mean, p50, p90, p99}`；空样本 `count=0` 且其余为 `null`。

**分位公式**（线性插值，`percentile(values, p)`）：样本升序排列为 \(x_0 \le \dots \le x_{n-1}\)，

```
rank = (n - 1) * p / 100
lo = floor(rank), hi = min(lo + 1, n - 1), frac = rank - lo
value = x_lo + (x_hi - x_lo) * frac          # p<=0 取 x_0；p>=100 取 x_{n-1}
```

**TTFT**：

- 到达时间 `arrival_ts` = 该请求首个 `arrival` 事件的 `ts_ms`；若没有 `arrival` 事件，回退 trace 的 `arrival_ms`（trace 必填）。
- `ttft_ms = first_token.ts_ms - arrival_ts`；按请求取首个 `first_token` 事件。
- 缺 `first_token` 事件的请求**不进入** TTFT 样本，`notes.ttft_excluded` 加 1（包括 rejected / error 请求）。

**TPOT**：

- 仅当请求存在 `first_token` 与 `finished` 事件且 `finished.output_tokens > 1` 时：
  `tpot_ms = (finished.ts_ms - first_token.ts_ms) / (output_tokens - 1)`。
- 其余请求（未完成、缺 `output_tokens`、`output_tokens <= 1`）不进入 TPOT 样本，`notes.tpot_excluded` 加 1。

### 4.4 SLO 与 goodput（`throughput`）

对每个 `finished` 请求：

- trace 记录提供 `slo_ttft_ms`：要求 TTFT 可计算且 `ttft_ms <= slo_ttft_ms`；
- trace 记录提供 `slo_tpot_ms`：要求 TPOT 可计算且 `tpot_ms <= slo_tpot_ms`；
- 未提供的 SLO 维度不约束；两个都未提供 → 视为满足。
- **fail-closed**：提供了阈值但对应指标为 `null`（无法评估）或超出阈值 → 记 `slo_violated`。
- 全部满足 → `slo_met`。

```
goodput_per_s = slo_met / (window_ms / 1000.0)
```

`throughput = {goodput_per_s, slo_met, slo_violated}`。空输入/全违约时 `goodput_per_s = 0.0`。

### 4.5 资源与字节（`resources`）

| 字段 | 定义 |
|---|---|
| `peak_mem_mb` | 关联到 trace 请求的全部事件中 `peak_mem_mb` 的最大值；从未采集则为 `null` |
| `bytes_in` | 仅对存在 `finished` 的请求，取其 `finished` 事件的 `bytes_in` 求和；无则为 `null` |
| `bytes_out` | 同上，对 `bytes_out` 求和 |
| `inject_count` | 关联到 trace 请求的全部事件中 `inject_count` 求和（含 rejected/error 请求事件）；无则为 `null` |

### 4.6 诊断计数（`notes`）

| 字段 | 定义 |
|---|---|
| `ttft_excluded` | 未进入 TTFT 样本的 trace 请求数 |
| `tpot_excluded` | 未进入 TPOT 样本的 trace 请求数 |
| `unmatched_events` | `request_id` 不在 trace 中的事件数（忽略除窗口外的所有统计） |

### 4.7 输出 JSON 结构

```json
{
  "schema_version": "bench-metrics-v0",
  "event_schema_version": "bench-event-v1",
  "window_ms": 1520,
  "counts": {"total": 4, "finished": 2, "error": 1, "rejected": 1,
             "completed_rate": 0.5,
             "long_total": 2, "long_accepted": 1, "long_acceptance_rate": 0.5,
             "long_finished": 1, "long_completion_rate": 0.5},
  "latency": {
    "ttft_ms": {"count": 2, "mean": 125.0, "p50": 125.0, "p90": 145.0, "p99": 149.5},
    "tpot_ms": {"count": 2, "mean": 36.25, "p50": 36.25, "p90": 47.25, "p99": 49.725}
  },
  "throughput": {"goodput_per_s": 1.3157894736842106, "slo_met": 2, "slo_violated": 0},
  "resources": {"peak_mem_mb": 1024.0, "bytes_in": 3000.0, "bytes_out": 2800.0, "inject_count": 3},
  "notes": {"ttft_excluded": 2, "tpot_excluded": 2, "unmatched_events": 0}
}
```

（数值取自 `experiments/bench/tests/test_bench.py::SAMPLE_TRACE/SAMPLE_EVENTS` 手工样例。）

## 5. E1–E7 → 指标字段映射

只列「观测什么 → 用哪些字段/事件」，不预填任何实验结论。所有实验对照臂需在同报告
`meta.params` / `meta.hardware` / `meta.model` 中固定并注明。

| 实验（000 plan §3） | 主要观测 | 映射到本字典的字段 / 事件 |
|---|---|---|
| **E1 正确性 gate** | logits/argmax 差、注入计数、负对照 | 正确性 diff 在实验脚本输出（非本字典字段）；传输入口/次数用 `resources.inject_count`、`finished` 事件的 `inject_count` 与 `bytes_in`/`bytes_out`；`notes.unmatched_events` 作对齐自检 |
| **E2 调度策略** | 混合负载 goodput、TTFT P50/P99、长请求成功率 | `throughput.goodput_per_s`、`throughput.slo_met/slo_violated`、`latency.ttft_ms.{p50,p99}`、`counts.long_acceptance_rate`、`counts.long_completion_rate`、`counts.completed_rate`；trace 需带 `slo_ttft_ms`/`slo_tpot_ms` |
| **E3 容量边界** | 成功率、峰值显存 vs 模型 | `counts.completed_rate`、`counts.long_completion_rate`、`counts.error`、`counts.rejected`、`resources.peak_mem_mb`；扫描维度（域数/上下文长度/模型）写入 `meta.params` |
| **E4 开销分解** | 传输字节、阶段耗时、CP 阈值曲线 | `resources.bytes_in/bytes_out`、`resources.inject_count`、`latency.tpot_ms.*`；阶段耗时由事件时间戳差计算（`prefill_end.ts_ms - prefill_start.ts_ms` 等），在分析脚本按事件枚举抽取 |
| **E5 同构基线** | 最强单域 / 同构多卡 TP 同负载对照 | 与 E2 相同字段；`meta.hardware`/`meta.model`/`meta.params` 标注臂别；不可得时以归档证据边界说明 |
| **E6 RL 调度** | samples/s、learner 利用率、staleness 分布、reward–steps | v0 仅通用字段：`counts`、`throughput`、`resources.inject_count`；`samples/s` 可由 `counts.finished / (window_ms/1000)` 近似；staleness/reward 属非目标（随 `007-rl-scheduling` 扩展 schema，版本号递增） |
| **E7 仿真 sweep** | 策略空间全景 + 与 2 节点实测误差 | 复用全部字段；仿真器输出同为 `bench-event-v1` JSONL，报告 `meta.data_source` 填 `simulator:<name>`，实测与仿真分别出报告再对比 |

## 6. 报告模板（`FR-204`）

`write_report(metrics, meta, artifacts, out_json, out_md)` 同时产出：

- **JSON**：`{"meta": {...}, "artifacts": [{"path", "sha256"}, ...], "metrics": {...}}`（`indent=2, sort_keys=True`）
- **Markdown** 结构固定：

```markdown
# Bench report

Metrics schema: `bench-metrics-v0`

## Metadata

| key | value |
|---|---|
| generated_at | 2026-12-24T00:00:00Z |
| commit | <git HEAD 或 unknown> |
| command | python3 -m experiments.bench.cli aggregate ... |
| model | <模型标识> |
| hardware | <硬件/域描述> |
| data_source | runtime:<producer> / simulator:<name> / synthetic-fixture |
| <extra meta key> | ... |
| params.<name> | ... |

## Metrics

| metric | value |
|---|---|
| window_ms | ... |
| counts.total | ... |
| ...（§4.7 全部叶子字段，逐行）... | |

## Artifacts

| path | sha256 |
|---|---|
| trace.jsonl | <hex> |
| events.jsonl | <hex> |
```

- 元数据头固定顺序：`generated_at`、`commit`、`command`、`model`、`hardware`、`data_source`，
  其后为额外 key（`--meta k=v`），最后 `params.*`（`--meta param.k=v`）。
- `generated_at` 为 UTC ISO-8601（`YYYY-MM-DDTHH:MM:SSZ`）；`commit` 取 `git rev-parse HEAD`，失败记 `unknown`；
  `command` 为逻辑调用命令 `python3 -m experiments.bench.cli <args>`。
- `artifacts` 至少包含输入的 `trace` 与 `events` 文件，SHA-256 由 `sha256_file`（`hashlib.sha256` 流式读取）计算。
- 浮点渲染 `.3f`；`None` 渲染 `n/a`；布尔渲染 `true`/`false`。

## 7. 合成夹具（只用于管道测试/演示）

`experiments/bench/synth.py::synthesize_events` 提供确定性合成事件（`arrival/admitted/rejected/
prefill_start/prefill_end/first_token/decode_start/decode_end/finished/error`），
并支持可配置的 `reject_ratio`、`error_ratio`、每 token 解码耗时等。

- 其输出**不是运行时测量**；`cli.py demo` 生成的报告强制标注 `data_source=synthetic-fixture`、`model=none`、`hardware=none`。
- 单元测试用其验证管道；论文与实验报告禁止引用合成夹具数值作为结果。
- 真实运行时埋点由 005 的 runtime producer 接入（`experiments/bench/runtime.py`，见 §8.1）；各 producer 在 `meta.data_source` 标明来源。

## 8. v0 非目标与后续

- 不做分窗时序/时间序列聚合（v0 为整窗单一聚合；E2/E5 曲线与 E7 sweep 后续扩展）。
- 不做端到端 vLLM / worker 自动埋点（003 控制面已完成；005 只接 coordinator trace，worker 侧无独立 bench 事件）。
- 不做 RL 专属指标（staleness、reward；007）。
- 不做显著性检验与置信区间（分析脚本按论文需要另做，原始数据仍在 JSONL/JSON）。

### 8.1 runtime producer（005-e2-dispatch-comparison 接入，FR-501/502/503）

`experiments/bench/runtime.py`（CLI `runtime-events`）把 coordinator `--trace-jsonl` 的 `RequestTrace` 转成 `bench-event-v1`；`--map` 使用 driver 的 `request_map.jsonl`（trace id ↔ coordinator id），缺省按 `r{coord_id-1:05d}`，显式 map 未命中即跳过（不回退缺省公式）。`experiments/bench/driver.py`（CLI `drive`）按 trace `arrival_ms` 并发投递 HTTP `/v1/completions`，落 `responses.jsonl` / `request_map.jsonl` / `drive_summary.json`；`experiments/bench/compare.py`（CLI `compare-arms`）读取多份 bench report 输出 `bench-compare-v0` 对照 JSON/Markdown（缺失字段渲染 `n/a`，不补算）。

转换规则（单时钟 = coordinator 相对 ms；整体平移 `offset = min(trace arrival_ms) − min(matched enqueued_elapsed_ms)` 使最早 arrival 等于 trace 首条 `arrival_ms`；全部 `ts_ms ≥ 0` 且经 `validate_event`）：

| coordinator trace 字段 / 状态 | bench 事件 |
|---|---|
| `enqueued_elapsed_ms` | `arrival`（附 trace 的 `kind` / `prompt_tokens`） |
| `group_state == "rejected"` 或 `reject_reason` 非空 | `rejected` @ `completed_elapsed_ms`（≤0 回退 enqueued），`reason = reject_reason or "rejected"`；**不**再发 `error` |
| 非 rejected 且 `error` 非空 | `error` @ `completed_elapsed_ms` |
| 非 rejected 且 `group_formed_elapsed_ms` > 0 或 `prefill_accepted_elapsed_ms` > 0 | `admitted` @ formed（0 则回退 prefill_accepted） |
| 非 rejected 且 `prefill_accepted_elapsed_ms` > 0 | `first_token` @ `prefill_accepted_elapsed_ms`（**不**用 `first_token_elapsed_ms`：后者在首个 decode step 后打点、对应第 2 个 token，会多算 1 个 decode step） |
| 非 rejected 且无 `error` 且 `finish_reason` 非空 | `finished` @ `completed_elapsed_ms`，`output_tokens = decode_steps + 1`（与 HTTP `usage.completion_tokens` 一致） |

不伪造规则（宁缺勿造）：

- 不输出 `prefill_start/prefill_end/decode_start/decode_end`（trace 无独立阶段坐标）；
- 不写 `bytes_in/bytes_out`（trace 的 reserved/released bytes 是设备 KV 预留/释放，不是线上传输字节），不写 `peak_mem_mb` / `inject_count`；聚合报告中 `resources.*` 渲染 `n/a`；
- `arrival` 事件取 coordinator `enqueued_elapsed_ms`（入队时刻）：coordinator 协作循环在入队前的等待**不计入 TTFT**，但体现在 driver `responses.jsonl` 的 `wall_ms` 与 `window_ms`（窗口含 trace `arrival_ms`）；client wall 仅作旁证；
- 映射不到 trace 的 coordinator 记录跳过；被拒请求只记 `rejected` 不计 `error`；`notes.unmatched_events` / `ttft_excluded` / `tpot_excluded` 如实统计；
- 005 首份实测（2 域三臂 ring/cp1/adaptive）：`reports/005-e2-dispatch-comparison/summary.md`。

## 9. E4 开销分解与带宽敏感口径（006-e4-overhead-bandwidth）

`experiments/bench/overhead.py`（CLI `overhead`）与 `experiments/bench/wire.py` 定义 E4 口径（schema `e4-overhead-v0`，纯 Python 3.9 stdlib）；首份实测报告 `reports/006-e4-overhead-bandwidth/summary.md`（脚本 `scripts/run_e4_overhead_analysis.sh`，复用 005 S5-4 ring raw）。

### 9.1 字节与阶段证据来源

- E4 的传输字节只来自 ring worker 日志的 `[ring_attention] round R layer L: received micro_block i/k, B bytes` 与紧随的 `Phase 2 summary: M micro blocks, avg recv=Xms, avg compute=Yms, recv/compute=Zx` 两行配对（`parse_ring_worker_log`）；新 block 以 layer 回绕切分，悬空/层号异常/层数不等于 `layers` fail-closed。worker 日志无 `request_id`，按 block 顺序对齐已完成且非 rejected 的请求（`request_id` 升序）。
- `bench-event-v1` 的 `bytes_in/bytes_out` 继续缺省/`null`（与 §8.1 不伪造规则一致）；reserved/released bytes 是设备 KV 预留/释放，不是线上字节。
- 汇总口径（`summarize_ring_blocks`）：`bytes_recv_total = Σ bytes×micro_blocks`；`recv_ms_total` / `compute_ms_total` 同加权；`recv_compute_ratio_total = recv/compute`（compute=0 → `null`）；`compute_share = compute/(recv+compute)`；并保留逐层分布（`recv_ms_layer_min/median/max`、`peak_recv_layer`、`compute_ms_layer_*`）与 `layer_events`（JSON）。
- 阶段分解（`phase_breakdown`）：`admit_ms = group_formed − enqueued`、`prefill_ms = prefill_accepted − formed`、`decode_ms = completed − prefill_accepted`、`total_ms = completed − enqueued`；0/缺坐标为 `null` 不补算，负差值 fail-closed。注意：后序请求的 `admit_ms` 含 ring 串行占满两域时的排队等待（enqueued→formed），不是传输开销。

### 9.2 GQA wire 模型

- 紧凑布局：`bytes_per_token_per_layer_kv = 2 × kv_heads × head_dim × elem_bytes`（Qwen2-0.5B bf16：`2×2×64×2 = 512` B）。
- 膨胀因子：`gqa_wire_expansion = heads / kv_heads`（14/2 = 7，必须整除否则 fail-closed）；展开后每 token 每层 `512 × 7 = 3584` B。`check_wire_for_block` 用 `observed_per_layer / 3584` 反推 `peer_tokens`（必须为正整数，否则 `expanded_matches=false`），并给 `compact_model = peer_tokens × 512`；`two_worker_chunk_sum` 校验两 worker 推断 `peer_tokens` 之和 == trace `prompt_tokens`。
- decode 单步字节为模型推导（worker 日志只有 `StationaryDecode` sends/recvs 计数，无逐层 bytes）：每域拥有 `layers/2` 层，`12 × 3584 = 43008` B/域/step（紧凑 `12 × 512 = 6144` B），不声称实测。

### 9.3 带宽标定、扫描与 crossover（模型口径）

- 标定（`calibrate_bandwidth`）：样本为 worker 逐层回执 `(bytes×micro_blocks, recv_ms×micro_blocks)`；`avg recv=0.00ms` 的舍入层无带宽信息，从拟合剔除并计数 `excluded_non_positive_samples`（不补值）。过原点最小二乘 `V = Σb² / Σ(b·t_s)`，输出 `kbytes_per_s`（10³ B/s，注意非 KiB/s）、`aggregate_kbytes_per_s = Σb/Σt_s`、`median_point_kbytes_per_s`、逐点 `points_kbytes_per_s` 及相对误差。
- 预测（`predict_ring_ms`）：`pred_ms = bytes_total / bytes_per_s × 1000 + compute_ms_total`；每请求取 bottleneck worker（`bytes_recv_total` 最大）。`sweep_bandwidth` 默认扫描 `[50, 100, 150, 200, 500, 1000, 10000, 100000]` kB/s，输出展开与紧凑（`observed/7`）两条曲线。
- crossover（`crossover_bandwidth_kbytes_per_s`）：对 CP=1 prefill baseline（`cp1_trace.jsonl` 的 `formed→prefill_accepted`）解 `bytes/bw + compute == baseline`；`baseline <= compute` 返回 `null`（无有限解）；`bytes_total <= 0` fail-closed。
- 边界：扫描曲线是实测点标定的线性解析模型，不是物理限速注入（dnctl/pfctl/tc 需 root）；样本仅 005 单次 ring run（4 请求 × 2 worker × 24 层，Qwen2-0.5B 几何），无多 run 重复/显著性检验；不把模型曲线写成实测结论；零 Rust 改动（GQA 紧凑 wire 仅为影响评估）。

## 10. E3 容量边界口径（008-e3-capacity-scan）

`experiments/bench/capacity.py`（CLI `capacity-scan` / `capacity-check`）定义 E3 准入容量口径（schema `e3-capacity-v0` / `e3-checks-v0`，纯 Python 3.9 stdlib）；脚本 `scripts/run_e3_capacity_scan.sh`（`PHASE=model|probe|analyze|all`）；首份报告 `reports/008-e3-capacity-scan/summary.md`。参数来源 `docs/CAPACITY_MODEL.md` 与 `rust/src/distributed/admission.rs::KvGeometry`；零 Rust 改动（Python 同构复算 + 真实 coordinator 日志逐行核对）。

### 10.1 单位、几何与预算

- 1 MiB = 1,048,576 字节（只允许 2 的幂 MiB；不要与 `kB=10³ B/s` 混用）；`raw_capacity_bytes(raw_mb) = raw_mb × 1 MiB`；`workspace_bytes(reserve_mb) = reserve_mb × 1 MiB`；`kv_budget_bytes = max(0, raw_bytes − workspace_bytes)`。
- `bytes_per_token_per_layer = 2 × kv_heads × head_dim × elem_bytes`（Qwen2-0.5B bf16：`2×2×64×2 = 512` B；层总量 `layers × 512 = 12288` B/token）。
- `worker_tickets_mib(raw_mb, reserve_mb) = max(0, raw_mb − reserve_mb)`：coordinator 握手后以 `[coordinator] worker capacities after N MiB activation reserve: [...] MiB` 打印的 tickets（用于 capacity-aware 分片与冻结 decode 调度）。

### 10.2 分片与账本

- `plan_chunk_sizes(prompt_tokens, domains, capacity_aware, tickets)`：均分 `ceil(prompt/domains)`（末域承接余数）或 capacity-aware 最大余数法（与 `rust/src/capacity.rs::allocate_by_capacity` 同构：`floor(prompt×c/total)`、每域 ≥1、缺额按 `(prompt×c) % total` 降序补、超限从最大块减）；任何域 0 token fail-closed。
- 冻结 decode 账本 `frozen_assignee_sequence(tickets, request_id, total_units)`（`total_units = max_tokens × layers`；`counts[d] = floor(total_units×tickets[d]/total)` + 余数补额；平滑加权轮询、同分取小域号；`phase = request_id % total_units`）与 `service_layer_capacities_sd(...)`：`layer_capacity[d][l] = chunk_sizes[d] + owned[d][l] + headroom[d]`（headroom 仅 continuation keep_kv 预留，普通请求 0）；`d_kv[d] = counts[d] × bptpl`。standalone：`standalone_layer_capacities = [prompt + max_tokens] × layers`。
- 准入 `evaluate_demand(...)`（同构 `admission.rs`）：逐域 `p_kv[d] = layers×chunk[d]×bptpl`、`d_kv[d]` 由 layer_capacities 求差、`required = p_kv + d_kv`；判定 `active_kv_bytes[d] + required + workspace <= raw_capacity_bytes[d]`；任一域超限整体拒绝（`CapacityExceeded`；CP=1 包装为 `capacity: no single domain fits request: ...`）。

### 10.3 扫描输出与 ceilings

- `capacity-scan` 默认 contexts `[1024, 2048, 4096, 8192, 16384, 30000, 32768, 65536, 131072, 200000, 262144, 524288, 600000, 1048576]`，默认 raw `[8192, 6505]` MiB（005 动态握手基线）与 reserve 1536 MiB；每 context 输出 CP=1 最佳域、CP=2 ring 均分、CP=2 ring capacity-aware 的逐域 `p_kv/d_kv/total_kv/workspace/verdict` 与 `beyond_model_context = (n > 131072)`（仅标注，不改 verdict）。`--source` 仅写入 `meta.source`（`model` / `measured_handshake`）。
- `ceilings`：单域 CP=1 解析式 `floor((raw_d×1MiB − reserve×1MiB)/(layers×bptpl)) − max_tokens`；ring 最大 prompt 用二分解 `evaluate_demand`（均分与 capacity-aware 各一）；`aggregate_budget_bytes = Σ max(0, raw_d−reserve)×1 MiB` 及 `aggregate_ratio_ring_*_over_cp1`。
- `ledger_concurrency`（context=1024/30000）：每域同长度并发上界 `floor(budget_bytes / total_kv_request)` 与 `floor(raw_bytes / total_kv_request)` 两口径；**账本并发 ≠ 实现并发上限**（CP=1 每域互斥 1 个请求；ring 单组占两域，当前实现每域同时 1 个请求）。
- 2026-12-25 基线（raw=[8192,6505]，reserve 1536）：CP=1 ceiling=567,977；ring 均分 848,041（1.4931×）；ring capacity-aware 991,998（1.7465×）；`measured_handshake`（动态握手，raw 随 domain1 空闲显存波动；S8-3x 终跑 raw=[8192,6587]）为 567,977 / 862,037 / 998,996（1.7589×）。

### 10.4 日志核对（`capacity-check`）

- 解析 coordinator 三类行：`worker capacities after N MiB activation reserve: [...] MiB`、`(standalone|service) request R [domain D] KV byte admission: p_kv=[...] d_kv=[...] workspace=[...] active=[...] total_kv=[...] bytes_per_token_per_layer=512 status=...`、`request R rejected: capacity: no single domain fits request: KV admission domain D: active=... + required_kv=... + workspace=... > capacity=... bytes`；其他行计 `unparsed_admission_lines`（不崩）。
- `check_admission_log` 复算 `bptpl`/`workspace`/数组长度/`total_kv=p_kv+d_kv`；standalone 反推 prompt=`p_kv/(layers×bptpl)` 与 max_tokens=`d_kv/(layers×bptpl)`，service 反推 chunks 并按 even/aware 与 SD 账本核对 `d_kv`；rejection 核对域号/`required`/`workspace`/`capacity=raw×1MiB` 与拒绝正当性；`prompts`/`rejected_prompts` 按日志出现序消费（probe 日志按 `coord_request_id` 升序传入）；缺 raw 记 skipped 不伪造；`mismatches>0` 非零退出（fail-closed）。
- 2026-12-25 基线（S8-3x 终跑）：004-cp1（4）+ 005-cp1/ring/adaptive（各 5）+ probe（8，7 admission + 1 capacities）= 27 条，`mismatches=0 skipped=0 unparsed=0`。

### 10.5 三类墙与物理探针协议

- 三类墙分开写、不混用：**准入账本墙**（模型级 ceilings 56.8 万 / 99.2 万 tokens）≫ **模型上下文墙**（`context_limit = 131072`，Qwen2-0.5B `max_position_embeddings`）≫ **物理可达墙**（实测探针）。
- 物理探针（`PHASE=probe`；两域 Mac MPS worker0 + laptop RTX 4060 CUDA worker1；`--dispatch-mode cp1 --scheduling-policy fcfs`；`RESERVE=1536`）：`PROBE_LENGTHS`（默认 `512 1024 2048 4096`，上限 131072）顺序单请求（可选 `PROBE_CONCURRENCY=2` 并发对），`max_tokens=1`（`tokenizer.json` + `gen_prompt` 生成长度精确的 prompt），单档 `PROBE_TIMEOUT_S`（默认 300s）；每档记录 HTTP code、`finish_reason`、usage、`wall_ms`、trace `prefill_ms = prefill_accepted − group_formed` 与 `decode_ms = completed − prefill_accepted`、coordinator 准入行（`p_kv/d_kv/total/status`）、worker0 RSS（`ps -o rss=`）、laptop GPU used（`nvidia-smi`，不可得记 n/a）、服务存活（`/health`）；任一档超时/崩溃/连接断开/非 200/`finish_reason=error`/prompt token 数不符 → 记 `failure` 并停止后续档位（不重试不隐藏）。
- 动态握手：`GET /workers` 的 raw capacity 写入 `raw/e3_probe_workers.json` 并用于 `--source measured_handshake` 重算对照（domain1 随 GPU 空闲显存波动；不替代默认口径）。
- 2026-12-25 实测基线（S8-3x 扩展 ladder，raw=[8192,6587]，reserve 1536，timeout 420s）：7/7 成功（512…32,768，单次 CP=1 / max_tokens=1，服务每档后存活）；prefill 5,183 → 8,745 → 17,444 → 34,898 → 71,465 → 160,591 → 358,898 ms（近似逐档翻倍）；最高档 32,768：prefill 358.9s / decode 0.87s / wall 359.8s，admission accepted d0（p_kv=402,653,184 B = 24×32768×512）。
- 诚实边界（详见 spec 008 §4 与报告 §5.3）：零 Rust 改动；超过探针最高档不写物理成功率（模型口径；S8-3x 实测至 32,768 单请求，不外推批量/并发/ring）；仅 Qwen2-0.5B 两域 CP=1 探针（不跑 7B/3B、不跑 CP=2 ring 物理）；单次扫描无统计显著性/无限速注入/无抢占驱逐分页；历史 phase3 归档仅作边界引用不当 E3 实测；`beyond_model_context=true` 仅为准入账本结果（不代表模型可处理）。

## 11. E5 同构基线口径（009-e5-homogeneous-baseline）

`scripts/run_e5_homogeneous_baseline.sh`（`PHASE=audit|smoke|single|homog|analyze|all`，`SKIP_AUDIT=1` / `SKIP_SINGLE=1` / `SKIP_HOMOG=1` 复用已有 raw）定义 E5 口径（schema `e5-audit-v0` / `e5-single-meta-v0` / `e5-single-blocked-v0` / `e5-homog-meta-v0` / `e5-homog-blocked-v0`）；首份报告 `reports/009-e5-homogeneous-baseline/summary.md`；零 Rust 改动（复用 005 `experiments.bench.cli` 的 `gen-trace / drive / runtime-events / aggregate`）。

### 11.1 字段口径与三约束

- 字段与 E2 完全相同（§8）：`counts / throughput.goodput_per_s / throughput.slo_met / latency.ttft_ms{p50,p99,…} / latency.tpot_ms / window_ms / notes{unmatched_events,ttft_excluded,tpot_excluded}`；`meta.hardware/model/params` 标注臂别（`arm=single|homog`、`param.dispatch_mode`、`param.num_domains`、`param.seed`、`param.reserve_mb`、`param.precision=bf16`、`host`、`device`）。
- 三约束：**同负载**（005 E2 默认 trace 原样复用：`TRACE_SEED=7, NUM_REQUESTS=4, LONG_RATIO=0.34, SHORT_PROMPT 32-48 / LONG_PROMPT 96-128, SHORT/LONG_OUTPUT 2, ARRIVAL_RATE_PER_S=1.0, START_MS=0, fcfs, reserve 1536 MiB`；`raw/e5_trace.jsonl` sha256 `61c6a6cc…` 与 005 `e2_trace.jsonl` 一致，`e5_single_meta.json` 记 `matches_005_default_trace`）、**同模型**（`Qwen2-0.5B`；不跑 7B/3B 物理）、**同精度**（bf16，`ModelWeights::from_dir` keep_original_dtype=true）。
- 端口 `29910–29912/18192`（与 005/008 不冲突）；`raw/` 被 `.gitignore:10`（`reports/**/raw/`）忽略，入库产物为 `summary.md` + `cmd.txt`。

### 11.2 后端可达性口径（FR-901）

- 审计 JSON（`e5-audit-v0`）：`hosts[]`（name/backend/host/status/device/model_present/model_0_5b/binary_present/git_head/error/smoke）、`archived_evidence`、`summary{by_backend, restored_backends, three_of_four}`。
- `status ∈ {restored, blocked:<reason>, archived}`；`restored` ⇔ ssh 可达（`BatchMode=yes ConnectTimeout=6`，仅只读命令）且设备存在 且 `config.json` 存在 且 release 二进制存在；`blocked:<reason>` ∈ `ssh_timeout / ssh_auth / ssh_unreachable / no_device / model_missing / binary_missing / model_mismatch / smoke_failed`；无主机（NPU）→ `archived`（归档路径只作边界引用，不当 E5 实测）。
- `PHASE=smoke`：对 restored 的 ssh CUDA/HIP 主机跑 `--infer-model-dir <model> --infer-prompt Hello --infer-max-tokens 2`（timeout 180s）；失败改 `blocked:smoke_failed` 且不重试。
- 3/4 后端口径：`three_of_four = |restored_backends ∩ {mps, cuda, hip}| ≥ 3`。2026-12-25 基线：restored = cuda（white 4090 / laptop 4060）+ hip（pearl gfx1200）+ mps（local-mac）；npu archived；sd-1/sd-2 `blocked:ssh_timeout`、a100-4x `blocked:ssh_auth`（且仅 7B → `model_0_5b=false`）；smoke 三主机 ok（white 4439 ms / laptop 3908 ms / pearl 6963 ms）。

### 11.3 最强单域基线（FR-902）与同构多卡边界（FR-903）

- `PHASE=single`：按序尝试 white（git remote origin 同步源码 → `cargo build --release --features tch-backend` → 同机 coordinator + 1 worker，`--num-domains 1 --dispatch-mode cp1 --scheduling-policy fcfs`）→ 回退 laptop（005-era snapshot worker `/tmp/hcp-m0.3-src` + 本地 Mac coordinator 单域）；全败写 `e5-single-blocked-v0`（attempts + checked_at，不伪造）。回退路径已在开发期实测验证（详见 graph evidence），正式报告只列主路径结果。
- 2026-12-25 基线（white RTX 4090，n=1）：goodput 1.9259/s，TTFT p50 24.50 / p99 186.14 ms，TPOT p50 13.00 / p99 20.76 ms，completed 4/4，slo_met 4/4，window_ms 2077；capacity 22406 / effective 20870 MiB（reserve 1536）；同脚本改前另一次 run goodput 1.9831（run-to-run 波动已记录，正文只引用单次观测值）。
- `PHASE=homog`：从 audit 依次检查 sd-1/sd-2/a100-4x（非 restored → `blocked:<reason>`；`model_0_5b=false` → `model_mismatch`）；可达时同机 coordinator + 2 worker（cuda:0/cuda:1，`--num-domains 2 --dispatch-mode ring`）同 trace 驱动；全败写 `e5-homog-blocked-v0`（hosts_checked/attempts/archived_reference/archived_note，不重试刷结果）。2026-12-25：blocked（sd-1/sd-2 ssh_timeout、a100-4x ssh_auth + 7B）；归档引用 `docs/A100_VALIDATION_REPORT.md`（2026-06-13 4×A100 7B 仅证明同构多卡可行，不当 E5 性能实测）。

### 11.4 诚实边界与对照规则

- 不同硬件只作同负载**描述性并列**，不写因果：E5 single 为单卡 RTX 4090（white，24564 MiB，同机 coordinator+worker）vs E2 两域 Mac MPS + laptop RTX 4060 Laptop 8 GB（经 Tailscale）——硬件/拓扑/显存/网络均不同；n=1 无显著性/无置信区间。
- 005 E2 对照臂（同 trace，读 `reports/005-e2-dispatch-comparison/raw/<arm>_bench_report.json`，hardware `mac-mps:0+laptop-cuda:0`）：cp1 goodput 0.5549/s（TTFT p50 1570.00 ms，slo_met 3）、ring 0.0199/s（39460.00 ms，2）、adaptive 0.8755/s（934.00 ms，4）；4/4 finished。
- 非目标（spec 009 §4）：不跑 7B/3B 物理、不尝试 NPU 硬件恢复、不改 `harness/infra.yaml`、不做显著性重复、不做 E7 仿真器/RL 调度。

## 12. E7 仿真口径（010-e7-simulator）

`scripts/run_e7_simulator.sh`（`PHASE=calibrate|validate|sweep|analyze|all`，`SKIP_CALIBRATE=1` / `SKIP_VALIDATE=1` / `SKIP_SWEEP=1` / `SKIP_ANALYZE=1` 复用已有 raw）定义 E7 离散事件调度仿真器口径（schema `e7-calibration-v0` / `e7-validation-v0` / `e7-sweep-v0`；`python3 -m sim.cli run` 另出 `e7-sim-v0`）；首份报告 `reports/010-e7-simulator/summary.md`；零 Rust 改动（纯 Python 3.9 stdlib，`sim/`），`raw/` 被 `.gitignore`（`reports/**/raw/`）忽略，入库产物为 `summary.md` + `cmd.txt`。全部仿真输出为**模型级**（`data_source=simulator:e7-discrete-event`），不是物理实测，不得写成实测结论。

### 12.1 校准参数口径（FR-1001，`e7-calibration-v0`）

- `profiles` = CP=1 per-request 实测拟合：`prefill_ms = intercept_ms + ms_per_token × prompt_tokens`（样本 <2 走 `origin_single_point`；intercept 允许为负，引擎 clamp 到 `MIN_PREFILL_MS=1.0`）；`decode_ms_per_step = median(decode_ms / max(1, output_tokens − 1))`。2026-12-25 基线（raw 6 个来源：005 cp1 ×3、009 single ×2、006 e4_overhead ×1，均记相对路径 + sha256）：

| profile | backend | fit | n | intercept_ms | ms_per_token | decode_ms_per_step | capacity_mb | effective_capacity_mb | mean/max abs_err_ms |
|---|---|---|---|---|---|---|---|---|---|
| laptop-4060 | cuda | origin_single_point | 1 | 0.0 | 37.763158 | 972.0 | 6485 | 4949 | 0 / 0 |
| mac-mps | mps | least_squares | 3 | 475.1447 | 8.274658 | 387.0 | 8192 | 6656 | 251.44 / 377.16 |
| white-4090 | cuda | least_squares | 4 | -38.8612 | 1.455792 | 13.0 | 22406 | 20870 | 40.315 / 80.63 |

- `ring`（006 标定 + GQA wire）：layers=24，`wire_bytes_per_token_per_layer=3584`（GQA 扩展 ×7），`effective_bandwidth_kbytes_per_s=145.438`（n=186），`prefill_compute_ms=57.515`（n=8），`decode_compute_ms=null`（006 未导出；引擎按 0）；`bytes_per_token_per_layer_kv=512`。
- `capacity`（008）：`bytes_per_token=12288`、`bytes_per_token_per_layer=512`、`layers=24`、`reserve_mb=1536`、`demand_formula=(prompt_tokens + max_output_tokens) * bytes_per_token`。
- 缺失 raw 记 `skipped`（`warnings` 同理），不抛异常、不伪造参数。

### 12.2 2 节点验证误差口径（FR-1003，`e7-validation-v0`）

- 4 臂：`cp1` / `ring` / `adaptive`（对 005 实测三臂；trace sha256 `61c6a6cc…` 必须一致，否则 skipped）+ `single_4090`（对 009 single 实测）。
- 误差字段 9 项（dot 路径）：`window_ms`、`throughput.goodput_per_s`、`throughput.slo_met`、`latency.ttft_ms.p50`、`latency.ttft_ms.p99`、`latency.tpot_ms.p50`、`counts.finished`、`counts.rejected`、`counts.long_accepted`；每项 `{sim, measured, signed_err, abs_err, rel_err_pct}`（measured=0 时 `rel_err_pct=null`）；另有 `per_request[]`（TTFT/TPOT 逐请求误差）与 `self_consistency`。
- 2026-12-25 基线相对误差（sim vs measured；如实，未调参）：

| arm | window_ms | goodput/s | TTFT p50 | TTFT p99 | TPOT p50 | slo_met | finished | self_consistency |
|---|---|---|---|---|---|---|---|---|
| adaptive | 28.61% | 22.24% | 72.81% | 149.16% | 27.12% | 0.00%（4 vs 4） | 0.00%（4/4） | false |
| cp1 | 8.69% | 22.67% | 2.80% | 19.41% | 43.05% | 33.33%（4 vs 3） | 0.00%（4/4） | false |
| ring | 2.55% | 2.62% | 92.56% | 57.00% | 89.72% | 0.00%（2 vs 2） | 0.00%（4/4） | false |
| single_4090 | 1.40% | 1.42% | 161.22% | 38.82% | 0.00% | 0.00%（4 vs 4） | 0.00%（4/4） | true |

- `self_consistency=true` 仅 `single_4090`（white-4090 profile 与 009 single 同源同 trace 拟合）——只验引擎/模型自洽，不是样本外精度；`rejected` 全臂 0 vs 0（rel 为 null）。

### 12.3 五维 sweep 与策略对照口径（FR-1004，`e7-sweep-v0`）

- 网格（单轴变化、其余保持 base）：`workers {1,2,4,8}` × `hetero {1.0,2.0,4.0,8.0}`（4 worker 中最后一个 `speed_scale`）× `bandwidth {50,145.438,500,1500,5000,50000} kB/s` × `long_ratio {0.0,0.25,0.5,0.75,1.0}`（同 seed 重新生成 trace）× `quota {1,2,4}`（`slots_per_worker`），每点 dispatch ∈ `{cp1, adaptive, ring}` × policy `fcfs` → 66 点；`policy_table` = base 场景 × policy `{fcfs, capacity-greedy, slo-aware}` × dispatch `{cp1, adaptive}` = 6 行。
- base：4 × white-4090（22406 MiB，reserve 1536）、bw 1500 kB/s、long_ratio 0.25、slots 1、policy fcfs、dispatch adaptive；trace 为 `experiments.bench.trace_gen` 合成（seed 101、64 请求、short prompt 32–64 / output 2–4、long prompt 2048–8192 / output 4–8、arrival 0.5/s、long SLO ttft 5000 ms / tpot 200 ms，`trace_sha256=5107820a…`）。
- 每点 metrics 子集 9 字段：`window_ms`、`goodput_per_s`、`slo_met`、`ttft_p50_ms`、`ttft_p99_ms`、`tpot_p50_ms`、`completed`（=counts.finished）、`long_acceptance`（=counts.long_acceptance_rate，无 long 请求时 null）、`rejected`（=counts.rejected）。
- 2026-12-25 基线派生观察（`sim/report.py` 由 raw 计算，不写死）：**adaptive ≡ cp1 22/22 对全等**（容量墙不生效：最长 long 请求 `(8192+8)×12288 B = 96.09 MiB`，单域预算 `(22406−1536) MiB = 20870 MiB` ≈ 1,780,906 tokens，217.2×，fits=true）；**workers**（cp1）TTFT p50 18740.5→485.0→38.0→38.0 ms（1→8；首档/基准 493.17×），goodput 0.3108→0.3584→0.3657→0.3657/s（最后两档饱和），ring@k=1 退化（tpot_p50=0.0）；**hetero** cp1 TTFT p99 10619.2→12537.5→17736.7→28135.6 ms（最高档/基准 2.65×），window_ms 恒 136729，ring 各档 metrics 完全相同（模型 ring 不乘 speed_scale）；**bandwidth** ring/cp1 TTFT p50 比值 1,876,123.3×@50 → 372.8×@50000（扫描内 ring TTFT 始终劣于 cp1；按 1/bw 外推 parity 带宽 ≈ 18,642,105 kB/s，仅示量级；@50000 goodput 比 0.9076）；**long_ratio** cp1 goodput 0.4918→0.0318/s（最高/最低 0.0647），slo_met 64→50→30→19→5，long_acceptance null@0.0 其余 1.0；**quota** cp1 各档完全相同（轻载无排队），ring goodput 0.0116→0.0231→0.0423/s；**policy_table** 6/6 行 metrics 完全相同（goodput 0.3657 / slo_met 50 / TTFT p50 38.0 / TTFT p99 10619.2 / TPOT p50 13.0 / window_ms 136729）——基准负载轻，策略语义排序由 S10-2 `sim/tests/test_engine.py` 单测覆盖。

### 12.4 报告与诚实边界

- 报告生成（FR-1005）：`sim/report.py`（`python3 -m sim.cli report [--out-dir DIR]` 或 `PHASE=analyze` / `SKIP_*=1 PHASE=analyze`）读 3 个 raw → `summary.md` 6 节（输入与校准 / 2 节点验证误差 / 五维 sweep 表 + 关键阈值 / 策略对照 / 诚实边界 / 复现命令）+ `cmd.txt`；派生观察由 raw 现算；缺 raw 的节写 `skipped：未找到 raw ...`（fail-closed，不伪造数值）。
- 诚实边界：模型级输出（非实测）；单一确定性种子（seed 101，无置信区间/显著性/重复）；未建模 coordinator 协作循环串行、冷启动、容量抖动、网络抖动，`slots_per_worker>1` 为纯并发配额无争用减速；ring decode compute 按 0（TPOT 偏低）、ring 不乘 speed_scale、`ring_k=1` 为零域间通信退化边界；验证误差如实未调参，`single_4090` 为同源自洽非样本外；**容量墙不生效不等于「CP 必须」**（Qwen2-0.5B 真实绑定约束是模型上下文 131072；超容量场景仅模型级探索）；策略对照 6 行相同仅因基准负载轻（不代表压力下不可区分）。
- 非目标（spec 010 §4）：不做 RL（E6/007）；零 Rust 改动；不改 005/006/008/009 已有产物与 raw 定义。

## 13. E6 RL 调度口径（007-rl-scheduling）

`scripts/run_e6_rl_scheduling.sh`（`PHASE=audit|e6|analyze|all`，`SKIP_AUDIT=1` / `SKIP_E6=1` / `SKIP_ANALYZE=1` 复用已有 raw；底层 `python3 -m rl.cli {audit,e6,report}`）定义 E6 RL 调度三组对照口径（schema `rl-audit-v0` / `rl-run-v0` / `rl-event-v0`；`data_source=measured:e6-rl`）；首份报告 `reports/007-rl-scheduling/summary.md`；零 Rust 改动（纯 Python 3.9 stdlib `rl/` + ssh 远端脚本），`raw/` 被 `.gitignore`（`reports/**/raw/`）忽略，入库产物为 `summary.md` + `cmd.txt`。全部数值为三设备真实运行**实测**（white RTX 4090 / laptop RTX 4060 / local-mac Apple Silicon MLX），但为**小规模单 seed**（Qwen2-0.5B、16 步、samples_per_step=64、单 learner GPU），n=1 无显著性。

### 13.1 环境、任务与三臂定义（FR-701，`rl-audit-v0`）

- 审计对象：4 主机（white cuda / laptop cuda / local-mac mps·mlx / pearl hip）依赖 + 模型 + ssh smoke；命中 4/4 restored（`hosts_blocked={}`），restored_backends `cuda,hip,mps`；`Qwen2.5-1.5B-Instruct` 全部主机 `not_available`（`model_1_5b="not_available"`），本轮只用 `Qwen2-0.5B`。
- 落点环境：learner 仅 white `/home/stark/miniconda3/envs/comfyenv/bin/python`（torch 2.14.0+cu130 / transformers 5.16.1 / peft 0.20.0）；laptop rollout `/home/stark/miniconda3/envs/vllm-v1/bin/python`（torch 2.13.0+cu130 / transformers 5.14.1，**无 peft** → 手写 LoRA 注入，语义不变）；local-mac rollout `~/.venv-rl-mlx/bin/python`（无 torch/peft，`mlx_lm 0.32.2`，`rl/rollout_mlx.py`）；pearl 为 HIP/ROCm 候选（torch 2.13.0a0+rocm7.13.0a20260416 / peft 0.19.1），未用于本轮三臂。
- base task：prompt `Compute {a} + {b}. Reply with the integer only.`；解析 `last_integer_in_completion`；reward `1.0 if last integer in completion == a + b else 0.0`；train_n=64 / eval_n=32 / seed=7；变体探针（white cuda，eval_n=32）：`two_digit_add` 0.0 / `small_add` 0.21875 / `single_digit_add` 0.4375 → 选 `small_add`（首个 `0 < pass_rate < 1`，signal=true）。
- 三臂（`decisions.arms`；同构 = same backend family (CUDA)，异构 = cross backend family）：
  - A `A_co_located_homo`：white learner + white rollout（`co_located_serial`，`shares_gpu_with_learner=true`），max_staleness=0；
  - B `B_decoupled_homo`：white learner + laptop CUDA rollout（单 lane，max_staleness=2）；
  - C `C_decoupled_hetero`：white learner + rollout 池 `{laptop CUDA/transformers, local-mac MPS/MLX}`（2 lanes 动态 pull，max_staleness=2，backlog_limit_samples=128）。

### 13.2 调度原语与 staleness 口径（FR-702，`rl-event-v0`）

- 8 类事件：`lease_grant` / `lease_release` / `rollout_start` / `rollout_finish` / `sample_discard_stale` / `learner_step_start` / `learner_step_finish` / `version_publish`；`seq` 从 0 严格递增、`ts_ms` 非降（`rl.events.validate_stream`）。
- 版本/租约：learner 每步发布新 adapter 版本并递增 `current_version`；rollout 批以 lease 下发（绑定 `version` 与 `prompt_ids`，`ttl_ms` 过期回收），样本带 `policy_version`；**staleness** `lag = current_version − policy_version`（learner 取样本时）；`lag ≤ max_staleness` 接受并计入 `staleness.histogram`，否则丢弃记 `sample_discard_stale`（`discarded_histogram` 按 lag 计数）。
- 背压（仅 C）：`backlog_limit_samples = 2 × samples_per_step = 128`（pool + in-flight leases 超限即暂停下发新 lease）；rollout lanes 动态领取租约（快 worker 领更多）。
- 统一训练超参：LoRA `rl-lora-v0`（手写 torch，无 peft）r=8 alpha=16 targets q/k/v/o；lr=1e-4；steps=16；prompts_per_step=16；group_size=4；samples_per_step=64；max_new_tokens=8；temperature=0.8；top_p=0.95；eval_every=4；GRPO-lite 组内归一化优势。

### 13.3 指标口径与 2026-12-25 三臂基线（FR-703，`rl-run-v0`）

- `samples_per_s = accepted / (window_ms/1000)`（window 为首末事件时间差）。
- `learner.busy_ms` / `utilization = busy_ms / window_ms`：A 仅计 learner update（`step_busy_ms` 来自 co-located 串行步骤，事件流由重放构造）；B/C 为 `learner_step_start → learner_step_finish` 累计，**含 ssh 往返与 adapter base64 传输**（remote_calls：B/C `learner_elapsed_ms_mean` ≈ 1.60 s vs `learner_train_ms_mean` ≈ 0.52 s）。口径不同，跨臂只作描述性并列。
- 三臂实测基线（raw `rl_e6_{a,b,c}.json`；事件流 2128/2224/2272 行，kind 计数与 run json 一致）：

| arm | max_staleness | window_ms | finished / accepted / discarded | samples_per_s | busy_ms | util | staleness mean/p50/p90/max | hist | eval initial→final |
|---|---|---|---|---|---|---|---|---|---|
| A co-located 同构 | 0 | 74260 | 1024 / 1024 / 0 | 13.7894 | 1010 | 0.0136 | 0 / 0 / 0 / 0 | {0:1024} | 0.21875→0.8125 |
| B 解耦同构 | 2 | 1346904 | 1024 / 1024 / 0 | 0.7603 | 584309 | 0.4338 | 0.4688 / 0 / 1 / 1 | {0:544, 1:480} | 0.21875→0.8125 |
| C 解耦异构 | 2 | 550465 | 1024 / 976 / 48 | 1.773 | 538905 | 0.979 | 1.6721 / 2 / 2 / 2 | {0:64, 1:192, 2:720}（丢弃 lag 3 × 48） | 0.21875→0.8125 |

- 派生（`rl/report.py` 由 raw 现算）：samples_per_s 排序 A > C > B（a/b=18.14、a/c=7.78、c/b=2.33）；利用率排序 C > B > A；三臂 eval final 全等 0.8125（26/32，Δ +0.59375）、initial 全等 0.21875（7/32）；accepted + discarded == finished 全臂成立；C 的 48 条丢弃全部 lag=3、来自较慢 laptop lane 旧版本 lease 在按完成顺序入池的 FIFO 队列中排在较新样本之后（并使 step 16 short_step 16/64）；rollout 池负载分担 C：rollout-mac-mlx 47 calls/752 samples（mean 2563.19 ms）vs rollout-laptop 17 calls/272 samples（mean 2864.18 ms）。
- C 背压前过程记录：无背压首跑 rollout 产出远超 learner、约半数样本 lag>2 被丢弃（S7-3 开发期记录，raw 未保留）；引入 backlog 128 后重跑得当前 raw（48 丢弃）。

### 13.4 报告与诚实边界（FR-704）

- 报告生成：`rl/report.py`（`python3 -m rl.cli report [--out-dir DIR]` 或 `PHASE=analyze` / `SKIP_AUDIT=1 SKIP_E6=1 PHASE=analyze`）读 raw（audit + 三臂 run json + 三臂 events jsonl）→ `summary.md` 6 节（环境与后端审计 / 调度原语与事件时间线 / 三组对照表 + 派生观察 / reward–steps 曲线 / 诚实边界 / 复现命令）+ `cmd.txt`；全部数值由 raw 现算并记录 raw sha256；缺 raw 的节写 `skipped：...`（fail-closed，不伪造数值）。
- 诚实边界：小规模单 seed（n=1、单 learner GPU、0.5B、16 步）无重复/置信区间/显著性；不宣称 RL 算法创新（手写 torch LoRA + GRPO-lite）；三臂同时变动多个因素，只作描述性并列非因果；busy_ms 口径 A vs B/C 不同；1.5B LoRA 未覆盖（模型缺失）；rollout 不走 HCP 数据面/ring、adapter base64 经 ssh、零 Rust；pearl HIP 未参跑。
- 非目标（spec 007 §4）：不做 1.5B/7B 物理训练、不改 HCP 数据面与 rust/、不做显著性重复或多 seed、不替代 E7 仿真器模型级结论。

## 14. capacity-calibration 口径（013-capacity-calibration，E8 首批）

本节固定 013 的画像、计时修正、五要素账本、准入误差与真机探针口径及 2026-12-27 首批基线；原始产物在 `reports/013-capacity-calibration/raw/`（gitignore，不入库），复跑命令见 `reports/013-capacity-calibration/cmd.txt`，报告为 `reports/013-capacity-calibration/summary.md`。013 零 Rust 改动，未安装/运行 RULER、LongBench v2、InfiniteBench、NIAH、ShareGPT/Azure 等 bench 套件或数据集。

### 14.1 数据来源分级

| 标签 | 含义 |
|---|---|
| `measured` | 本次 013 真机探针/画像实测（设备画像、链路、P1/P2/P3） |
| `existing_measured` | 004/005/008/009 已有 raw 复算（计时修正、E2/E3/E5 样例） |
| `model_level` | 由模型几何 + 容量账本 + `capacity.py` 同构公式计算，未做对应长度物理探针 |
| `mechanism_validation` | 人为缩减预算（调大 reserve）构造的机制验证；本次未执行 |
| `blocked` | 未构造/不可达/跳过，显式记录不伪造 |

### 14.2 设备与链路画像（`hcp-device-profile-v0` / `hcp-link-profile-v0`，FR-1301）

- CUDA：`raw_capacity_mib` = 采集时 `memory.free`（`nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits`）；ROCm：raw = `total − used`（`rocm-smi --showmeminfo vram --csv`，取 `card0` 行，MiB = 字节 / 1048576）；MPS：raw = `system_ram_mib // 2`（`mps_total_ram_over_2`，与 `rust/src/capacity.rs` 一致，不扣权重）。raw 是加载模型/运行时之后的可用容量，不是 GPU 标称总显存。
- 模型几何来自各主机 `config.json` 与权重文件字节和：Qwen2-0.5B / 0.5B-1M 24 层 × 2 kv_heads × 64 dim × 2 B（bf16）= 12,288 B/token，context 131,072 / 1,048,576，weights 988,097,824 B（942.324 MiB）；Qwen2.5-3B 36 × 2 × 128 = 36,864 B/token，context 32,768，weights 6,171,926,992 B（5886.008 MiB）；Qwen2.5-7B 28 × 4 × 128 = 57,344 B/token，context 32,768，weights 15,231,271,888 B（14525.673 MiB）。
- 实测握手 raw 来源：`GET /workers` 动态 handshake（E5、E2、013 探针）按设备/模型多次取 **min** 写入 `measured_raw_mib`；未实测的标 `projected(measured_baseline_from:<model>)`（overhead 取同设备已实测模型差值或采集时 idle used），MPS 恒为规则值。2026-12-27 最终画像：

| host | backend/device | VRAM total/used/free MiB | RAM MiB | raw 规则 | measured raw MiB |
|---|---|---|---|---|---|
| mac | MPS Apple M1 Pro | n/a | 16384 | `mps_total_ram_over_2` | `{}`（规则 raw 8192；模型 qwen2-0.5b） |
| white | CUDA RTX 4090 | 24564 / 245 / 23886 | 91835 | `cuda_free_vram` | qwen2-0.5b 22406；qwen2-0.5b-1m 21960；qwen2.5-3b-instruct 17290 |
| pearl | ROCm/HIP RX 9060 XT | 16304 / 89 / 16215 | 31881 | `rocm_free_vram` | qwen2-0.5b-1m 14507 |
| laptop | CUDA RTX 4060 | 8188 / 20 / 7766 | 15722 | `cuda_free_vram` | qwen2-0.5b 6325 |

- 链路画像（`captured_at=2026-12-27T15:12:53Z` 快照；RTT 为 `ping -c 3 -i 0.2` 的 avg（min/max），loss 全 0%；带宽为 `ssh-pipe` 4 MiB 双向、含 ssh 建连开销的墙钟下界，非 iperf3）：

| pair | RTT avg (min/max) ms | a→b MB/s | b→a MB/s | 备注 |
|---|---|---|---|---|
| mac↔white | 113.107 (88.488/125.904) | 0.4002 | 0.5163 | Tailscale 路径 |
| mac↔pearl | 155.494 (85.022/285.938) | 0.4610 | 0.5096 | Tailscale 路径，抖动大 |
| mac↔laptop | 129.288 (93.243/196.918) | 0.4039 | 0.5184 | Tailscale 路径 |
| white↔pearl | 16.212 (5.479/36.572) | 2.0997 | 1.9698 | 同/邻近路径快照，历史波动大 |
| white↔laptop | 20.652 (5.102/43.698) | 2.1664 | 2.2627 | 快照 |
| pearl↔laptop | 43.836 (3.477/111.506) | error | error | 嵌套 ssh rc=255（Host key verification failed / Permission denied），双向失败如实记录 |

- 画像只作本次快照；Tailscale 路径 RTT 与带宽跨次波动明显，不用于带宽敏感结论（014 需受控网络/更多样本）。

### 14.3 端到端计时修正（`hcp-timing-correction-v0`，FR-1302）

- 对齐：用 `coord_request_id ↔ trace_request_id` 匹配 E2 trace 与 responses，仅用两边都存在的请求；`offset_ms = min(trace.arrival_ms) − min(matched.enqueued_elapsed_ms)`；未匹配/非 200 计入 `excluded`，不伪造。
- 逐请求：`enqueued_ms = coord.enqueued_elapsed_ms + offset`；`pre_enqueue_wait_ms = enqueued_ms − trace.arrival_ms`；`queue_ms = formed − enqueued`；`prefill_ms = prefill_accepted − formed`；`decode_ms = completed − prefill_accepted`；`coordinator_ttft_ms = prefill_accepted − enqueued`（E2 原口径）；`client_perceived_ttft_ms = pre_enqueue_wait_ms + coordinator_ttft_ms`；`coordinator_service_ms = completed − enqueued`；`client_perceived_total_ms = pre_enqueue_wait_ms + coordinator_service_ms`；`residual_ms = client_wall_ms − client_perceived_total_ms`（HTTP/时钟残差，仅信息项，不计入 TTFT）。
- 自检：三臂按上述复算的 `coordinator_ttft_ms` 的 count/p50/p99 与原 E2 bench report `latency.ttft_ms` 一致（`--check-bench-report`，三臂 `self_check.ok=true`）；不覆盖原报告。聚合沿用 `metrics.percentile` 语义（p50/p99/max）。
- E2 三臂基线（all 4 matched，excluded=[]）：

| arm | offset_ms | TTFT coord p50 | TTFT client p50 | wait p50 / max | queue p50 | prefill p50 | decode p50 | service p50 | wall p50 | residual p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| ring | −1529 | 39460 | 74006.5 | 35174 / 36093 | 16866.5 | 21796.5 | 2879 | 42936 | 76896.713 | 11.423 |
| cp1 | −1788 | 1570 | 1843.5 | 120 / 1040 | 0.5 | 1188.5 | 679.5 | 2407 | 2986.475 | 6.025 |
| adaptive | −1398 | 934 | 959.5 | 77 / 193 | 0 | 934 | 531 | 1776 | 1834.485 | 5.454 |

- 读法：ring 的 coordinator TTFT 不含入队前等待；最长入队前等待 36.1 s（=36093 ms），coordinator TTFT 最长 61.0 s（=61045 ms），客户端感知 TTFT p50 74.0 s 远大于 coordinator 口径 39.5 s。两口径并列，不相互替代。

### 14.4 五要素账本、策略对比与准入误差（`hcp-capacity-ledger-v0`，FR-1303）

- 五要素：`weights_mib`（权重字节 / MiB）；`workspace_mib` = 配置常量 `--activation-reserve-mb`（本次 1536 MiB，非实测峰值）；`kv_budget_mib = max(0, raw_capacity_mib − workspace_mib)`；`ledger_prompt_ceiling_tokens = floor(kv_budget_bytes / bytes_per_token_all_layers) − max_tokens`（本次 max_tokens=1；下限 0）；`model_context_limit = max_position_embeddings`；`binding_wall = ledger` if ledger ceiling < context limit, `model_context` if >, `tie` if equal；`effective_max_prompt_tokens = min(ledger ceiling, model_context_limit)`。`output_growth_prompt_ceiling_tokens` 记录 max_tokens = 1/2/16/128 的账本上限（每多 1 token 输出占用一个 `bytes_per_token_all_layers`，故 1→128 差 127 token）。
- 2026-12-27 最终账本（reserve=1536 MiB，max_tokens=1；`kind=model_level`，raw_source 见 §14.2）：

| host/model | raw MiB | kv_budget MiB | ledger ceiling | context limit | binding wall | effective max prompt |
|---|---|---|---|---|---|---|
| mac/qwen2-0.5b | 8192（规则） | 6656 | 567977 | 131072 | model_context | 131072 |
| white/qwen2-0.5b | 22406 | 20870 | 1780905 | 131072 | model_context | 131072 |
| white/qwen2-0.5b-1m | 21960 | 20424 | 1742847 | 1048576 | model_context | 1048576 |
| white/qwen2.5-3b-instruct | 17290 | 15754 | 448112 | 32768 | model_context | 32768 |
| white/qwen2.5-7b-instruct | 8823（projected） | 7287 | 133247 | 32768 | model_context | 32768 |
| pearl/qwen2-0.5b-1m | 14507 | 12971 | 1106857 | 1048576 | model_context | 1048576 |
| pearl/qwen2.5-3b-instruct | 9563（projected） | 8027 | 228322 | 32768 | model_context | 32768 |
| pearl/qwen2.5-7b-instruct | 924（projected） | 0 | 0 | 32768 | ledger | 0 |
| laptop/qwen2-0.5b | 6325 | 4789 | 408660 | 131072 | model_context | 131072 |
| laptop/qwen2-0.5b-1m | 6325（projected） | 4789 | 408660 | 1048576 | ledger | 408660 |

- 策略对比：对单域及两域设备组调用 `capacity.capacity_scan`（`capacity.py` 同构模型：`cp1` / `ring_even` 均分 / `ring_capacity_aware` 容量感知 / `safe_reject=三者全拒绝`），档位并标注 `beyond_model_context`。当前复算示例：Mac+laptop Qwen2-0.5B `cp1 max=567977 / ring_even=817321 / ring_capacity_aware=976638`；white+pearl 0.5B-1M `cp1 max=1742847 / ring_even=2213717 / ring_capacity_aware=2849705`；white+pearl 3B `448112 / 456647 / 676436`。
- 关键派生观察：所有 `beyond_model_context=false` 档位中，**单域 CP=1 全拒绝且 `ring_even`/`ring_capacity_aware` 至少一者接受的物理容量正窗口数 = 0**。账本低于模型上下文的单域仅 `pearl/qwen2.5-7b-instruct`（ceiling 0 < ctx 32768）与 `laptop/qwen2-0.5b-1m`（408660 < 1048576）；前者被 white CP=1 32k 覆盖，后者被 white/pearl CP=1 1M 覆盖；E3 的 Mac+laptop 窗口（567,977–976,638，历史 E3 至 991,998 tokens）超出 Qwen2-0.5B 的 131,072 上下文。因此当前设备×模型库存没有 ① 物理容量正样例，需新增受限显存设备/模型共享组合（或可执行长度的 3B 受限设备）才可实测。
- 准入预测误差：对真实 coordinator 日志逐行解析，用请求发生时的动态 handshake raw + 模型几何 + reserve 复算准入判定并与日志 `admission` 对比；`prediction_error_rate = mismatches / checked`。2026-12-27 最终汇总：**checked=41，mismatches=0，skipped=0，unparsed=0，rate=0.0**。分项：004-cp1 4；005-cp1/ring/adaptive 各 5；008-probe 8；013-P1 5；013-P2 3；013-P3 cp1 3；013-P3 ring 3（合计 41）。P2 32769 在准入处记为 `accepted`（容量账本内，失败发生在 worker 模型位置检查），故预测误差 0 只覆盖容量准入公式，不覆盖模型长度拒绝策略与 `failed_requests` 口径。

### 14.5 真机探针协议与基线（`hcp-013-probe-v0`，FR-1304）

- 协议：单机/两域真实 coordinator + worker（端口 30010–30012 / 18193，reserve 1536 MiB；coordinator 仅分词/广播不计算），客户端顺序发非流式 `POST /v1/completions`（`max_tokens=1`、`stream=false`），`gen_prompt` 生成指定 token 数 prompt 并校验。HCP 约定本接口 `usage.completion_tokens=2`（首 token + decode_steps，与 E3 raw 一致）；成功行校验 prompt_tokens==请求长度、completion_tokens 为正整数、响应文本非空、服务存活；失败行保留 HTTP/finish_reason/error，并移除无效阶段计时（记 n/a）。远端 0.3 s 间隔采样显存（白 `nvidia-smi`，pearl `rocm-smi --showmeminfo vram --csv` 取 card0 行）；每档前后 `GET /workers` 记录动态 raw、结束后 `GET /metrics`；停机后检查显存残留、远端进程与 `cleanup_confirmed`；扫描 `worker*.log` 的 `panicked at` / `prompt too long` 记 `worker_log_checks`，失败且 panic 的行记 `worker_panic=true`。探针失败即停（fail-stop），不重试。
- P1（white 单域 0.5B-1M，cp1）：512 成功 wall 539.341 / prefill 252 / decode 15 / service 268 / TTFT 253 ms；512 复跑 wall 458.049 / prefill 87 / decode 13 / service 101 / TTFT 88 ms，`matches_first=true`（确定性）；4096 wall 1040.627 / prefill 679 / decode 17 / service 699 / TTFT 682；32768 wall 10482.962 / prefill 9499 / decode 51 / service 9576 / TTFT 9525。内存 baseline 245 / peak 6065 / end 245 MiB（样本 81）；caps [21960]/[21960] restored；cleanup_confirmed=true，residual 0，残留进程 none；metrics active/queued 0/0、completed 4、failed 0、groups_formed 4、groups_released 4。
- P2（white 单域 3B，cp1）：512 成功 wall 522.121 / prefill 294 / decode 26 / service 321 / TTFT 295。32769（> max_position_embeddings 32768）为 expected_failure：HTTP 200、finish_reason=error、usage 0/0、wall 720.358 ms、error `recv StandalonePrefillDone failed ... connection lost`、admission accepted、`worker_panic=true`；`worker0.log` 显示 `thread '<unnamed>' panicked at src/distributed/worker.rs:273:27`，消息 `position id 32768 exceeds max_position_embeddings 32768; prompt too long`，主线程在 `worker.rs:279:18` 再次 panic；失败行阶段计时均无。内存 baseline 245 / peak 7331 / end 245 MiB（样本 54）；caps [17290]/[17290] restored；cleanup_confirmed=true，residual 0，残留进程 none；metrics active/queued 0/0、completed 2、**failed_requests=0**、groups_formed 1、groups_released 1。结论：客户端收到错误且 KV 释放/显存恢复，但**不是进程级安全拒绝**；多域不能解决模型长度限制，进程级拒绝与 failed 指标口径留待后续 Rust 规格。
- P3（white+pearl 两域 0.5B-1M，cp1 vs ring）：cp1 512 wall 466.115 / prefill 248 / decode 15 / service 263 / TTFT 248；4096 wall 1170.37 / prefill 683 / decode 17 / service 704 / TTFT 687。ring 512 wall 5506.154 / prefill 5107 / decode 170 / service 5277 / TTFT 5107；4096 wall 28889.643 / prefill 28314 / decode 190 / service 28508 / TTFT 28318。两臂全部 ok、usage 匹配、finish_reason=length。ring 服务时间约为 cp1 的 20.1×（512）与 40.5×（4096），为明显负收益（GQA KV 线上展开与跨机 ring 通信主导，014 将量化）。内存 cp1：pearl baseline 88 / peak 1622 / end 88（样本 68），white baseline 245 / peak 6117 / end 245（样本 86）；ring：pearl baseline 88 / peak 4017 / end 88（样本 153），white baseline 245 / peak 4061 / end 245（样本 190）。两臂 caps 均 restored（cp1 [22020,14681]，ring [22054,14507]），cleanup_confirmed=true，residual 0，残留进程 none，metrics active/queued 0/0、completed 2。
- 三类样例（`raw/samples.json`，schema `hcp-013-samples-v0`）：② 都能（P1 全部 ladder、P2 3B 512、P3 cp1）；③ 合作不划算（P3 512/4096 ring 慢于 cp1；E2 ring vs cp1；E5 强单域足够）；① 单域不能→多域能：物理容量不足仅 `model_level`（当前库存上下文内无正窗口），模型长度限制为 `measured`（P2 32769，客户端错误+KV 释放但 worker panic），配置限额/暂时繁忙为 `blocked`（未构造；E2 busy 表现为排队，最长入队前等待 36.1 s 而非拒绝；调大 reserve 仅属 mechanism_validation，本次未执行）。

### 14.6 诚实边界

1. 零 Rust 改动；013 不改变 HCP 行为/协议，只新增 Python/脚本/规格与报告。
2. 未安装/运行 RULER、LongBench v2、InfiniteBench、NIAH、ShareGPT/Azure trace 等 bench 套件或数据集；不声称语义质量，结论限于协议正确性、容量账本与模型级/实测时延。
3. 账本/策略/两域上限是模型级（`kind=model_level`），探针只实测到 512/4096/32768/32769，未在 56 万–100 万 token 做物理实测（O(T²) 计算与 2048 chunk 可达墙）。
4. 物理容量不足无真机正样例：当前设备×模型库存上下文内正窗口数为 0（§14.4）；E3 Mac+laptop 窗口全在 Qwen2-0.5B 131,072 上下文之外。
5. 配置限额（调大 reserve）未执行机制验证；暂时繁忙未构造真机拒绝样例，E2 busy 只表现为排队等待（最长 36.1 s）。
6. 峰值显存来自 0.3 s 间隔采样，短时尖峰可能漏采；报告保留样本数/基线/峰值/结束值，不作精确峰值。
7. 投影 raw（laptop 0.5B-1M、pearl 3B/7B 等）标 `projected(...)`，不伪造实测握手。
8. 链路带宽用 ssh-pipe（含建连开销下界），与 E4 的 ring 有效带宽（145.438 kB/s）不同方法不混比；RTT 为 3 次 ping，Tailscale 路径抖动大；pearl↔laptop 嵌套 ssh 失败如实记 error。
9. 3B 32769 实测是 worker panic（`worker.rs:273`）+ coordinator 返回错误，并非进程级安全拒绝；`metrics.failed_requests=0` 且准入记为 accepted，需后续 Rust 规格修复拒绝策略与指标口径。
10. 013 首批只完成 E8 的画像/修正/账本/探针基础设施与三类样例的可用部分；E9–E17 及 014–022 仍未执行（需按计划另行推进）。

## 15. 015 联合调度口径（015-scheduling-core，FR-1505）

数据来源分级沿用 §12/§14 约定：`simulated`（scn-contention-01 具名场景，仿真器产出）、`measured`（013 E2 真机 raw 回放）、`profile_pending`（Thor/4080S 外部节点、真机执行面）。015 报告中的绝对数值只在同一 cell 内比较，不跨 cell、不与真机混比。

### 15.1 决策日志（`hcp-decision-log-v0`）

- 一条 decision = 一个 task 的一次准入决策：`decision_id`、`at_ms`（决策时刻）、`trigger`（arrival/completion/device_change/periodic/starvation_cap）、`snapshot_revision`、`candidates`（含 `predicted` 项与 `params_source` 溯源标签）、`selected_candidate_id`（可为空，须带 `reason_codes`）。
- `predicted` 项：`queue_ms / compute_ms / comm_ms / sync_ms / setup_ms / migrate_ms / finish_ms / mem_peak_mib / occupied_device_seconds`，与 `cost.estimate` 分解一一对应。
- 可复现性：同一输入下 `canonical_json(run)` 逐字节稳定（S15-4 回归锚点）；fcfs-firstfit 与 E7 引擎 `simulate(cp1, fcfs)` 同轨迹（回归锚点）。

### 15.2 三类误差归因（V2）

| 误差类 | 定义 | 口径 |
|---|---|---|
| 可行性错误 | 预测可行与实现可行不一致 | 静态拒绝数、其中「协同本可承接」数（对拒绝 task 以 `allow_intra=True` 重新枚举）、defer 后准入数、预测可行但无 realized 数 |
| 代价偏差 | signed（预测 − 实测）按项 | `cost.term_errors`：queue_ms↔admitted_ms、comm_ms、finish_ms、mem_peak_mib；每 tag 输出 `n / mae_ms / p50_abs_ms / p99_abs_ms / bias_ms`，按 `params_source` 分桶 |
| 调度损失 | realized sum-of-completion vs 离线最优 | `hcp-scheduling-loss-v0`：`offline_objective_ms`、每策略 `loss_vs_offline / loss_ratio / regret_vs_best_policy` |

- **离线最优抽象限定（†）**：`hcp-offline-optimum-v0` 只在「单设备独占、standalone-only」抽象上精确。引擎经 ring/协同计划执行时，realized 可低于离线目标（如 forward/batch0 l1=14212 < 19355，l1 ring准入=5）——这是模型口径差（S15-3 已记录），不是界被违反；仅当某策略 ring准入=0 时离线目标才是其可用下界。
- 仿真内 cp1 计划 realized `comm_ms=0`（引擎构造如此）；ring 通信在仿真内不可观测，其偏差归 V3/E2 真机回放。

### 15.3 结果指标（V1 网格）

- **SLO 合格 goodput**：`bench.metrics.aggregate` 的 goodput（完成且 SLO met 的请求/秒）；SLO 判定用行内 `slo_ttft_ms` vs `ttft_ms`，无 SLO 行单记 `no_slo`。
- **分组尾延迟**：按 task `load_class` 分组的 TTFT 分布，`p50/p99/max` 用最近秩（nearest-rank，`ceil(q/100·n)`），不插值。
- **设备秒**：`Σ (finished−admitted) × max(1,|workers|) / 1000`；协同计划按占用设备数计费。
- **等待上界**：`wait_max_ms = max(admitted − arrival)`，配合 starvation_cap 决策计数观察饥饿。
- **决策开销**：决策条数、defer 数、starvation_cap 触发数（仿真内为计数；真机 wall-time 决策延迟刻意排除，机器噪声非调度量）。
- **分歧闸（gate）**：每 cell 内不同策略的 (task, candidate) 决策序列指纹（`scenarios.sequence_of`）去重数 ≥2 才允许报告策略间相对排序；指纹进入 raw 可回溯。

### 15.4 消融口径

- arms：`l1-base`（lam=1.0, mu=0.5, max_group=3, starvation_cap=60s）逐项移除 lam / mu / 协同组 / 饥饿上界；每 arm 记录覆写与生效参数，保证可复核。
- 判定要求：给出「谁受益、谁延迟」及收益是否依赖丢弃难请求（观察 reject/defer 与分组 SLO 的变化方向）。
- 已知负结果如实保留：reverse/batch1 中 `l1-no-externality` 优于 base（λ 抑制了协同准入）；forward/batch1 各 arm 无差异记为「机制未激活」。

### 15.5 E2 真机回放

- 输入 `reports/013-capacity-calibration/raw/timing/{cp1,ring,adaptive}.json`（measured）；每 arm 用自身 `prefill_ms` 样本经 `cost.calibrate_profiles`（内置校准/验证 split）拟合，逐请求输出 `signed_err_ms / rel_err` 及 `prefill_bias_ms` 均值。
- 样本 <3 或拟合失败 → 该 arm 记 `blocked` 并附原因；设备池无模型几何 → `cost_model_feasibility_replay=profile_pending`，不硬造数字。

### 15.6 V3 真机对照（条件执行）

- 前置探针（ssh 连通、GPU/加速卡可用）通过后才执行；本轮结论为 `blocked (scope)`：white/pearl 连通与算力满足，但 decision→executor 适配器超出 015 第一轮（rust/ 零改动约束），真机闭环与 021 校准合并下一轮。

### 15.7 第二轮修订（2026-12-29，优先于 §15.1–15.6）

首轮报告保留原样。第二轮输出在 reports/015-round2，使用新口径，禁止跨轮直接比较。主表与消融均以 λ=1、μ=0.5、最多三设备为基准。影子代价只计其他待调度任务中所有空闲可行方案都必须用到该设备的任务数。SLO 风险含已等时间。通信按组内最慢方向，合成计算耗时按最慢分片和每步最慢设备估计。共享假设下的仿真残差不能验证预测能力。

Min-CP 在当前可执行方案中先最少设备再最早完成，EFT 只看完成时间。静态分区把最大预算设备划给批任务，其余处理交互。动作指纹忽略 defer，只有全量完成的策略参加总完成时刻排序，平局全部列出。仅同一场景单轴变化下的严格两两反转记入 ranking_flips。离线参照仅用于独占单域、同一任务集且双方全部完成的情形。SLO 表单列有 TTFT 目标的请求，设备秒为整组总量。预测 queue_ms 是决策到准入的增量，不含此前等待。

E2 根据 005 原始保留字节和 coordinator 请求号映射 Mac/laptop，模型 qwen2-0.5b。按臂拟合，偶数索引留出，报告仅统计留出行，设备级预测仍待独立数据。新真机结果按具体执行后端、实际输出和计时范围单列。

### 15.8 稀缺策略与冻结真机联调（2026-12-29）

第三轮策略证据在 `reports/015-policy`，真机原始记录由 B 写入 `reports/015-online/raw/policy_online_v1.json`。首轮单设备规则固定 `max_group=1`。FCFS+first-fit 固定选序和放置；order-only 仅改选序；FCFS+EFT 固定队首、仅改放置；联合规则同时选序和放置。EFT 与联合规则不直接相减归因，externality/risk 消融在同一联合规则内进行。

硬容量稀缺是空闲可行设备集合只有一个；软稀缺是多个设备可执行但只有子集能满足请求时限。`required_devices` 仍表示硬交集，不把事后时限结果写入在线可行性。计数外部性沿用 §15.7。机会成本只遍历决策时已经到达且仍在 pending 的任务，定义为占用候选设备后这些任务最优可见方案的 `Σ(新增预计完成等待 + 新增 SLO/deadline 超限)`；新增等待和超限分别记录在 `estimate.params`。决策时尚未到达的请求不进入候选刷新或机会成本，同刻反例只能作为延迟到达轨迹的事后反事实。

真机参数协议：只使用独立服务画像和 calibration 轨迹，在预先声明的 λ 网格上以交互达标数、批任务最长等待、设备秒、较小 λ 的顺序选择；risk μ 与饥饿上限同时冻结。已看过原 holdout 后不得再把它作为调参后的盲验。冻结后构造不同的 `policy-holdout`，先跑 calibration 验证调用链，再运行冻结配置；不得根据新留出结果回改。原始 `run_id/policy/task_id/decision_id` 串联事件，A 从任务 SLO、逐请求事件和资源终态独立复算，不直接采用执行器汇总。

真机合格吞吐只计有 TTFT 目标且在统一观察窗口内达标的交互请求，无时限请求单列。设备秒为已完成请求实际服务时间之和；决策耗时为逐请求 `decision_ms` 之和。count 与 opportunity 只有决策序列不同才可把结果差异归因于机制；λ=0 时 externality 数值不生效，即使耗时或测量波动不同也不得宣称机制收益。预测 signed error 为 predicted−actual，service 与 TTFT 分开报告 bias/MAE/n；仿真自洽残差不计入真机误差。旧 `policy_online_v1.json` 的逐字段 `prediction_error_ms` 方向为 actual−predicted（待 B0 修正），换算到本口径取反号即可，MAE 不变。首 token/TTFT 分两个预测时点：**决策前**用 `policy_api.decision_detail` 写入的 `predicted.first_token_ms`（决策 `now_ms`+预测 queue，调度器选序时唯一可得的因果信息），**准入后重构**用 `(admission−arrival)+per_device.first`（含决策时不可知的实际排队），二者不可混用、后者仅用于与旧数对账。新留出 70 条：service −25.385、决策前 first-token/TTFT −14.902、准入后重构 −14.346（差 0.556 ms），负值表示引擎低估。决策前口径（A0.2 补正）：无 `predicted` 块的归档记录，`first_token_signed_ms` 与 `ttft_signed_ms` **同时**为 `None`（重构值只留在 `ttft_reconstruct_signed_ms`，不得回填决策前总体），审计对两决策前项输出 `coverage{population, with_decision_prediction, missing_reason}`；本记录 70 条全带 `predicted` 块，故两决策前项 n=70。count↔opportunity 配对归因（A0.1 补正）：配对身份为完整策略签名 `(externality_mode, lam, mu)`，opportunity 臂只与冻结参数匹配的 count λ=0 臂配对，count λ=1 参考臂不参与；缺臂/重复臂/任务缺失记入 `attribution_notes`；正序与反转序 `audit()` 归因逐条相同（顺序无关）。既有 `policy_online_v1.json` 正序本就配对 λ=0，A0.1/A0.2 修复对已发布数值无影响，仅消除顺序依赖与 legacy 泄漏；复算见 `raw/policy_online_audit_v4.json`（recomputed-pass、0 errors、14 归因、0 notes）。

## 16. 016 跨机、KV wire 与 ring 口径

Mac 控制器在同一 `perf_counter` 时间轴记录 `arrival/send/first-received/finish/release` 和 roundtrip；远端只报告本机单调时钟的 `remote_ttft_ms/service_ms`。禁止相减不同机器的本地时钟，不把 Mac roundtrip 当作远端服务时间。动态选择使用预注册轮转顺序下 3 次 Mac roundtrip 的中位数，进程/模型启动不计入请求 roundtrip；小样本中位数只描述本次设备、链路和负载。

KV 交接分别记录导出、实际传输、导入、prefill 和接续 decode，传输字节来自实际 wire/manifest 记录，不用 token 估算冒充实测。ring 的 prefill received micro_block 合计只代表指定 worker 日志方向，不是全网总字节；hop、SyncGlobalSeqLen 和 reserved/released bytes 分别核对。HF 独立/KV 以同实现 token id 对齐，Rust ring 以 standalone Rust 文本对齐，两种等价证明不混用。

正常 ring 请求要求 `group_state=released` 且 `reserved_bytes=released_bytes`。注入失败若 `group_state=failed、released_bytes=[]`，只能记录后续精确 PID 进程 teardown 和控制器占用清空，不得写成 ring 内正常释放。故障触发标为 synthetic，真实 EOF/QUIC/predecessor 错误和独立回退执行分别记录；回退成功不抵销失败释放缺口。

## 19. 019 动态调度、重派与恢复守恒

动态放置同时保存 ready queue 深度、learner busy、quota、理由和实际设备；固定配置不得改名 dynamic。常规逐批及终态使用 `generated=accepted+discarded+pending`，consumed 按稳定 sample id 去重；终态要求 pending/ready/active lease/rollout/learner 占用为零。backpressure、TTL discard 和永久 stale discard 分开计数，未触发项不得写成已验证。

恢复账本区分实际执行与唯一发布：`executed=accepted+expired+unpublished`（本 recovered 轨迹）；唯一发布 `generated=accepted+discarded+pending`。发布前失败计 unpublished，ack 重放计 duplicate_publications，均不得重复增加 generated 或 consumed。重派保持 sample id、增加 attempt id；终态核对 lost=0、duplicate_consumption=0。

checkpoint/resume 必须记录不同 PID、模型/AdamW/版本/ledger、非空 ready queue 与下一批。恢复窗口包含独立命令间外部间隔，只描述可用性，不作性能指标。恢复或动态组与对照的固定留出质量分开报告；同分或单次耗时差异不构成质量、吞吐或恢复收益。

## 20. 020 共享池隔离、设备秒与恢复口径

每次运行区分 frozen online、rollout actor 和 learner 实例。online 无 adapter；actor/learner 基础权重和 LoRA 存储独立，只有 learner LoRA 属于持续 AdamW。基础 tensor 对象/存储交集、初末 SHA256、adapter/optimizer identity 和 KV tensor/data_ptr/device/shape/dtype/bytes 进入 raw。活动 KV identity 不得相交，终态逐操作注销；函数内 `post_cleanup` 的非零 RSS/MPS driver 原样保留，不解释为进程全部内存或可用显存归零。

四臂均为正常独立 online decode，不用 ring。fixed 不迁移，online-priority 只给 learner 在线优先租约，idle-borrow 仅在 pending/active 均为空时借用，elastic-shared 只使用当时可见 pending/active/SLO/backlog。借用批、pause、reclaim request/release、MPS owner/waiter 和在线 reclaim wait 分开计数；online-priority 的 0 回收触发是未触发边界，不补造事件。

在线合格吞吐按固定观察窗口内满足 TTFT SLO 的请求计；设备秒按 online/rollout/learner/evaluation 的真实执行区间逐 CPU/MPS 求和，不能用 wall time 替代。MPS lease 秒、adapter sync、切换等待与 reclaim wait 单列，同一 MPS 执行区间不得重叠。CPU learner 与 MPS learner 的最终 adapter 分组报告，不把设备数值差异写成调度质量提升。

恢复继续区分唯一发布 `generated=accepted+discarded+pending` 与实际执行 `executed=accepted+expired+unpublished`（本 recovered 轨迹）；执行前失败计 preexecute failure 且不产生样本，ack 重放只增加 duplicate_publications。online retry 必须保持逻辑 request、online PID/实例和参考输出，失败未发布输出与重试输出分别保存。

checkpoint 需直接报告 optimizer state entries/tensors/steps。若 checkpoint 时 `state_entries=0、steps=[]`，只验证空 state、超参数、LoRA、版本和队列恢复，不宣称非空 AdamW moment 恢复。online 连续性用控制进程单调时钟，跨进程恢复窗口只用 wall clock 且含外部间隔；恢复成功、相同 SLO 或质量不构成性能优势。
