# 010 e7-simulator — 技术方案

## 0. 总体思路

零 Rust 改动；新建 `sim/` Python 包（纯 stdlib）+ `scripts/run_e7_simulator.sh`；复用 `experiments/bench` 的 trace 生成（`gen-trace`）、`bench-event-v1` schema、`metrics.aggregate`、`capacity.allocate_by_capacity` 与容量常量。

```
PHASE=calibrate  from reports/{005,006,009}/raw → raw/sim_calibration.json (e7-calibration-v0)
PHASE=validate   sim 2-node 3 arms + 009 single vs measured → raw/sim_validation.json (e7-validation-v0)
PHASE=sweep      5 axes x 3 dispatch arms + policy table → raw/sim_sweep.json (e7-sweep-v0)
PHASE=analyze    summarize raw → reports/010-e7-simulator/{summary.md,cmd.txt}
PHASE=all        calibrate -> validate -> sweep -> analyze (SKIP_*=1 reuse existing raw)
```

`raw/` 落 `reports/010-e7-simulator/raw/`（`.gitignore` 的 `reports/**/raw/` 忽略，不入库）。

## 1. sim/ 模块结构

| 模块 | 职责 |
|---|---|
| `sim/__init__.py` | 版本常量（`SIM_SCHEMA_VERSION = "e7-sim-v0"`、`CALIBRATION_SCHEMA_VERSION`、`VALIDATION_SCHEMA_VERSION`、`SWEEP_SCHEMA_VERSION`） |
| `sim/calibrate.py` | 读 005/006/009 raw → profiles / ring / capacity → calibration dict（含 sources + sha256 + skipped） |
| `sim/config.py` | `WorkerSpec`、`SimConfig` dataclass + 校验（profile 名、dispatch、policy、slots、ring_k、bw） |
| `sim/model.py` | 服务时间函数：cp1 prefill / decode；ring prefill / decode 字节与时间；容量 demand / budget |
| `sim/policy.py` | fcfs / capacity-greedy / slo-aware 选择（与 `rust/src/distributed/policy.rs` 同构） |
| `sim/engine.py` | 离散事件引擎（heapq）：`simulate(trace, config, calibration) -> {"events": [...], "requests": [...], "warnings": [...]}` |
| `sim/validate.py` | 2 节点三臂 + 009 single：sim vs measured 对比，误差（abs/rel），逐请求 TTFT/TPOT |
| `sim/sweep.py` | sweep 网格定义 + 运行 + 汇总（`SWEEP_AXES`、`run_sweep`） |
| `sim/report.py` | `summary.md` / `cmd.txt` 渲染（读 raw；缺 raw 写 skipped 不崩） |
| `sim/cli.py` | `python3 -m sim.cli calibrate|validate|sweep|report` |
| `sim/tests/test_*.py` | 单测（校准、策略、引擎语义、ring 模型、validate/sweep 结构、确定性） |

`scripts/run_e7_simulator.sh` 只做 phase 编排 + 环境快照（调 `python3 -m sim.cli ...`），与 009 脚本风格一致。

## 2. 校准（FR-1001，`sim calibrate`）

从本地 raw 提取（缺失 → `skipped`，不崩）：

- **005 cp1 臂**（`reports/005-e2-dispatch-comparison/raw/`）：
  - `cp1_events.jsonl`：每请求 `prompt_tokens`（arrival 事件）、`admitted.ts_ms`、`first_token.ts_ms`、`finished.ts_ms`、`output_tokens`（finished 事件）。
  - `cp1_wire/cp1_coordinator.log`：正则 `standalone request (\d+) domain (\d+)` → request_id → domain 归属（该臂 4/4 必须解析，否则记 warning）。
  - `cp1_workers_before.json`：[{domain_id, capacity_mb, effective_capacity_mb, backend}] → `mac-mps`（domain 0，8192/6656 MiB，mps）、`laptop-4060`（domain 1，6485/4949 MiB，cuda）。
  - 提取样本：`prefill_ms = first_token − admitted`、`decode_ms = finished − first_token`、`steps = max(1, output_tokens − 1)`；按域分组：
    - LS 拟合 `prefill_ms = intercept + slope × prompt_tokens`（≥2 点）：`slope = Σ(x−x̄)(y−ȳ)/Σ(x−x̄)²`、`intercept = ȳ − slope·x̄`；残差 `residuals`（每点 observed/predicted/abs_err）。
    - 样本 <2 → `fit="origin_single_point"`、`slope = Σxy/Σx²`、`intercept = 0`（laptop-4060 仅 1 请求）。
    - `decode_ms_per_step = median(decode_ms / steps)`。
    - 截距允许为负（经验线性近似，非物理首包开销）；引擎内 clamp 到 `min_prefill_ms=1.0`。
- **009 single 臂**（`reports/009-e5-homogeneous-baseline/raw/`）：`e5_single_events.jsonl` + `e5_single_workers.json`（22406/20870 MiB cuda）→ `white-4090` profile（4 点 LS）。
- **006 E4**（`reports/006-e4-overhead-bandwidth/raw/e4_overhead_report.json`）：
  - `bandwidth.calibration.kbytes_per_s` = 145.438（有效带宽，10³ B/s）；
  - `wire_check`：`bytes_per_token_per_layer_kv`=512、`wire_bytes_per_token_per_layer_expanded`=3584、`gqa_expansion`=7；
  - `layers = 24`（workers.blocks[0].layers）；
  - `prefill_compute_ms = median(所有 blocks 的 compute_ms_total)`（8 个值：37.02 … 65.16 → 57.515）。
- **008 容量**：`experiments.bench.capacity.capacity_geometry()`（layers 24 × 512 B = 12288 B/token）+ `DEFAULT_RESERVE_MB = 1536`（口径常量，写进 calibration 的 `capacity` 字段）。
- 输出 `e7-calibration-v0`：
  ```
  {schema, generated_at, commit, profiles: {mac-mps, laptop-4060, white-4090: {intercept_ms, ms_per_token, decode_ms_per_step, fit, n, residuals, capacity_mb, effective_capacity_mb, backend, sample_sources}},
   ring: {layers, wire_bytes_per_token_per_layer, bytes_per_token_per_layer_kv, effective_bandwidth_kbytes_per_s, prefill_compute_ms, decode_compute_ms: null},
   capacity: {bytes_per_token, reserve_mb},
   sources: [{path, sha256}], skipped: [...]}
  ```

## 3. 离散事件引擎（FR-1002，`sim run`）

### 3.1 状态与事件

- 请求记录：`{request_id, arrival_ms, kind, prompt_tokens, max_output_tokens, slo_ttft_ms?, slo_tpot_ms?}`（bench trace 原样）。
- worker：`{index, name, profile, capacity_mb, reserve_mb, speed_scale, slots}`；`budget_bytes = max(0, (capacity_mb − reserve_mb) × 1048576)`。
- 引擎状态：`now_ms`、`pending`（按 enqueue_seq 的请求索引列表）、每 worker `active`（job 列表）、`used_bytes`、`events`（bench-event-v1）。
- 事件堆（heapq，`(ts, seq, kind, payload)`）：`arrival`、`job_prefill_done`、`job_finished`。同一时刻按入堆序号 FIFO 打破平局。

### 3.2 流程

1. 所有请求的 `arrival` 事件按 `arrival_ms` 入堆（ts=arrival_ms，确定性）。
2. `arrival`：请求入 pending 队列；若「永久不可容纳」（见 3.3）→ 立即 `rejected`（`reason="capacity_exceeded"`）不入队；否则记 `enqueue_ms = now`。
3. 每次 `arrival` / `job_finished` 后调 `try_schedule(now)`：循环执行策略选择直到返回 `Wait`：
   - 计算每个 pending 请求的 **可调度性**：按 dispatch 模式检查是否有足够 free slots + 容量（ring 还要求 chunk 可容纳）；
   - 按 policy 选一个（见 3.4）；
   - `admitted` 事件（ts=now；带 `domain`）：CP=1 占 1 worker，或 ring 组占 `ring_k` worker；
   - 扣 `used_bytes`（需求 bytes；ring 按 per-worker chunk 需求）；排 `job_prefill_done` 事件。
4. `job_prefill_done`：发 `first_token` 事件；排 `job_finished` 事件（`now + steps × step_ms`；`steps = max(0, max_output_tokens − 1)`；steps=0 → 同刻 finished）。
5. `job_finished`：发 `finished` 事件（带 `output_tokens = max_output_tokens`）；释放 worker slot 与 `used_bytes`；`try_schedule(now)`。
6. 结束：pending 空且无活跃 job。`window_ms` 由 `aggregate` 自然计算（max ts − min trace arrival）。

### 3.3 容量与拒绝

- demand bytes = `(prompt_tokens + max_output_tokens) × bytes_per_token`（12288）。
- CP=1：存在 worker 满足 `demand ≤ budget`（容量可行性，与忙闲无关）→ 可调度；否则该请求在 cp1 模式下永久不可容纳 → rejected。
- ring（k = min(ring_k, len(workers))）：用 `allocate_by_capacity(prompt_tokens, [budget_bytes_i])` 得到 chunk tokens（k 域）；每域需求 = `(chunk_tokens_i + max_output_tokens) × bytes_per_token`；各域 `≤ budget_i` 才可容纳；否则 rejected。adaptive 模式下若单域不可容纳但 ring 可 → 走 ring；两者都不可 → rejected。
- 忙闲约束：worker `active_count < slots` 且 `used_bytes + 新需求 ≤ budget`（ring 要求组内每 worker 同时满足）。
- 注意：容量几何是模型级近似（真实 ring 的 D 侧账本 counts 少量 × 512 B，此处简化为每域 full `max_output_tokens × 12288`）；在 METRICS §12 注明。

### 3.4 策略（与 policy.rs 同构）

对「当前可调度」候选集合（pending 中满足 3.3 忙闲 + 容量条件者；fcfs 仅队首）：

- `fcfs`：只看 pending 队首；队首可调度 → 选它；否则 `Wait`（队首阻塞整个队列）。
- `capacity-greedy`：可调度候选中取 `demand_tokens = prompt_tokens + max_output_tokens` 最大者；平局按 `enqueue_seq` 再按 index。
- `slo-aware`：可调度候选中按（rank, key）最小：rank0 = 有 `slo_ttft_ms`（key = `enqueue_ms + slo_ttft_ms` 绝对值）；rank1 = 仅 `slo_tpot_ms`（key = `max_output_tokens × slo_tpot_ms`）；rank2 = 无 SLO（key = `enqueue_seq`）；平局 `enqueue_seq`。

### 3.5 服务时间（`sim/model.py`）

- **CP=1**（worker w）：
  - `prefill_ms = max(1.0, w.intercept_ms + w.ms_per_token × prompt) × w.speed_scale`
  - `decode_step_ms = w.decode_ms_per_step × w.speed_scale`
- **ring（k 域，chunk_i）**：
  - `prefill_ms = max_i((prompt − chunk_i) × wire_bytes_per_token_per_layer × layers) / (bw_kbytes_per_s × 1000) × 1000 + prefill_compute_ms`
    （bw 单位 10³ B/s；`max_i` 取 bottleneck worker；compute 用 006 median）
  - `decode_step_ms = (layers × (k−1)/k × wire_bytes_per_token_per_layer) / (bw × 1000) × 1000`
    （decode compute 未导出 → 0，注明）
- 单位与 006 口径一致（`kbytes_per_s = 10³ B/s`）。

### 3.6 输出

- `events`：`bench-event-v1`，经 `experiments.bench.schema.validate_event` 校验；`arrival` 带 `kind`/`prompt_tokens`，`admitted` 带 `domain`（ring: `"ring:0+1"`），`finished` 带 `output_tokens`。
- `report`：`aggregate(trace, events)` + `meta = {data_source: "simulator:e7-discrete-event", sim_config: {...}}`（CLI `sim run` 写 `sim_run_events.jsonl` / `sim_run_report.json`）。

## 4. 验证（FR-1003，`sim validate`）

- 2 节点配置：`workers=[{profile: mac-mps, capacity_mb: 8192, reserve_mb: 1536}, {profile: laptop-4060, capacity_mb: 6485, reserve_mb: 1536}]`（6485 取 005 cp1 workers_before 的 domain1 capacity_mb）；`bw = calibration.effective_bandwidth_kbytes_per_s`；`policy=fcfs`；`slots=1`。
- trace：`reports/005-e2-dispatch-comparison/raw/e2_trace.jsonl`；sha256 必须 = `61c6a6cc20f1358dbf103ce3582d2d68b4607f707a7b3561f0346dd77ce58b60`（否则 fail-closed 记 skipped）。
- 三臂：`ring` / `cp1` / `adaptive` → 每臂 sim metrics vs 005 `raw/<arm>_bench_report.json` 的 `metrics`。
- 对比字段：`window_ms, throughput.goodput_per_s, throughput.slo_met, latency.ttft_ms.p50, latency.ttft_ms.p99, latency.tpot_ms.p50, counts.finished, counts.rejected, counts.long_accepted`；每字段算 `sim, measured, abs_err, rel_err_pct`（measured=0 → rel null）。
- 逐请求：TTFT/TPOT sim vs measured（measured 事件同目录 `<arm>_events.jsonl`）。
- 009 single：`workers=[{profile: white-4090, capacity_mb: 22406, reserve_mb: 1536}]`、`cp1`、trace `reports/009-e5-homogeneous-baseline/raw/e5_trace.jsonl`（同 sha）vs `e5_single_bench_report.json`；标 `self_consistency=true`。
- 输出 `raw/sim_validation.json`（`e7-validation-v0`）：`{schema, generated_at, commit, arms: {ring, cp1, adaptive, single_4090: {config, sim_metrics, measured_metrics, errors, per_request, self_consistency}}, notes, skipped}`。

## 5. Sweep（FR-1004，`sim sweep`）

- 基准：`workers = 4 × white-4090（capacity 22406, reserve 1536）`、`bw=1500`、`long_ratio=0.25`、`slots=1`、`policy=fcfs`、`dispatch=adaptive`、trace：seed=101, n=64, long_ratio=0.25, short 32–64/2–4, long 2048–8192/4–8, arrival 0.5/s, SLO long ttft 5000 / tpot 200。
- `SWEEP_AXES`（单变量）：
  - `workers`: {1,2,4,8}；`hetero_ratio`: {1,2,4,8}（4 worker，最后一个 `speed_scale=ratio`）；
  - `bandwidth_kbytes_per_s`: {50, 145.438, 500, 1500, 5000, 50000}；
  - `long_ratio`: {0.0, 0.25, 0.5, 0.75, 1.0}（每个 ratio 重新 `gen-trace`，seed=101 固定保持确定性）；
  - `quota_slots`: {1,2,4}；
  每点三臂 `dispatch ∈ {cp1, adaptive, ring}`。
- 策略对照：基准场景 × `policy ∈ {fcfs, capacity-greedy, slo-aware}` × `dispatch ∈ {cp1, adaptive}`。
- 输出 `raw/sim_sweep.json`（`e7-sweep-v0`）：`{schema, generated_at, commit, base, trace_sha256, points: [{axis, value, dispatch, policy, params, metrics: {...}}], policy_table: [...], notes}`。
- 报告派生观察（在 `sim.report` 中算，不预写死）：带宽阈值（adaptive/ring goodput 首次 < cp1 的 bw 档）、workers 扩展性比值、hetero 衰减等。

## 6. 报告（FR-1005，`sim report`）

- `sim/report.py`：读 `raw/sim_calibration.json`、`raw/sim_validation.json`、`raw/sim_sweep.json`（缺 → 「skipped：未找到 raw」），渲染 `reports/010-e7-simulator/summary.md`（6 节）+ `cmd.txt`（命令/环境/关键结果摘要）。
- `docs/METRICS.md` §12「E7 仿真口径（010-e7-simulator）」：schema（e7-calibration-v0 / e7-validation-v0 / e7-sweep-v0）、校准参数来源、ring 时间模型、策略同构、validation 误差定义、诚实边界（仿真非实测；无显著性；模型简化）。
- 000 `tasks.md` M2.5 勾选 + 注记（S10-Z）。

## 7. 验证命令

- 单测：`python3 -m unittest discover -s sim/tests -p 'test_*.py' -v`；既有 `python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'`（≥166 不回归）。
- 编译：`python3 -m py_compile sim/*.py sim/tests/*.py experiments/bench/*.py`。
- 脚本：`bash -n scripts/run_e7_simulator.sh`；`PHASE=calibrate|validate|sweep|analyze|all` exit 0。
- 零 Rust：`git diff <009 close 17459d3>..HEAD -- rust/` 为空。

## 8. 风险与回退

- 拟合不稳（3–4 点 + 冷启动 outlier）→ 如实记录残差与 `n`；不硬调；报告 §5 写明误差来源。若 LS 截距为负 → 保留（引擎 clamp 到 1 ms），calibration JSON 注明 `intercept_may_be_negative: true`。
- 005/006/009 raw 缺失（被 gitignore）→ calibrate 写 `skipped`；validate/sweep 缺 calibration 时写 skipped 并 exit 0（`PHASE=all` 先 calibrate 再跑，故正常路径不缺）。
- 005 coordinator 串行行为与 sim 理想化调度差异大 → validation 如实报误差（预期 sim 对 cp1/adaptive 偏乐观、ring 由带宽模型主导较接近），不修改模型去凑数。
- sweep 点数 ~70（64 请求/点）→ 纯 Python 事件仿真在秒级；若慢则减 num_requests 至 48 并记录。
- 容量近似（ring 每域 full `max_output_tokens × 12288`）与真实 008 账本不同 → 在 METRICS §12 与 calibration notes 注明模型级近似。
