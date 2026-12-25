# 010 e7-simulator — E7 离散事件调度仿真器：实测校准 + 2 节点验证误差 + 策略空间 sweep

状态：closed（2026-12-25 开启并完成）
来源：`docs/specs/000-thesis-program/tasks.md` M2.5（**离散事件仿真器（E7）**：用实测参数校准，扫 worker 数/异构度/带宽/混合比/配额）+ 000 plan 实验矩阵 E7 行（策略空间全景 + 2 节点真实验证误差）+ `docs/METRICS.md` §5 E7 行（复用全部字段；仿真器输出同为 `bench-event-v1`，`meta.data_source` 填 `simulator:<name>`，实测与仿真分别出报告再对比）+ 005（E2 三臂 raw）、006（E4 带宽标定 / GQA wire）、008（E3 容量几何）、009（E5 单域基线 raw）。

## 1. 问题

- **实测点太少，撑不起「策略空间全景」**：E2（005）只有两域异构三臂（ring / cp1 / adaptive）4 请求 n=1；E5（009）只有 white RTX 4090 单域 4 请求基线。000 M2.5 要求扫 worker 数 / 异构度 / 带宽 / 混合比 / 配额五个维度，真机扫不起（硬件、时间、环境限制），且论文要回答「何时 CP 值得 / 何时更慢」。
- **已有实测参数可校准**：005 cp1 各域（Mac MPS / laptop 4060）的 per-request prefill / decode 服务时间；006 有效带宽 145.438 kB/s、GQA 展开 wire 3584 B/token/layer、crossover 区间；008 容量几何（12288 B/token、reserve 1536 MiB、ceilings）；009 white 4090 单域服务时间。没有用这些参数校准过的离散事件仿真器，也没有规范化的 sweep 口径。
- **没有「仿真 vs 真实」的误差标定就没有可信度**：E7 必须报告 2 节点（Mac MPS + laptop 4060）真实三臂的验证误差，诚实暴露模型简化。

## 2. 用户与场景

- 论文作者：E7 一节需要（a）校准参数表与来源（raw 路径 + sha256 + 拟合残差）；（b）2 节点真实验证误差表（sim vs 005 三臂、sim vs 009 single）；（c）五维 sweep 表与阈值结论（worker 数 / 异构度 / 带宽 / 混合比 / 配额）。
- 复现者：`PHASE=all bash scripts/run_e7_simulator.sh` 离线一条命令复跑（只读本地 raw，不触网）。
- 审稿 / 答辩：仿真参数逐项可追溯到实测 raw；误差如实报告（含误差方向与来源）；仿真结果一律标 `data_source=simulator:*`，不写成实测。

## 3. 功能需求（FR）

### FR-1001 校准（`sim calibrate`）

- 从本地 005/006/008/009 raw 提取校准参数，写 `raw/sim_calibration.json`（schema `e7-calibration-v0`）：
  - **CP=1 worker profile**（`mac-mps`、`laptop-4060`、`white-4090`）：从 bench events 的 `admitted→first_token`（prefill ms）与 `first_token→finished`（decode ms）提取 per-request 样本；拟合 `prefill_ms = intercept_ms + ms_per_token × prompt_tokens`（最小二乘；样本 <2 时按单点过原点并标 `fit=origin_single_point`）；`decode_ms_per_step = median(decode_ms / max(1, output_tokens − 1))`；记录拟合残差、样本数、`capacity_mb` / `effective_capacity_mb` / `backend`（从对应 workers json 读取）。
  - **ring 参数**：`layers=24`、`wire_bytes_per_token_per_layer=3584`（GQA 展开）、`bytes_per_token_per_layer_kv=512`、`effective_bandwidth_kbytes_per_s`（006 `bandwidth.calibration.kbytes_per_s` 实测标定）、`prefill_compute_ms`（006 workers `compute_ms_total` 的 median）。
  - **容量几何**：`bytes_per_token = layers × bytes_per_token_per_layer` = 12288、`reserve_mb=1536`、请求 demand = `(prompt_tokens + max_output_tokens) × bytes_per_token`（与 005 `total_kv` 字段一致）。
  - 每个参数记录来源（raw 相对路径 + sha256）；缺失 raw 写入 `skipped` 列表并 exit 0（不崩）。
- 005 cp1 的 domain 归属从 coordinator log 的 `standalone request <id> domain <d>` 行解析（4/4 必须可解析，否则 fail-closed 记录）。

### FR-1002 离散事件引擎（`sim run`）

- 新建 `sim/` Python 包（纯 stdlib，零 Rust）：事件驱动（heapq）模拟请求池：`arrival → pending queue → admitted（prefill 开始）→ first_token（prefill 结束）→ decode steps → finished（释放）`。
- 输入：bench trace JSONL、sim config（workers 列表：profile / capacity_mb / reserve_mb / speed_scale；`bandwidth_kbytes_per_s`；`dispatch_mode ∈ {cp1, ring, adaptive}`；`policy ∈ {fcfs, capacity-greedy, slo-aware}`；`slots_per_worker` 配额（默认 1）；`ring_k`（默认全部 worker））。
- 语义：
  - **容量账本**：请求 demand bytes = `(prompt_tokens + max_output_tokens) × 12288`；worker budget = `(capacity_mb − reserve_mb) × 1 MiB`；CP=1 需单域 budget 足够；ring 按 `allocate_by_capacity`（008 已有函数）分 chunk 判每域可容纳；永久放不下 → `rejected`（reason=capacity_exceeded）。
  - **CP=1 服务时间**：`max(min_prefill_ms, intercept + ms_per_token × prompt)`；decode 每 step = `decode_ms_per_step`；均乘 worker `speed_scale`。
  - **ring 组（k 域）**：chunk 按 capacity-aware 分配；每 worker prefill recv bytes = `(prompt − own_chunk) × 3584 × layers`，时间 = `max_worker(recv) / bw + prefill_compute_ms`；decode per step recv = `layers × (k−1)/k × 3584` B，时间 = `recv / bw`（decode compute 未被 006 导出 → 0，注明）；组占用 k 个 worker 的 slot。
  - **策略语义与 `rust/src/distributed/policy.rs` 同构**：fcfs（只看队首，队首不可调度则等待）；capacity-greedy（可调度者中 demand 最大）；slo-aware（`slo_ttft` 按 deadline `enqueue_ms + slo_ttft_ms` 升序 → 仅 `slo_tpot` 按 `max_tokens × slo_tpot_ms` → 无 SLO 按 enqueue_seq）。
  - **dispatch**：cp1 只做 CP=1；ring 每请求占 ring_k 域；adaptive：可单域容纳则 CP=1，否则 CP=ring_k 组。
  - 输出 `bench-event-v1` 事件（arrival/admitted/first_token/finished + 可选 `prompt_tokens` / `output_tokens` / `kind` / `domain`）+ `aggregate`（复用 `experiments.bench.metrics.aggregate`）→ 报告 `meta.data_source = "simulator:e7-discrete-event"`。
- 确定性：同 trace / 同 config → 逐字节一致的事件与指标。

### FR-1003 2 节点验证误差（`sim validate`）

- 配置：2 worker = mac-mps（8192 MiB，reserve 1536，profile `mac-mps`）+ laptop-4060（6485 MiB，reserve 1536，`laptop-4060`；取 005 cp1 `workers_before` 值，005 三臂实测记录为 6485 / 6505 / 6325 MiB 波动，统一取 cp1 基线）；bw 145.438（取校准 `ring.effective_bandwidth_kbytes_per_s`）；policy fcfs；slots 1；trace = 005 默认 trace（`raw/e2_trace.jsonl`，sha256 `61c6a6cc…`；缺失或 sha 不匹配 → fail-closed 记 `skipped`，不现场重新生成）。
- 三臂：ring / cp1 / adaptive，与 005 实测 `raw/<arm>_bench_report.json` 对比字段：`window_ms`、`throughput.goodput_per_s`、`throughput.slo_met`、`latency.ttft_ms.p50/p99`、`latency.tpot_ms.p50`、`counts.*`；输出 `raw/sim_validation.json`（schema `e7-validation-v0`）：每臂 sim vs measured、abs / rel 误差、逐请求 TTFT / TPOT 对比。
- 加 009 single：1 worker = white-4090（22406 MiB，reserve 1536），cp1，同 trace 对比 `e5_single_bench_report.json`；标注 `self_consistency=true`（参数与验证同源）。
- 误差如实报告：不隐藏大误差、不调参硬拟合；注明模型简化（无 coordinator 协作循环串行、无冷启动、无动态容量抖动）。

### FR-1004 策略空间 sweep（`sim sweep`）

- 基准场景：4 workers（white-4090 profile，22406 MiB），bw 1500 kB/s，long_ratio 0.25，slots 1，policy fcfs，dispatch adaptive；合成 trace（`gen-trace`，seed=101，64 请求，short 32–64 / 2–4 tok，long 2048–8192 / 4–8 tok，arrival 0.5/s，long SLO ttft 5000 ms / tpot 200 ms）。
- 扫 5 维度（单变量扫，其余取基准）：
  1. `workers` ∈ {1, 2, 4, 8}；
  2. `hetero`（slow worker 速度比）∈ {1, 2, 4, 8}（4 worker，1 个 slow worker 的 `speed_scale`）；
  3. `bandwidth` ∈ {50, 145.438, 500, 1500, 5000, 50000} kB/s；
  4. `long_ratio` ∈ {0.0, 0.25, 0.5, 0.75, 1.0}（每个 ratio 重新生成 trace）；
  5. `quota`（`slots_per_worker`）∈ {1, 2, 4}；
  每点跑 dispatch ∈ {cp1, adaptive, ring}。另加策略对照：基准场景 × policy ∈ {fcfs, capacity-greedy, slo-aware} × dispatch ∈ {cp1, adaptive}。
- 输出 `raw/sim_sweep.json`（schema `e7-sweep-v0`）：每点 params + metrics 子集（goodput、TTFT p50/p99、TPOT p50、slo_met、completed、long_acceptance、window_ms、rejected），确定性可复现。
- 报告须汇总：worker 数扩展性、异构度衰减、带宽阈值（ring / adaptive 何时劣于 cp1）、混合比、配额、策略差异。

### FR-1005 报告与文档（`sim analyze`）

- `reports/010-e7-simulator/summary.md`（生成器读 raw；缺 raw 写 skipped 不崩），节：
  1. 输入与校准（参数表 + 来源 raw + sha256 + 拟合残差）；
  2. 2 节点验证误差（三臂 sim vs measured + 误差表 + 009 single 自洽）；
  3. 五维 sweep 表 + 关键阈值；
  4. 策略对照；
  5. 诚实边界；
  6. 复现命令。
- `reports/010-e7-simulator/cmd.txt`；`docs/METRICS.md` §12「E7 仿真口径（010）」；000 tasks M2.5 注记。

## 4. 非目标（明确不做）

- 不替代实测：仿真输出一律 `data_source=simulator:*`，不写成实测结论；不宣称 sim 曲线为物理实测。
- 不做统计显著性 / 置信区间（单种子确定性 sweep）；不做多次重复 CI。
- 不建模 coordinator 协作循环串行 / 冷启动 / 动态容量抖动 / 网络抖动（误差在报告 §5 如实报告）。
- 不做 RL（E6 / 007）；不改 Rust（零 Rust 改动）；不改 005/006/008/009 已有产物与 raw 定义。
- 不把容量墙写成「CP 必须」：对 Qwen2-0.5B 真实容量下绑定约束是模型上下文 131072；仿真超容量场景仅为模型级探索，单独标注。

## 5. 验收总则

- Python：`python3 -m py_compile sim/*.py sim/tests/*.py experiments/bench/*.py` OK；新单测 + 既有 `unittest discover -s experiments/bench/tests`（≥166 不回归）+ `unittest discover -s sim/tests` 全绿。
- 脚本：`bash -n scripts/run_e7_simulator.sh` OK；`PHASE=calibrate|validate|sweep|analyze|all` 全部 exit 0（缺 raw 写 skipped 不崩；不触网）。
- 报告含 commit、命令、校准来源、验证误差、sweep 表、诚实边界；`raw/` 不入库；零 Rust 改动。
- 每个任务一个 commit + tasks 勾选 + graph-memory 记 evidence（source 含 commit 与命令）。
