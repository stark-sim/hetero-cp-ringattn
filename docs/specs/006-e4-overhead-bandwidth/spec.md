# 006 e4-overhead-bandwidth — E4 开销分解、GQA wire 膨胀与带宽敏感

状态：closed（2026-12-25 完成；S6-Z 汇总见 tasks.md，图记忆 evidence-e4-overhead-bandwidth-s6-4-20261225 / evidence-e4-overhead-bandwidth-s6-z-20261225）
来源：`docs/specs/000-thesis-program/tasks.md` M2.2（E4：传输字节、阶段耗时、限速注入曲线；GQA wire 修正影响评估）+ 000 plan 实验矩阵 E4 行（GQA wire 膨胀修正前后、LAN vs 限速链路；传输字节、阶段耗时、CP 阈值曲线）+ 005 实跑侦察（ring worker 日志逐层记录 `received micro_block ... bytes` 与 `Phase 2 summary avg recv/compute`；coordinator trace 有 enqueued/formed/prefill_accepted/completed 四坐标）。

## 1. 问题

- 004/005 只给出端到端墙钟（ring 4 请求窗口 ≈ 100.4 s vs cp1/adaptive ≈ 4.6–5.4 s），没有结构化回答「慢在哪」：排队/准入/prefill/decode 各占多少、通信 vs 计算各占多少、每层每跳传了多少字节。
- 005 ring worker 日志里已有逐层 recv bytes、avg recv ms、avg compute ms，但没有解析/聚合工具；人工 grep 无法复现、无法进报告表。
- 模型是 GQA（Qwen2-0.5B：24 层、14 attention heads、2 KV heads、head_dim 64、bf16）。紧凑 KV 布局每 token 每层 = `2 × 2 × 64 × 2 = 512` 字节；005 ring 日志每层每跳却是 `186,368 = 52 tokens × 512 × 7` 字节——说明线上按 attention heads 展开了 7×（`num_heads / num_kv_heads`）。M2.2 要求评估「GQA wire 修正」能省多少字节、时间与带宽阈值。
- 物理限速注入（macOS `dnctl`/`pfctl`、Linux `tc`）需要 root 或链路整形权限，当前两台机器不假设具备；需要一条可复现的替代路径：用实测 (bytes, recv_ms) 点标定有效带宽，再按线性字节模型扫描带宽得到曲线，并明确标注「模型曲线，非新物理注入」。
- 005 的 `runtime.py` 明确不伪造 `bytes_in/bytes_out`（trace 无线上字节）；E4 的传输字节证据只能来自 worker 逐层日志，需要独立解析口径。

## 2. 用户与场景

| 场景 | 触发 | 期望 |
|---|---|---|
| S1 开销分解 | 005 ring/cp1 raw 或 `PHASE=ring` 重跑产物 | 一条命令输出每请求阶段分解（admit/prefill/decode）与每请求/每层 comm(recv) vs compute 汇总，数值与原始日志可逐项核对 |
| S2 GQA wire 核对 | 已知模型几何 + chunk 划分 + worker 日志 | 模型计算的「展开 wire 字节」与日志 `received micro_block ... bytes` 精确相等；给出膨胀因子 7 与紧凑字节 |
| S3 带宽敏感曲线 | 实测点标定有效带宽 + 扫描带宽 | 输出 ring prefill/decode 预测时延 vs 带宽曲线（当前展开 wire 与紧凑 wire 两条）、相对 CP=1 的 crossover 带宽、标定出的有效带宽与拟合残差 |
| S4 诚实解读 | 报告与论文 | 明确边界：曲线为实测标定的解析模型非物理限速注入；零 Rust 改动；样本仅 1 次 ring run（4 请求×2 worker×24 层）；仅 Qwen2-0.5B 几何；decode 字节为模型推导（日志只有 sends/recvs 计数） |

## 3. 功能需求（FR）

- **FR-601 日志解析与开销分解（`experiments/bench/overhead.py`，纯 Python 3.9 stdlib）**
  - `parse_ring_worker_log(text) -> list[dict]`：解析 worker 日志中 `[ring_attention] round R layer L: received micro_block i/k, B bytes` 与紧随的 `[ring_attention] layer L Phase 2 summary: M micro blocks, avg recv=Xms, avg compute=Yms, recv/compute=Zx`，按顺序配对为层事件 `{block, round, layer, micro_blocks, bytes, recv_ms, compute_ms, ratio}`；新 block 以 layer 序列回绕（`layer == 0` 且已有前一条）切分；不完整配对（只有 bytes 行无 summary 行、层号非递增且非回绕）fail-closed 抛 `ValueError`；非 `[ring_attention]` 行忽略。
  - `phase_breakdown(trace_records) -> list[dict]`：由 coordinator trace 每请求派生 `admit_ms = formed − enqueued`、`prefill_ms = prefill_accepted − formed`、`decode_ms = completed − prefill_accepted`、`total_ms = completed − enqueued`，保留原始坐标；未完成/缺坐标（0 或缺失）字段为 `None` 不补算；出现负差值 fail-closed。
  - `summarize_ring_blocks(blocks, trace_records, n_layers) -> list[dict]`：按出现顺序把 worker 的 block 对齐到已完成请求（数字 `request_id` 升序）；校验每 block 层数 == `n_layers`；汇总每请求 `bytes_recv_total`、`recv_ms_total`（各层 avg recv 求和，1 micro block 时为精确和）、`compute_ms_total`、`recv_compute_ratio_total`、`compute_share = compute/(recv+compute)`；block 数与已完成请求数不一致时 fail-closed。
  - CLI 子命令 `overhead --coord-trace <trace.jsonl> [--worker-log name=path ...] --out-json <...> [--out-md <...>] --layers 24`：输出阶段分解 + 每 worker block 汇总；不读写网络、不依赖 raw 路径写死。

- **FR-602 GQA wire 字节模型与带宽敏感（`experiments/bench/wire.py`，纯 Python 3.9 stdlib）**
  - `kv_bytes_per_token_per_layer(num_kv_heads, head_dim, element_size_bytes) = 2 × num_kv_heads × head_dim × element_size_bytes`（fail-closed：非正数）。
  - `gqa_wire_expansion(num_attention_heads, num_kv_heads)`：整除校验，返回 `num_attention_heads // num_kv_heads`。
  - `wire_bytes_per_hop(peer_tokens, expansion, num_kv_heads, head_dim, element_size_bytes)`：单层单向一跳的字节（不含 ACK/帧头）。
  - `infer_observed_expansion(observed_bytes, peer_tokens, compact_bytes_per_token_per_layer) -> float`：观测字节 / 紧凑字节，用于核对 7×。
  - `calibrate_bandwidth(samples) -> dict`：`samples = [(bytes_recv, recv_ms)]`；过原点最小二乘斜率 `bytes_per_s`（= Σb·t / Σt² 的反演，t 秒）与 `kB_per_s`、`n`、逐点 `effective_kB_per_s = bytes/recv_s` 列表；空样本或非正时间 fail-closed。
  - `predict_ring_ms(bytes_total, compute_ms, bytes_per_s) -> float = bytes_total / bytes_per_s × 1000 + compute_ms`。
  - `sweep_bandwidth(bytes_total, compute_ms, bandwidths_kB_per_s) -> list[{bandwidth_kB_per_s, pred_ms}]`。
  - `crossover_bandwidth_kB_per_s(bytes_total, compute_ms, baseline_ms) -> Optional[float]`：解 `predict_ring_ms == baseline_ms`；`baseline_ms <= compute_ms` 时无有限 crossover 返回 `None`；`bytes_total <= 0` fail-closed。
  - CLI：`overhead` 报告内可选 `--geom` 参数（或 `wire-model` 子命令）输出 wire 核对与扫描表；默认几何 Qwen2-0.5B（layers 24 / heads 14 / kv_heads 2 / head_dim 64 / elem 2）。
  - 验收：模型字节与 005 实跑日志逐 block 核对（worker0/1 各 4 block：186,368 / 189,952 / 182,784 / 68,096 …，即 `peer_tokens × 512 × 7`）；紧凑字节 = 展开 / 7；标定/扫描/交叉点为纯函数单测。

- **FR-603 E4 实跑数据与报告（`scripts/run_e4_overhead_analysis.sh` + `reports/006-e4-overhead-bandwidth/`）**
  - 脚本 `PHASE=ring|analyze|all`（默认 `all`）：`ring` 调 `PHASE=ring bash scripts/run_e2_dispatch_compare.sh` 产出/更新 005 raw 下的 ring 臂（或复用已存在 raw 时 `--reuse` 语义由 `SKIP_RING=1` 控制）；`analyze` 对 `reports/005-e2-dispatch-comparison/raw/{ring_trace.jsonl,ring_worker0.log,ring_worker1.log,ring_drive/request_map.jsonl}` 运行 `python3 -m experiments.bench.cli overhead` 并生成 `raw/e4_overhead_report.json`（+ md 草稿）；`all` 串联两者。
  - 报告 `reports/006-e4-overhead-bandwidth/{cmd.txt,summary.md}`：commit、命令、阶段分解表（4 请求）、逐层/逐请求 recv vs compute 表（两 worker）、wire 字节核对表（observed vs expanded model vs compact）、带宽标定（有效带宽、拟合）、带宽扫描表（0.05/0.1/0.15/0.2/0.5/1/10/100 MB/s，展开 vs 紧凑）、crossover 带宽、诚实边界（spec S4 四条 + 任何与预期不符项）。
  - `raw/` 不入库（沿用 `.gitignore` 的 `reports/**/raw/`）；`bash -n` OK；`py_compile` + `unittest discover` 全绿。

- **FR-604 文档口径**
  - `docs/METRICS.md` 增「§9 E4 开销分解与带宽敏感口径（006）」：说明字节证据来源是 worker `[ring_attention]` 日志（不是 `bench-event-v1` 的 `bytes_in/bytes_out`，该字段继续为 `null`/`n/a`）；阶段分解用 coordinator trace 四坐标差；带宽曲线是「实测点标定 + 线性扫描」的模型口径。
  - 000 `tasks.md` M2.2 注记 006 完成（收尾时勾选）。

## 4. 非目标（明确不做）

- 不改 Rust 生产代码 / 协议 / worker（GQA 紧凑 wire 只是**影响评估**，不实施、不实跑 compact wire；Rust 代码保持 004/005 收尾状态）。
- 不做物理限速注入（dnctl/pfctl/tc 需 root；不写 `sudo`）；不做 LAN 对照新硬件（无第三台机器；历史 Tailscale 自然带宽点已在 005/004 记录）。
- 不做多模型几何实测（仅 Qwen2-0.5B 24 层；Qwen2.5-7B 几何只允许写在模型参数说明中，不声称实测）。
- 不做 E3 容量扫描、E5 同构基线、E7 仿真器、RL 调度（另开规格）。
- 不做统计显著性检验；不把模型曲线写成实测结论。

## 5. 验收总则

- Python：`python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py` OK；`python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` 全绿（不低于 005 基线 67 tests）。
- 脚本：`bash -n scripts/run_e4_overhead_analysis.sh` OK；`PHASE=all`（或 `SKIP_RING=1 PHASE=analyze` 复用已有 raw）产出报告且不伪造缺失字段。
- 每个任务一个 commit + tasks 勾选 + graph-memory 记 evidence（source 含 commit 与命令）。
- 报告含 commit、命令、数值表、诚实边界；未实证不写成结论。
