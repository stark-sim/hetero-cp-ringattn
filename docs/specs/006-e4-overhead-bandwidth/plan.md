# 006 e4-overhead-bandwidth — 技术方案

## 0. 总体思路

在 `experiments/bench` 包内新增两个纯 Python 3.9 stdlib 模块：

- `overhead.py`：解析 coordinator trace + ring worker 日志，输出**阶段分解**（admit / prefill / decode）与**通信 vs 计算分解**（逐层 recv/compute 汇总到请求级）。
- `wire.py`：GQA KV 字节模型（紧凑 vs 按 attention heads 展开）、观测字节膨胀核对、有效带宽标定、带宽扫描与 crossover 计算。

shell 脚本 `scripts/run_e4_overhead_analysis.sh` 先（可选）触发 005 的 ring 臂实跑，再调用 `cli.py overhead` 产出 `reports/006-e4-overhead-bandwidth/raw/e4_overhead_report.json`；报告 `summary.md` 基于该 JSON 写数值表与诚实边界。**不改 Rust 生产代码**（基线 = 005 收尾 `b4cc9e2` 之后不变）。

数据流：

```
005 raw/ring_{trace.jsonl,worker0.log,worker1.log,drive/request_map.jsonl}
         │                         │
         ▼                         ▼
  phase_breakdown(trace)   parse_ring_worker_log(worker logs) ──(block→request 对齐)──> comm/compute 汇总
         │                         │
         └───────> overhead_report.json <──── wire.py：几何→紧凑/展开字节；标定 bw；扫描；crossover
```

---

## 1. FR-601 日志解析与开销分解（`experiments/bench/overhead.py`）

### 1.1 日志格式（005 实测侦察）

worker 日志每个 ring prefill 层固定两行（无时间戳）：

```
[ring_attention] round 0 layer 0: received micro_block 1/1, 186368 bytes (last)
[ring_attention] layer 0 Phase 2 summary: 1 micro blocks, avg recv=1855.77ms, avg compute=8.21ms, recv/compute=225.90x
```

- 每个请求 24 层（L=24），`round` 恒 0；4 个请求 → 每 worker 96 组 = 4 block；block 内 layer 0..23 递增，回绕到 layer 0 即新 block。
- 每层 bytes = 对端 chunk 的 wire 字节；同请求两 worker 的 bytes 分别对应对方 chunk（如 105 token 分 53/52 → worker0 收 52×512×7=186,368，worker1 收 53×512×7=189,952）。
- decode 走 `StationaryDecode`，日志只有 `stationary decode stats: ... layers=24 domains=2 starter_layers=12 middle_layers=0 finisher_layers=12 sends=12 recvs=12 expected_hops_per_layer=1`，**没有**逐层 recv ms/bytes；decode 字节只能由模型推导并在报告标注。

### 1.2 纯函数

```python
_RX_BYTES = re.compile(r"\[ring_attention\] round (\d+) layer (\d+): received micro_block (\d+)/(\d+), (\d+) bytes")
_RX_SUM = re.compile(r"\[ring_attention\] layer (\d+) Phase 2 summary: (\d+) micro blocks, avg recv=([0-9.]+)ms, avg compute=([0-9.]+)ms, recv/compute=([0-9.]+)x")

def parse_ring_worker_log(text): ...
def phase_breakdown(trace_records): ...
def summarize_ring_blocks(blocks, trace_records, n_layers): ...
```

- `parse_ring_worker_log`：逐行扫描，遇到 bytes 行缓存 pending（round/layer/micro_blocks/bytes），遇到 summary 行必须匹配同一 layer 且 pending 存在 → 产出 `LayerReceipt` dict；`micro_blocks != i` 或 `i != k` 非 1/1 时仍记录但不强行校验（avg 是每 micro block 均值，汇总时乘 micro_blocks）；任何 pending 悬空（文件结束/遇到下一个 bytes 行前未配对）或 layer 号既非 `prev+1` 也非回绕（`0`）时报 `ValueError`。block 归属：首层 layer==0 开新 block；block 序号 0..K-1。
- `phase_breakdown`：对每条 trace 记录读取 `enqueued_elapsed_ms`、`group_formed_elapsed_ms`、`prefill_accepted_elapsed_ms`、`completed_elapsed_ms`、`decode_steps`、`request_id`、`trace_id`、`prompt_tokens`。仅当相邻坐标都 > 0 时计算差值，否则该段 `None`；任何坐标差 < 0 抛 `ValueError`。
- `summarize_ring_blocks`：把 `blocks` 依次对齐到「非拒绝且有 completed 的请求」（按 request_id 升序）；每个 block 必须恰好 `n_layers` 层；汇总 `bytes_recv_total`（sum bytes）、`recv_ms_total`（sum recv_ms×micro_blocks）、`compute_ms_total`（sum compute_ms×micro_blocks）、`recv_compute_ratio_total = recv_ms_total / compute_ms_total`（compute=0 时为 None）、`compute_share = compute/(recv+compute)`；`trace_id` 取自 trace 记录。

### 1.3 CLI

`cli.py` 增加子命令：

```
overhead --coord-trace <ring_trace.jsonl> [--worker-log name=path ...]
         --out-json <report.json> [--out-md <report.md>]
         [--layers 24] [--heads 14] [--kv-heads 2] [--head-dim 64] [--elem-bytes 2]
```

输出 JSON 结构（版本 `e4-overhead-v0`）：

```json
{
  "schema": "e4-overhead-v0",
  "meta": {"layers": 24, "heads": 14, "kv_heads": 2, "head_dim": 64, "elem_bytes": 2,
           "bytes_per_token_per_layer_kv": 512, "gqa_expansion": 7},
  "phase_breakdown": [{"request_id": 1, "trace_id": "r00000", "prompt_tokens": 105,
                        "enqueued_ms": 1529, "formed_ms": 1531, "prefill_accepted_ms": 35026,
                        "completed_ms": 38673, "admit_ms": 2, "prefill_ms": 33495, "decode_ms": 3647,
                        "decode_steps": 1}],
  "workers": {"worker0": {"blocks": [{"request_id": 1, "trace_id": "r00000", "layers": 24,
                                       "bytes_recv_total": 4473600, "recv_ms_total": ..., "compute_ms_total": ...,
                                       "recv_compute_ratio_total": ..., "compute_share": ...}]}},
  "wire_check": {"observed_bytes_per_block": [...], "expanded_model_bytes": [...], "compact_model_bytes": [...],
                 "expanded_matches": true, "inferred_expansion": 7.0},
  "bandwidth": {"calibration": {"n": ..., "bytes_per_s": ..., "kB_per_s": ..., "effective_kB_per_s_points": [...]},
                "sweep": [...], "crossover": {...}}
}
```

（具体数值由实跑填；unit test 对结构与数值断言。）

---

## 2. FR-602 GQA wire 字节模型与带宽敏感（`experiments/bench/wire.py`）

- 几何：Qwen2-0.5B `layers=24, num_attention_heads=14, num_kv_heads=2, head_dim=64, element_size_bytes=2`（bf16）。
  - 紧凑每 token 每层：`2 × 2 × 64 × 2 = 512` B；展开每 token 每层：`512 × 7 = 3584` B。
  - 单层单向一跳（prefill）：`peer_chunk_tokens × wire_per_token_per_layer`；24 层累加为 `prefill_bytes_per_hop_total = Σ_layers peer_tokens × ...` = `peer_tokens × 24 × 512 × 7`。
  - decode 单步一跳（1 token）：`layers_owned × 512 × 7`；stationary decode `starter_layers=12 + finisher_layers=12`，每域每步 sends=12/recvs=12，模型估算每域每 decode step 发送 12×3584 = 43,008 B、接收同样量级（标注为模型推导）。
- 观测核对：日志 bytes = `peer_chunk_tokens × 512 × expansion`；用 trace / coordinator admission 日志里的 chunks 反推 peer tokens（或由相邻请求 bytes 反推整数 tokens，向下整除如 186368/3584=52 校验余数 0）；`expanded_matches` 要求全部 block 余数 0 且隐含 token 数与 coordinator `p_kv`/`bytes_per_token_per_layer` 一致。
- 标定：样本取各层的 `(bytes, recv_ms)`（日志给出的 avg recv 是该层 micro block 均值，1/1 时等于总时长）；过原点最小二乘求 `bytes_per_s`；同时给出逐点有效带宽统计（kB/s）。
- 扫描：对展开与紧凑两种 wire，给定每请求 prefill `bytes_total` 与 `compute_ms_total`（来自 S1 实测），扫 `bandwidths_kB_per_s = [50, 100, 150, 200, 500, 1000, 10000, 100000]`（= 0.05–100 MB/s）输出预测 prefill ms。
- crossover：以 cp1 实测 prefill 时间（同 trace 请求或 004/005 cp1 对照）为 baseline，求 `bytes_total / bw + compute == baseline` 的 `bw`；baseline 不大于 compute floor 时返回 `None` 并说明「compute 主导，任何带宽下不劣于 baseline」。
- 单测（`tests/test_wire.py`）：字节公式/非法参数/膨胀因子；`infer_observed_expansion`；标定零点与最小二乘手工值；扫描单调性；crossover 解析解与无解分支；decode 单步字节。

---

## 3. FR-603 脚本与报告

### 3.1 `scripts/run_e4_overhead_analysis.sh`

- `set -euo pipefail`；`PHASE=${PHASE:-all}`（`ring|analyze|all`）；`REPO_ROOT` 自动定位；`RAW_DIR=reports/006-e4-overhead-bandwidth/raw`；`E2_RAW=reports/005-e2-dispatch-comparison/raw`。
- `ring` 阶段：若 `SKIP_RING=1` 且 `$E2_RAW/ring_trace.jsonl` 等存在则跳过；否则 `PHASE=ring bash scripts/run_e2_dispatch_compare.sh`（沿用 005 两域启停、端口 29710–29712/18190，不复制逻辑）。
- `analyze` 阶段：校验 `$E2_RAW/ring_trace.jsonl`、`ring_worker0.log`、`ring_worker1.log` 存在（缺失 fail-closed 并提示先 `PHASE=ring`/`SKIP_RING=0`）；运行：
  ```
  python3 -m experiments.bench.cli overhead --coord-trace $E2_RAW/ring_trace.jsonl \
    --worker-log worker0=$E2_RAW/ring_worker0.log --worker-log worker1=$E2_RAW/ring_worker1.log \
    --out-json $RAW_DIR/e4_overhead_report.json --out-md $RAW_DIR/e4_overhead_report.md
  ```
  并调用 compare 侧读 cp1 prefill baseline（005 raw 的 `cp1_trace.jsonl` 若存在则取均值/逐请求；不存在则报告标 `n/a` 不补算）。
- trace 检查：`ring_trace.jsonl` 应含 4 请求；脚本打印每阶段摘要行（request_id、prefill_ms、decode_ms、bytes、recv/compute）。

### 3.2 报告 `reports/006-e4-overhead-bandwidth/{cmd.txt,summary.md}`

- `cmd.txt`：基线与 005 raw 时间、`SKIP_RING` 设置、完整命令、环境（两域拓扑/端口）。
- `summary.md` 必含：
  1. 阶段分解表（coordinator trace 四坐标差，4 请求各列 admit/prefill/decode）；
  2. 通信 vs 计算分解表（worker0/worker1 每请求 bytes_recv_total、recv_ms_total、compute_ms_total、compute_share、recv/compute）；
  3. wire 核对表（observed bytes vs expanded model vs compact model，膨胀 7×）；
  4. 带宽标定（有效带宽点、过原点拟合、残差/离散度）；
  5. 带宽扫描表（展开 vs 紧凑，0.05–100 MB/s）与 crossover 相对 cp1 的阈值；
  6. 诚实边界（spec S4 四条逐条写明 + 与预期不符项）。
- `raw/` 不入库（已有 `.gitignore` 规则 `reports/**/raw/`）。

---

## 4. FR-604 文档口径

`docs/METRICS.md` 追加 `### 9. E4 开销分解与带宽敏感口径（006）`（置于 §8 之后）：

- 阶段分解数据源：coordinator trace（`enqueued/formed/prefill_accepted/completed`）；`bench-event-v1` 的 `bytes_in/bytes_out` 仍为 `null`/`n/a`，E4 的字节来自 worker `[ring_attention]` 日志（每层 `received micro_block ... bytes`），归属实验报告而非事件 schema。
- 线字节口径：`bytes_per_token_per_layer_kv = 2 × num_kv_heads × head_dim × element_size_bytes`；当前 Rust ring wire 以 attention heads 展开（观测 7×）；紧凑 wire 影响评估只做模型，不改 Rust。
- 带宽敏感口径：实测 (bytes, recv_ms) 标定有效带宽 + 线性模型扫描，标注「模型曲线，非物理限速注入」。

---

## 5. 验证命令

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
bash -n scripts/run_e4_overhead_analysis.sh
SKIP_RING=1 PHASE=analyze bash scripts/run_e4_overhead_analysis.sh   # 复用 005 ring raw
PHASE=all bash scripts/run_e4_overhead_analysis.sh                    # 需 network/ssh 权限时重跑
```

---

## 6. 风险与回退

- **worker 日志格式**：解析依赖 `[ring_attention]` 两行文本；格式不匹配时 fail-closed（抛错），不静默丢数据；单测用固定夹具覆盖。
- **block 对齐**：worker 日志无 request_id，按出现顺序对齐到已完成请求；若并发 ring 组或请求乱序，对齐会错误——本规格明确只支持单请求串行 ring（005/004 观测行为），并在报告注明；不对齐即 fail-closed（层数不匹配/数量不匹配）。
- **decode 字节**：无逐层 recv 数据，只按几何+stationary stats 模型推导，报告表标注「模型推导，非日志实测」。
- **带宽标定**：日志 recv ms 包含网络+序列化+调度抖动，过原点拟合只是有效吞吐估计；报告同时给逐点有效带宽离散度，不宣称精确物理带宽。
- **重跑 ring 成本**：ring 4 请求约 100 s + 启停，约 2–3 分钟；默认分析阶段可 `SKIP_RING=1` 复用已有 raw，无 raw 时 fail-closed。
- **零 Rust 改动**：发现需要改 transport/日志格式的问题，单独建任务记录，不回改基线。
- **回退**：删除新增模块/测试/脚本/报告即可；既有 67 tests 不受影响。
