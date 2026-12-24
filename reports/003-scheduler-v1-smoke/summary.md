# 003 scheduler-v1 / S1-5 — 两域冒烟 + G1/G2 记录

- 日期：2026-12-25 凌晨（本地 CST）
- 代码基线：`308980f`（S1-4 控制面实现）+ `d48fc16`（S1-4 graph evidence）。
  运行前工作区只有 S1-5 自己的改动（G2 单测、`docs/CAPACITY_MODEL.md`、`.gitignore`、
  新脚本 `scripts/run_scheduler_v1_smoke.sh`、`scripts/compare_logits_dir.py` 的纯 Python
  回退），**没有**生产控制面 / 数据面逻辑改动，运行二进制由该源码重新构建。
- 拓扑：Mac（coordinator + worker0，MPS，`8192 MiB`）↔ laptop RTX 4060 Laptop 8GB
  （worker1，CUDA；握手动态上报容量见下），经 Tailscale。laptop 使用非破坏快照
  `/tmp/hcp-m0.3-src`（`rust/target` 软链共享既有 target）。模型 `Qwen2-0.5B`。
- 复跑命令见同目录 `cmd.txt`；原始日志/JSON/JSONL/bin 在 `raw/`（已被
  `.gitignore` 的 `reports/**/raw/` 忽略，不入库）。

## 1. HTTP 混合请求冒烟（capacity-greedy，reserve=5600 MiB）

配置：`--scheduling-policy capacity-greedy --activation-reserve-mb 5600`，
3 个请求并发 `curl /v1/completions`（temperature 0.0）：

| 请求 | prompt tokens | max_tokens | body 字节 | 结果 |
|---|---|---|---|---|
| short_a (id 1) | 256 | 3 | 1206 | HTTP 200，`finish_reason=length`，text `" the lazy dog"`，usage 256/3/259 |
| short_b (id 2) | 64 | 3 | 340 | HTTP 200，`finish_reason=length`，text `" jumps over the"`，usage 64/3/67 |
| overcap (id 3) | 200000 | 1 | 900050 | HTTP 200，`finish_reason=error`，text `"[error: capacity: domain 1 required_kv_bytes=1228803072 workspace_bytes=5872025600 capacity_bytes=6820986880]"`，usage 0/0/0 |

握手与注册（`GET /health` = `{"status":"ok","workers_connected":2,"num_domains":2}`；
`GET /workers`）：

```json
[{"domain_id":0,"capacity_mb":8192,"effective_capacity_mb":2592,"backend":"mps","link_hint":"unknown"},
 {"domain_id":1,"capacity_mb":6505,"effective_capacity_mb":905,"backend":"cuda","link_hint":"unknown"}]
```

coordinator 关键日志：

```
[coordinator] scheduling policy: capacity-greedy
[coordinator] worker 0 connected (accept order 0), capacity=8192 MB, backend=mps, link=unknown
[coordinator] worker 1 connected (accept order 1), capacity=6505 MB, backend=cuda, link=unknown
[coordinator] worker capacities after 5600 MiB activation reserve: [2592, 905] MiB
[coordinator] request 3 rejected: capacity: domain 1 required_kv_bytes=1228803072 workspace_bytes=5872025600 capacity_bytes=6820986880
[coordinator] service request 1 KV byte admission: p_kv=[1572864, 1572864] d_kv=[27136, 9728] workspace=[5872025600, 5872025600] active=[0, 0] total_kv=[1600000, 1582592] bytes_per_token_per_layer=512 status=accepted
[coordinator] service request 2 KV byte admission: p_kv=[393216, 393216] d_kv=[27136, 9728] workspace=[5872025600, 5872025600] active=[1600000, 1582592] total_kv=[420352, 402944] bytes_per_token_per_layer=512 status=accepted
```

`GET /metrics`（请求全部结束、队列清空后）：

```json
{"total_requests":3,"completed_requests":3,"failed_requests":0,"queued_requests":0,"active_requests":0,"rejected_requests":1,"groups_formed":2,"groups_released":2,"groups_rejected":1}
```

trace JSONL（3 行，每请求一行，时间均为 coordinator 起点起算 ms）：

| id | group_state | prompt_tokens | enqueued | group_formed | prefill_accepted | first_token | group_released = completed | reserved/released bytes |
|---|---|---|---|---|---|---|---|---|
| 3 | rejected | 0 | 1259 | 0 | 0 | 0 | 0（rejected at 1441） | `[]` |
| 1 | released | 256 | 1238 | 1441 | 83184 | 86636 | 113009 | `[1600000, 1582592]` |
| 2 | released | 64 | 1259 | 86636 | 107041 | 113009 | 115101 | `[420352, 402944]` |

三个请求的 trace 均带 `cp_degree=2`；id 3 的 `reject_reason` 与 `error` 相同（capacity
文案）；id 1/2 `finish_reason=length`、`decode_steps=2`、`prefill_hops=24`、`decode_hops=48`。
（注：`group_formed_elapsed_ms` 取调度迭代开始时的 `now_ms`，在阻塞式 prefill 调用之前
捕获，所以 id 2 的 formed=86636 早于其 `prefill_accepted_elapsed_ms=107041`。）

解读（对应 FR-303 验收）：

- **不可容纳即拒绝**：overcap 请求在入队前探测（空活跃账本也放不下）即拒绝，未占队列，
  返回 `finish_reason=error` + reason；`rejected_requests=1`、`groups_rejected=1`、
  trace 记 `group_state=rejected` 与 `reject_reason`。
- **策略与请求池**：两短请求都 admissible 时，`capacity-greedy` 按 demand
  （prompt+max_tokens）选大者先发——trace 显示先选 id 1（256 tokens，formed=1441 ms）
  再选 id 2（64 tokens，formed=86636 ms，此时才进入下一轮调度）；两者均形成组、完成并
  释放（`groups_formed=2`、`groups_released=2`、`failed_requests=0`）。
- 说明：本次硬件冒烟**没有**构造出「可容纳但当前活跃账本不足 → 留在 pending 等待」的
  排队场景（能在空账本放下的请求，在本配置下两个短请求可同时被准入；不可容纳者直接
  拒绝）；「贪心越过等待中的大请求 / FCFS 队头阻塞」由 S1-4 决策单测覆盖。
- 远端链路慢的证据（worker 日志）：worker0（Mac）layer 0 Phase 2 avg recv=2931.86 ms、
  avg compute=6.20 ms；worker1（laptop）layer 0 avg recv=4570.33 ms、avg compute=12.61 ms；
  256-token 请求端到端约 113 s（3 tokens）。

## 2. G1 正确性对比（CLI 两域 vs 单机 golden）

- prompt：`The quick brown fox jumps over the lazy dog.`（44 chars，10 tokens）；
  `temperature=0.0`、`top_p=1.0`、`max_tokens=3`。
- golden（单机 Mac MPS，1 domain，`--export-logits raw/g1_golden`）：生成
  `" The lazy dog"`，导出 3 个 chunk（`logits.bin`，复制为 `logits_1.bin` 以配对）。
- 两域（coordinator + Mac MPS domain0 8192 MiB + laptop CUDA domain1 6605 MiB 握手，
  reserve 1536 → tickets `[6656, 5069]` MiB，`--export-logits-dir raw/g1_two_domain`）：
  coordinator exit 0，生成 `" The dog is"`，导出 `logits_1.bin`。
- 比较（`python3 scripts/compare_logits_dir.py raw/g1_golden raw/g1_two_domain --json`，
  本机无 numpy，使用新增纯 Python 回退；完整结果在 `raw/g1_compare.json`）：

| step | max\|Δ\| | mean\|Δ\| | argmax golden | argmax 两域 | argmax 一致 | golden top1-top2 margin |
|---|---|---|---|---|---|---|
| 0（prefill 末 token） | 0.25 | 0.0385896 | 576 | 576 | 是 | 1.625 |
| 1 | 0.46875 | 0.0695305 | 15678 | 5562 | 否 | 0.125 |
| 2 | 12.84375 | 2.0650777 | 5562 | 374 | 否 | 6.4375 |

汇总：`all_argmax_equal=false`，`worst_max|Δ|=12.84375`，`min_margin_a=0.125`，
`mean_margin_a=2.72917`，`noise/margin=102.8`。

诚实解读（不是 bitwise 通过证明，也不冒充通过）：

- step 0（prefill 末 token logits）在 MPS 单域与 MPS+CUDA 两域 ring 之间数值接近
  （max|Δ|=0.25 < margin 1.625），argmax 一致（576）。
- step 1 golden 的 top1-top2 margin 仅 0.125，小于跨后端数值差 max|Δ|=0.46875，
  属近并列翻转（golden 选 15678，两域选 5562）；step 2 的 12.84 差异来自自回归输入
  已经不同（golden 走了 `" lazy"` 分支，两域走了 `" dog"` 分支），不再是同输入比较。
- 因此 G1 记录为：两域 CLI 控制面与 logits 导出端到端可用（exit 0，logits_1.bin
  形状一致：vocab 151936 × 3 chunks）；prefill logits 数值误差 ≤0.25 且 argmax 相同；
  greedy decode 在近并列处发生翻转，未满足逐 token argmax 一致。该差异符合 MPS vs
  CUDA（bf16 算子顺序不同）的数值敏感性预期，但不作为严格 bitwise gate。

## 3. G2 30k 准入模型级证据

单测 `model_level_30k_qwen_prompts_fit_m03_two_domain_capacities`
（`rust/src/distributed/coordinator.rs` tests；运行命令见 `cmd.txt` §3，1 passed）：

- 输入：M0.3 实测握手容量 raw `[8192, 6633]` MiB、reserve 1536 MiB → tickets
  `[6656, 5097]` MiB；`prompt_tokens=30000`、`max_tokens=20`；capacity-aware 拆分
  `chunks=[16990, 13010]`（Qwen2-0.5B 与 Qwen2.5-7B 同拆分）。
- Qwen2-0.5B（24 层、2 kv heads、head_dim 64、bf16，bptpl=512）：
  - `p_kv=[208773120, 159866880]`、`d_kv=[139264, 106496]`、
    `total_kv=[208912384, 159973376]`（≈199.23 / 152.56 MiB）、workspace 各 1536 MiB
  - total+workspace ≈ 1735.2 / 1688.6 MiB ≤ 8192 / 6633 MiB → 模型级接受
- Qwen2.5-7B（28 层、4 kv heads、head_dim 128、bf16，bptpl=2048）：
  - `p_kv=[974274560, 746045440]`、`d_kv=[649216, 497664]`、
    `total_kv=[974923776, 746543104]`（≈929.76 / 711.96 MiB）、workspace 各 1536 MiB
  - total+workspace ≈ 2465.8 / 2248.0 MiB ≤ 8192 / 6633 MiB → 模型级接受（远未触顶）
- `docs/CAPACITY_MODEL.md` §4 已同步为上述精确数字（原表 Qwen2.5-7B 30k 拆分与
  P 值有算术错误：两 chunk 和为 30719 ≠ 30000，已修正并指向该单测）。

**标签：模型级证据，不是 30k 物理 run。** 物理 30k 未在两域远端链路执行，阻塞原因是
M0.3 实测 Tailscale relay 带宽仅 0.1–0.2 MB/s（M0.3 `aborted-seq4096` 实测；本次
worker 日志同样显示 layer0 avg recv 秒级、compute 毫秒级）。按 Qwen2.5-7B 的 30k
需求（≈2.25 GB KV 传输）即使只看带宽也远超可接受时间窗。

## 4. 诚实边界

1. **laptop 容量动态**：本次握手上报 6505 MiB（HTTP phase）/ 6605 MiB（G1 phase），
   与 M0.3 的 6633 MiB 不同（按空闲显存动态计算）。拒绝原因里的
   `capacity_bytes=6820986880` 即 6505 MiB；G2 单测按任务要求仍用 M0.3 的 6633，
   且即使换成 6505，Qwen2.5-7B 30k 的 total+workspace≈2248 MiB 仍远小于 6505 MiB，
   判决不变。
2. **reserve=5600 仅为冒烟触发拒绝**：axum 默认 JSON body 上限 2 MiB；在默认
   reserve=1536 下，Qwen2-0.5B 超容量墙约需 ~1.05M token prompt（超出 body 上限）。
   因此 HTTP 冒烟临时把 `--activation-reserve-mb` 调到 5600（200k token body 0.9 MB
   可触发拒绝）。生产默认值仍为 1536，未改动。
3. **completed_requests=3 含被拒请求**：HTTP handler 对任何非流式结果都会
   `completed_counter++`（既有语义，S1-4 未改）；被拒请求另计入
   `rejected_requests=1` 与 `groups_rejected=1`，`failed_requests=0`。
4. **拒绝协议**：HTTP 仍返回 200，`choices[0].text="[error: <reason>]"`、
   `finish_reason="error"`、usage 0（既有接口契约）。
5. **trace 时间语义**：`group_formed_elapsed_ms` 是调度迭代开始时的 coordinator
   相对毫秒（在阻塞 prefill 前捕获），`prefill_accepted_elapsed_ms` 是 prefill 完成后
   的实际毫秒，故值更大属预期。
6. **G1 比较脚本**：首次运行 `run_scheduler_v1_smoke.sh` 时，脚本内
   `compare_logits_dir.py` 因本机无 numpy 失败；随后为脚本增加纯 Python 回退并重跑
   比较生成 `raw/g1_compare.json`，未重新跑推理（logits 文件未变）。
7. **G1 不是 bitwise gate**：仅在单一 prompt、greedy（temperature 0）下比较 3 步；
   结论见 §2，不宣称逐 token 一致。
8. **raw 产物不入库**：`raw/` 下 `.log/.json/.jsonl/.bin/.txt/.status/.err` 均被
   `.gitignore` 的 `reports/**/raw/` 覆盖；入库的是本文件与 `cmd.txt`。
