# 004 cp1-dataplane / S4-5 — 两域 CP=1 冒烟 + adaptive/ring 对照 + G3 记录

- 日期：2026-12-25 15:13–15:17（本地 CST）
- 代码基线：`58e2b32`（S4-4 graph evidence；主仓实现 `d2b63fc`）。运行前工作区只有 S4-5
  自己的改动（`rust/src/distributed/coordinator.rs` tests 新增
  `model_level_adaptive_dispatch_short_cp1_long_ring_oversize_reject`、新脚本
  `scripts/run_cp1_smoke.sh`、`docs/specs/004-cp1-dataplane/tasks.md` 勾选），
  **没有**生产控制面 / 数据面逻辑改动；release 二进制由 `58e2b32` 源码提前构建
  （新增测试在 `cfg(test)`，不进 release 二进制）。
- 拓扑：Mac（coordinator + worker0，MPS，`8192 MiB`）↔ laptop RTX 4060 Laptop 8GB
  （worker1，CUDA；握手动态上报容量见下），经 Tailscale。laptop 使用非破坏快照
  `/tmp/hcp-m0.3-src`（`rust/target` 软链共享既有 target）。模型 `Qwen2-0.5B`。
- 复跑命令见同目录 `cmd.txt`；原始日志 / JSON / JSONL / bin 在 `raw/`（已被
  `.gitignore` 的 `reports/**/raw/` 忽略，不入库）。

## 0. 动态握手容量（各 phase `GET /workers`）

| phase | domain0（Mac MPS） | domain1（laptop CUDA） | reserve=6000 后 tickets |
|---|---|---|---|
| cp1 | 8192 MiB | 6125 MiB | `[2192, 125]` MiB |
| ring | 8192 MiB | 6107 MiB | `[2192, 107]` MiB |
| adaptive | 8192 MiB | 6605 MiB | `[2192, 605]` MiB |
| g3 | 8192 MiB | 6145 MiB | `[2192, 145]` MiB |

（laptop 按空闲显存动态计算容量；四个 phase 的 domain1 在 6107–6605 MiB 间波动，
含义见 §5。）

## 1. CP=1 两域冒烟（`--dispatch-mode cp1 --scheduling-policy fcfs`，reserve=6000 MiB）

3 个 HTTP `/v1/completions` 请求（temperature 0.0）：两个短请求并发 `curl`，
随后串行发 200k 超长请求。

| 请求 | prompt tokens | max_tokens | body 字节 | 结果 |
|---|---|---|---|---|
| short_a | 64 | 3 | 340 | HTTP 200，`finish_reason=length`，text `" jumps over the"`，usage 64/3/67，time_total 2.951 s |
| short_b | 128 | 3 | 630 | HTTP 200，`finish_reason=length`，text `" dog. The"`，usage 128/3/131，time_total 2.950 s |
| overcap | 200000 | 1 | 900050 | HTTP 200，`finish_reason=error`，text `"[error: capacity: no single domain fits request: KV admission domain 0: active=0 + required_kv=2457612288 + workspace=6291456000 > capacity=8589934592 bytes]"`，usage 0/0/0，time_total 0.183 s |

coordinator 关键日志：

```
[coordinator] scheduling policy: fcfs
[coordinator] dispatch mode: cp1
[coordinator] worker capacities after 6000 MiB activation reserve: [2192, 125] MiB
[coordinator] standalone request 1 domain 0 KV byte admission: p_kv=[786432] d_kv=[36864] workspace=[6291456000] active=[0, 0] total_kv=[823296] bytes_per_token_per_layer=512 status=accepted
[coordinator] standalone request 2 domain 1 KV byte admission: p_kv=[1572864] d_kv=[36864] workspace=[6291456000] active=[823296, 0] total_kv=[1609728] bytes_per_token_per_layer=512 status=accepted
[coordinator] request 3 rejected: capacity: no single domain fits request: KV admission domain 0: active=0 + required_kv=2457612288 + workspace=6291456000 > capacity=8589934592 bytes
```

`GET /metrics`（全部结束后）：

```json
{"total_requests":3,"completed_requests":3,"failed_requests":0,"queued_requests":0,"active_requests":0,"rejected_requests":1,"groups_formed":2,"groups_released":2,"groups_rejected":1}
```

trace JSONL（coordinator 起点起算 ms）：

| id | prompt_tokens | enqueued | group_formed | prefill_accepted | first_token | completed | decode_steps | prefill/decode_hops | cp_degree | reserved/released bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 597 | 598 | 1578 | 2726 | 3547 | 2 | 0/0 | 1 | `[823296, 0]` |
| 2 | 128 | 598 | 598 | 1942 | 2726 | 3547 | 2 | 0/0 | 1 | `[0, 1609728]` |
| 3 | 0 | 3590 | 0 | 0 | 0 | 3771（rejected） | 0 | 0/0 | 2（见 §5.5） | `[]` |

并发与无 ring 传输证据（FR-405 验收点）：

- **同轮并行**：两短请求 enqueued=597/598、group_formed=598（同一调度轮被
  `plan_cp1_batch` 同时选中），分别落 domain 0 / domain 1；
  `prefill_accepted_elapsed_ms`=1578 / 1942（两个域 prefill 重叠），
  `first_token_elapsed_ms`=2726 与 `completed_elapsed_ms`=3547 两请求完全相同
  （同一批 decode_iteration 完成全部 decode steps）。
- **墙钟**：两 curl 并发启动，wall=2993.2 ms，`sum(time_total)`=5.901 s，
  `max(time_total)`=2.951 s；**wall ≈ max 而非 sum**（详见 `raw/cp1_concurrency.json`）。
- **worker 命令日志**（`raw/cp1_worker0.log` / `cp1_worker1.log`）：
  worker0 `StandalonePrefill`=1、`StandaloneDecode`=2；worker1 `StandalonePrefill`=1、
  `StandaloneDecode`=2；两 worker `ring Prefill` 命令=0。
- **无 ring KV 传输日志/命令**：coordinator / worker0 / worker1 日志中
  `[ring_attention]` 行数均为 **0**（`raw/cp1_log_evidence.txt`）。
- **超容量静态拒绝**：200k 请求在入队探测即拒（空账本单域需求 2457612288 + workspace
  6291456000 > 8589934592），未形成组（`groups_rejected=1`），无任何 worker 命令。

## 2. ring 对照（`--dispatch-mode ring --scheduling-policy fcfs`，reserve=6000 MiB）

同负载（同两个 prompt 文件、同并发方式），dispatch 改为 ring：

| 请求 | prompt tokens | max_tokens | 结果 |
|---|---|---|---|
| short_a | 64 | 3 | HTTP 200，`length`，`" jumps over the"`，usage 64/3/67，time_total **74.036 s** |
| short_b | 128 | 3 | HTTP 200，`length`，`" dog. The"`，usage 128/3/131，time_total **71.721 s** |
| overcap | 200000 | 1 | HTTP 200，`error`，`"[error: capacity: domain 1 required_kv_bytes=1228800512 workspace_bytes=6291456000 capacity_bytes=6403653632]"`（未加 `--capacity-aware`，ring 均匀拆 100000/100000，在 domain1 拒绝），time_total 0.194 s |

- metrics 与 cp1 phase 同形：`completed_requests=3, failed_requests=0, rejected_requests=1, groups_formed=2, groups_released=2, groups_rejected=1`。
- trace（FCFS 本轮先选了 128-token 请求，故 trace req1 为 128 tokens、req2 为 64）：

| id | prompt_tokens | enqueued | group_formed | prefill_accepted | first_token | completed | decode_steps | prefill/decode_hops | cp_degree | reserved/released bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 128 | 1745 | 1745 | 43786 | 47780 | 73464 | 2 | 24/48 | 2 | `[821760, 787968]` |
| 2 | 64 | 1745 | 47780 | 67565 | 73464 | 75780 | 2 | 24/48 | 2 | `[428544, 394752]` |
| 3 | 0 | 75843 | 0 | 0 | 0 | 76034（rejected） | 0 | 0/0 | 2 | `[]` |

- 墙钟：wall=74092.6 ms，`sum(time_total)`=145.756 s，`max(time_total)`=74.036 s
  （两 curl 并发，但 ring 的组占满全部域：req2 直到 req1 prefill 结束才
  `group_formed=47780`，两次 ring prefill 串行；两请求总耗时因此都被拉到 ~72–74 s）。
- 日志证据：worker0 / worker1 `[ring_attention]` 行数各 **96**（24 层 × prefill+decode
  的 micro_block 收发与 Phase 2 summary）；`ring Prefill` 命令各 2；
  `StandalonePrefill`/`StandaloneDecode` 命令均为 0；`prefill_hops=24`、`decode_hops=48`。
- 与 CP=1 对照：同负载 CP=1 wall 2.993 s vs ring 74.093 s（约 **24.8×**）；CP=1
  无 ring KV 交换、无 hops、每域只收自己请求的 standalone 命令。

## 3. adaptive（`--dispatch-mode adaptive --scheduling-policy fcfs --capacity-aware`，reserve=6000 MiB）

| 请求 | prompt tokens | max_tokens | 结果 |
|---|---|---|---|
| short_a | 64 | 3 | HTTP 200，`length`，`" jumps over the"`，usage 64/3/67，time_total 3.684 s |
| short_b | 128 | 3 | HTTP 200，`length`，`" dog. The"`，usage 128/3/131，time_total 3.685 s |
| overcap | 250000 | 1 | HTTP 200，`error`，`"[error: capacity: domain 0 required_kv_bytes=2407523840 workspace_bytes=6291456000 capacity_bytes=8589934592]"`，usage 0/0/0，time_total 0.221 s |

- worker 容量：domain0 8192 MiB、domain1 6605 MiB → tickets `[2192, 605]` MiB。
- coordinator 日志：`standalone request 1 domain 0 ... total_kv=[823296]`、
  `standalone request 2 domain 1 ... total_kv=[1609728]`（adaptive 对短请求选择
  CP=1，落到 headroom 最大的空闲域）、`request 3 rejected: capacity: domain 0
  required_kv_bytes=2407523840 workspace_bytes=6291456000 capacity_bytes=8589934592`。
- trace：id 1（64 tokens，cp_degree=1，prefill 3030，first 4577，completed 5589，
  reserved `[823296, 0]`）、id 2（128 tokens，cp_degree=1，prefill 3567，first 4577，
  completed 5589，reserved `[0, 1609728]`）、id 3 rejected（5862，reason 同日志）。
- 并发墙钟：wall=3737.2 ms，`sum(time_total)`=7.369 s，`max(time_total)`=3.685 s；
  同轮 `group_formed=1908`，first_token/completed 两请求相同（§1 同款 CP=1 并行）。
- 日志证据：worker0/worker1 `StandalonePrefill` 命令各 1、`StandaloneDecode` 各 2；
  `ring_attention` 行数 0；`ring Prefill` 命令 0。
- metrics：`completed_requests=3, failed_requests=0, rejected_requests=1, groups_formed=2, groups_released=2, groups_rejected=1`。

### adaptive 长请求 ring 回退的模型级证据（非物理 run）

单测 `model_level_adaptive_dispatch_short_cp1_long_ring_oversize_reject`
（`rust/src/distributed/coordinator.rs` tests；运行命令见 `cmd.txt` §3，1 passed，
输出见 `raw/s45_model_level_test.log`）：

- 输入：raw `[8192, 6505]` MiB、reserve 6000 → tickets `[2192, 505]` MiB，
  Qwen2-0.5B 几何（24 层、2 kv heads、head_dim 64、bf16 → bptpl=512 B/token/layer，
  每 token 全层 12288 B）。
- 64-token prompt：`probe_pending_dispatch(Adaptive, ...)` →
  `(Admissible, Cp1 { domain: 0 })`。
- 200000-token prompt：单域需求 2457612288 B ≈ 2.29 GiB > 2192 MiB 任一单域不可容纳
  （`evaluate_standalone_demand` 报错），capacity-aware ring 拆分
  `chunks=[162551, 37449]`，`p_kv=[1997426688, 460173312]`、
  `d_kv=[19968, 4608]`、`total_kv=[1997446656, 460177920]` 两域均 ≤ tickets →
  `(Admissible, Ring)`。
- 250000-token prompt：CP=1 与 ring 都不可容纳 → `(Reject(reason), None)`，
  reason 以 `"capacity: domain "` 开头并含 `required_kv_bytes=` / `capacity_bytes=`；
  物理冒烟中的 250k 请求即验证了该拒绝路径（见上表，reason 与模型级一致）。

**标签：模型级证据，不是 200k 物理 ring run。** Tailscale 实测带宽 0.1–0.2 MB/s
（003/M0.3），200k token 的 ring KV 总量 ≈ 2.29 GiB（仅 p_kv 两项和
2,457,624,576 B），跨节点传输需数小时；本次 ring 对照中仅 128-token 请求就耗时
74 s，也佐证远端链路是瓶颈。

## 4. G3：CP=1 prefill logits vs 单机 Mac MPS golden

- prompt：`The quick brown fox jumps over the lazy dog.`（10 tokens）；greedy
  （temperature 0.0、top_p 1.0）。
- golden：单机 Mac MPS（1 domain，`--infer-max-tokens 1 --export-logits raw/g3_golden`）
  → 生成 `" The"`，`logits.bin` 头 `vocab=151936, chunks=1`（chunk0 即 prefill 末 token
  logits）。
- CP=1：两域 HTTP service（`--dispatch-mode cp1 --scheduling-policy fcfs
  --export-logits-dir raw/g3_export`，reserve=6000 MiB；worker 容量 8192/6145 →
  tickets `[2192, 145]` MiB）→ `request_1` 落 **domain 0（Mac MPS）**，
  `raw/g3_export/request_1/meta.json`：`mode=cp1, domain=0, domains=1, layers=24,
  prompt_tokens=10, prefill_argmax=576`，`prefill_last_logits.f32le` 607744 B
  （=151936 × 4）。
- 包装后比较（`python3 scripts/compare_logits_dir.py raw/g3_golden_cmp
  raw/g3_cp1_cmp --json`）：

| step | max\|Δ\| | mean\|Δ\| | argmax golden | argmax CP=1 | argmax 一致 | golden top1-top2 margin |
|---|---|---|---|---|---|---|
| 0（prefill 末 token） | **0.0** | **0.0** | 576 | 576 | 是 | 1.625 |

汇总：`all_argmax_equal=true`，`worst_max_abs_diff=0.0`，`min_margin_a=1.625`，
`mean_margin_a=1.625`，`noise/margin=0`。

解读：CP=1 单域 prefill 在 Mac MPS（device/几何/前向路径与单机 golden 相同）上
与单机单域前向 **逐元素完全一致（max|Δ|=0）**，argmax=576 一致且 margin 1.625
远大于 0；相比 003 G1 的两域 ring（MPS+CUDA，step0 max|Δ|=0.25）数值一致性显著
提升。仍只记录为单 prompt、greedy、prefill step 0 的记录，不作为全局 bitwise gate
（跨后端 CPU/CUDA 及 decode step 未比较）。

## 5. 诚实边界

1. **基线 / 二进制**：release 二进制由 `58e2b32` 源码构建；运行前工作区仅新增
   `cfg(test)` 单测与脚本，无生产逻辑改动；`cmd.txt` §1/§2 记录双端 release 构建
   （本地 25.31 s / laptop 12.95 s，均仅 3 个既有 warning）。
2. **laptop 容量动态**：四个 phase 握手分别上报 6125 / 6107 / 6605 / 6145 MiB，
   reserve=6000 时 domain1 tickets 仅 125 / 107 / 605 / 145 MiB；短请求 KV 需求
   ≤1.6 MB 均不受影响。模型级单测采用 6505 MiB（tickets `[2192, 505]`）仅为
   演示具体区间；由于 200k ring 需求 ≈2344 MiB KV，在 Mac ticket 固定 2192 MiB
   时「整环可容纳」的阈值约为 laptop capacity ≥ 6152 MiB，实测动态容量 6107/6125
   时 200k 在 adaptive 下也会被拒（250k 在任一动态容量下必然被拒）。生产默认
   `--activation-reserve-mb 1536` 未改动；reserve=6000 仅为在 axum 2 MiB body
   上限内（200k body 0.90 MB、250k body 1.13 MB）触发容量边界。
3. **completed_requests 含被拒请求**：HTTP handler 对任何非流式结果都
   `completed_counter++`（既有语义，同 003 边界）；被拒请求另计入
   `rejected_requests=1`、`groups_rejected=1`，`failed_requests=0`。
4. **拒绝协议**：HTTP 仍返回 200，`choices[0].text="[error: <reason>]"`、
   `finish_reason="error"`、usage 0（既有接口契约）。
5. **被拒请求的 trace `cp_degree=2`**：`TraceSink::enqueue` 默认写域数，被拒请求
   在 `prefill_accepted` 之前即结束、未经过 CP=1 的 `set_request_cp_degree(1)`，
   故 rejected 行保留默认 2；成功请求的 `cp_degree=1`/hops=0 正确。
6. **adaptive 200k ring 回退未物理 run**：见 §3 模型级证据与 §5.2 阈值说明；物理
   冒烟验证了短请求 CP=1 与 250k 双路径拒绝。
7. **G3 非全局 bitwise gate**：单 prompt（10 tokens）、greedy、仅 prefill step 0、
   同 Mac MPS 后端；服务端导出 `prefill_last_logits` 与 golden chunk0 对比（包装成
   相同 `logits_1.bin` 格式）。
8. **`max_tokens=1` 时服务端 completion_tokens=2**：G3 请求返回文本 `" The lazy"`
   （usage 2 tokens）、trace `decode_steps=1`；原因既有 decode 循环在
   prefill 产出首 token 后未先检查 `generated_ids.len() >= max_tokens` 就再执行一次
   decode step（ring/cp1 共用同一循环，S4-5 未改生产逻辑）。G3 只比较
   `prefill_last_logits`（首个 token 的 logits），不受该行为影响。
9. **raw 产物不入库**：`raw/` 下 `.log/.json/.jsonl/.bin/.f32le/.txt/.meta/.err`
   均被 `.gitignore` 的 `reports/**/raw/` 覆盖；入库的是本文件与 `cmd.txt`。
