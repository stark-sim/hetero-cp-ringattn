# 005 e2-dispatch-comparison — 两域三臂混合负载对照（ring / cp1 / adaptive）

- 日期：2026-12-25 15:54:59–15:57:49（本地 CST；`PHASE=all bash scripts/run_e2_dispatch_compare.sh` exit 0）
- 代码基线：`a456d6b`（005 S5-3 graph evidence；主仓实现 `d3f3a99`）。**无 Rust 改动**：
  `git diff 3f2b5cd..a456d6b -- rust/` 为空，release 二进制沿用 004 S4-5 构建
  （004 的模型级测试新增 `model_level_adaptive_dispatch_short_cp1_long_ring_oversize_reject`
  在 `cfg(test)`，不进 release 二进制；`cargo test --lib` 261 passed 基线不变）。
- 拓扑：Mac（coordinator + worker0，MPS）↔ laptop RTX 4060 Laptop 8GB（worker1，CUDA），
  经 Tailscale，laptop 使用非破坏快照 `/tmp/hcp-m0.3-src`。模型 `Qwen2-0.5B`。
  coordinator 参数：`--num-domains 2 --activation-reserve-mb 1536 --dispatch-mode <arm>
  --scheduling-policy fcfs --trace-jsonl raw/<arm>_trace.jsonl`（端口 29710/29711/29712/18190）。
- 复跑命令见同目录 `cmd.txt`；原始日志 / trace / events / bench report 在 `raw/`
  （已被 `.gitignore` 的 `reports/**/raw/` 忽略，不入库）。

## 0. 动态握手容量（各臂 `GET /workers`）

| 臂 | domain0（Mac MPS） | domain1（laptop CUDA） | reserve=1536 后 tickets |
|---|---|---|---|
| ring | 8192 MiB | 6505 MiB | `[6656, 4969]` MiB |
| cp1 | 8192 MiB | 6485 MiB | `[6656, 4949]` MiB |
| adaptive | 8192 MiB | 6325 MiB | `[6656, 4789]` MiB |

（各臂运行前后 `workers` 一致，无容量泄漏；domain1 容量随 GPU 空闲显存在 6325–6505 MiB 间波动，
这是后续臂间 wall-clock 差异的来源之一。）

## 1. 固定混合 trace（seed=7）与驱动结果

`gen-trace --seed 7 --num-requests 4 --long-ratio 0.34 --short-prompt 32-48 --long-prompt 96-128
--short/long-output 2 --arrival-rate 1.0/s --long-slo-ttft-ms 5000 --long-slo-tpot-ms 1000`：

| trace_request_id | arrival_ms | kind | prompt_tokens | max_output_tokens | SLO |
|---|---|---|---|---|---|
| r00000 | 0 | long | 105 | 2 | ttft 5000 ms / tpot 1000 ms |
| r00001 | 1052 | long | 102 | 2 | ttft 5000 ms / tpot 1000 ms |
| r00002 | 1927 | short | 38 | 2 | 无 |
| r00003 | 2017 | short | 39 | 2 | 无 |

- 三臂 `drive` 均为 `planned 4 / dispatched 4 / not_sent 0 / driver_errors 0 / coord_ids_parsed 4`，
  4 条响应全部 HTTP 200、`finish_reason=length`、`usage.completion_tokens=2`、`prompt_tokens`
  与 trace 完全一致；`request_map.jsonl` 4/4 对齐（coord id 1..4 ↔ r00000..r00003）。
- 三臂 `GET /metrics`（结束后）：`total_requests=4, completed_requests=4, failed_requests=0,
  rejected_requests=0, queued=0, active=0, groups_formed=4, groups_released=4, groups_rejected=0`。

## 2. 各臂 coordinator trace 与日志证据

### 2.1 ring（静态大 ring；`cp_degree=2`，占满两域）

| id | trace_id | prompt_tokens | enqueued | formed | prefill_accepted | first_token | completed | decode_steps | prefill/decode hops | cp_degree | reserved bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | r00000 | 105 | 1529 | 1531 | 35026 | 38673 | 38673 | 1 | 24/24 | 2 | `[665088, 649728]` |
| 2 | r00001 | 102 | 38674 | 38675 | 69952 | 72405 | 72405 | 1 | 24/24 | 2 | `[640512, 637440]` |
| 3 | r00002 | 38 | 38675 | 72406 | 84098 | 87403 | 87403 | 1 | 24/24 | 2 | `[247296, 244224]` |
| 4 | r00003 | 39 | 38675 | 87404 | 99720 | 101908 | 101908 | 1 | 24/24 | 2 | `[259584, 244224]` |

- 全部 `group_state=released`、`finish_reason=length`、`error=null`。
- 日志证据（`raw/ring_log_evidence.txt`）：coordinator / worker0 / worker1 `[ring_attention]` 行数
  = 0 / **192** / **192**；worker0/1 `received command: Prefill`（ring）= **4 / 4**；
  `StandalonePrefill` / `StandaloneDecode` = 0 / 0。coordinator 日志 4 条
  `service request N KV byte admission ... status=accepted`（每请求 p_kv/d_kv 按域均摊）。
- 串行化：r00000 运行期间（formed 1531 → completed 38673）r00001–r00003 到达但直到 38674/38675
  才入队（coordinator 协作循环在当前请求完成前不接新请求）；4 个请求逐个占满两域，总窗口
  100379 ms ≈ 4 次 ring 请求串行之和。
- bench 事件推导（`ring_events.jsonl` 16 条，matched 4 / skipped 0）：

| request | arrival(ts) | admitted | first_token | finished | TTFT ms | TPOT ms | SLO 判定 |
|---|---|---|---|---|---|---|---|
| r00000 | 0 | 2 | 33497 | 37144 | 33497 | 3647.0 | 违背（ttft & tpot） |
| r00001 | 37145 | 37146 | 68423 | 70876 | 31278 | 2453.0 | 违背（ttft & tpot） |
| r00002 | 37146 | 70877 | 82569 | 85874 | 45423 | 3305.0 | short 无 SLO（按 metrics 语义计 met） |
| r00003 | 37146 | 85875 | 98191 | 100379 | 61045 | 2188.0 | short 无 SLO（按 metrics 语义计 met） |

- client wall（旁证）：r00000 37161.5、r00001 69835.4、r00002 83958.1、r00003 98373.5 ms
  （`send_at_ms` 0/1052/1927/2017；含入队前等待，故远大于事件窗口内的 TTFT，见 §4）。

### 2.2 cp1（纯 CP=1 请求池）

| id | trace_id | prompt_tokens | enqueued | formed | prefill_accepted | first_token | completed | decode_steps | hops | cp_degree | reserved bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | r00000 | 105 | 1788 | 1789 | 3493 | 3880 | 3880 | 1 | 0/0 | 1 | `[1314816, 0]` |
| 2 | r00001 | 102 | 3880 | 3880 | 4822 | 6287 | 6287 | 1 | 0/0 | 1 | `[1277952, 0]` |
| 3 | r00002 | 38 | 3880 | 3880 | 5315 | 6287 | 6287 | 1 | 0/0 | 1 | `[0, 491520]` |
| 4 | r00003 | 39 | 3880 | 6287 | 7102 | 7194 | 7194 | 1 | 0/0 | 1 | `[503808, 0]` |

- 全 `cp_degree=1`、`prefill_hops=decode_hops=0`；placement：domain0 跑 r00000/r00001/r00003，
  domain1 跑 r00002（coordinator 日志 `standalone request 1/2/4 domain 0`、`request 3 domain 1`）。
- 日志证据（`raw/cp1_log_evidence.txt`）：worker0/1 `[ring_attention]` 行数 = 0 / 0（coordinator 0）；
  `StandalonePrefill` = 3 / 1；`StandaloneDecode` = 3 / 1；`received command: Prefill` = 0 / 0。
- 并发行为：r00001（102 long）+ r00002（38 short）在 3880 同批 formed，分别落 d0 / d1 并发
  （prefill_accepted 4822 / 5315，同批 decode 完成于 6287）；r00003 等 r00001 释放后
  6287 formed → 7194 completed。
- bench 事件（`cp1_events.jsonl`，matched 4 / skipped 0）：

| request | arrival(ts) | admitted | first_token | finished | TTFT ms | TPOT ms | SLO 判定 |
|---|---|---|---|---|---|---|---|
| r00000 | 0 | 1 | 1705 | 2092 | 1705 | 387.0 | met |
| r00001 | 2092 | 2092 | 3034 | 4499 | 942 | **1465.0** | 违背（tpot 1465 > 1000） |
| r00002 | 2092 | 2092 | 3527 | 4499 | 1435 | 972.0 | short 无 SLO（计 met） |
| r00003 | 2092 | 4499 | 5314 | 5406 | 3222 | 92.0 | short 无 SLO（计 met） |

- client wall（旁证）：2101.4、3453.1、2578.0、3395.0 ms。

### 2.3 adaptive（池 + 自适应 CP）

| id | trace_id | prompt_tokens | enqueued | formed | prefill_accepted | first_token | completed | decode_steps | hops | cp_degree | reserved bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | r00000 | 105 | 1398 | 1398 | 2348 | 2501 | 2501 | 1 | 0/0 | 1 | `[1314816, 0]` |
| 2 | r00001 | 102 | 2501 | 2501 | 3419 | 3518 | 3518 | 1 | 0/0 | 1 | `[1277952, 0]` |
| 3 | r00002 | 38 | 3518 | 3518 | 3967 | 5966 | 5967 | 1 | 0/0 | 1 | `[491520, 0]` |
| 4 | r00003 | 39 | 3518 | 3518 | 5058 | 5966 | 5967 | 1 | 0/0 | 1 | `[0, 503808]` |

- 全 `cp_degree=1`、`prefill_hops=decode_hops=0`；placement：domain0 跑 r00000/r00001/r00002，
  domain1 跑 r00003（coordinator 日志 `standalone request 1/2/3 domain 0`、`request 4 domain 1`）。
- 日志证据（`raw/adaptive_log_evidence.txt`）：worker0/1 `[ring_attention]` 行数 = 0 / 0；
  `StandalonePrefill` = 3 / 1；`StandaloneDecode` = 3 / 1；`received command: Prefill` = 0 / 0。
  **没有触发 ring 回退**（所有请求单域可容纳，正确）。
- 并发行为：r00000、r00001 在 d0 串行（2501 completed 后 r00001 于 2501 formed）；
  r00002 + r00003 于 3518 同批 formed，分别落 d0 / d1 并发（prefill_accepted 3967 / 5058，
  同批 decode 完成于 5966/5967）。
- bench 事件（`adaptive_events.jsonl`，matched 4 / skipped 0）：

| request | arrival(ts) | admitted | first_token | finished | TTFT ms | TPOT ms | SLO 判定 |
|---|---|---|---|---|---|---|---|
| r00000 | 0 | 0 | 950 | 1103 | 950 | 153.0 | met |
| r00001 | 1103 | 1103 | 2021 | 2120 | 918 | 99.0 | met |
| r00002 | 2120 | 2120 | 2569 | 4569 | 449 | 2000.0 | short 无 SLO（计 met） |
| r00003 | 2120 | 2120 | 3660 | 4569 | 1540 | 909.0 | short 无 SLO（计 met） |

- client wall（旁证）：1111.4、1070.9、2647.4、2557.5 ms。

## 3. 三臂对照表（`raw/e2_compare.md`，schema `bench-compare-v0`）

| field | ring | cp1 | adaptive |
|---|---|---|---|
| meta.commit | a456d6b23db369e1e2704937eef4f3f495b9808a | 同左 | 同左 |
| meta.data_source | runtime:coordinator-trace | runtime:coordinator-trace | runtime:coordinator-trace |
| meta.params | `{"dispatch_mode":"ring","seed":"7"}` | `{"dispatch_mode":"cp1","seed":"7"}` | `{"dispatch_mode":"adaptive","seed":"7"}` |
| counts.total | 4 | 4 | 4 |
| counts.finished | 4 | 4 | 4 |
| counts.error | 0 | 0 | 0 |
| counts.rejected | 0 | 0 | 0 |
| counts.completed_rate | 1.000 | 1.000 | 1.000 |
| counts.long_total | 2 | 2 | 2 |
| counts.long_acceptance_rate | 1.000 | 1.000 | 1.000 |
| counts.long_completion_rate | 1.000 | 1.000 | 1.000 |
| throughput.goodput_per_s | 0.020 | 0.555 | 0.875 |
| throughput.slo_met | 2 | 3 | 4 |
| throughput.slo_violated | 2 | 1 | 0 |
| latency.ttft_ms.count | 4 | 4 | 4 |
| latency.ttft_ms.p50 | 39460.000 | 1570.000 | 934.000 |
| latency.ttft_ms.p99 | 60576.340 | 3176.490 | 1522.300 |
| latency.tpot_ms.count | 4 | 4 | 4 |
| latency.tpot_ms.p50 | 2879.000 | 679.500 | 531.000 |
| latency.tpot_ms.p99 | 3636.740 | 1450.210 | 1967.270 |
| window_ms | 100379 | 5406 | 4569 |

（goodput = slo_met / (window_ms/1000)；long SLO 仅约束 2 条 long；按 `bench-metrics-v0` 语义，
short 请求无 SLO 但 finished 即计 `slo_met`，因此 2 个 short 请求也进入 goodput 分子。
ring 窗口 ≈ 100.4 s，是 cp1 的 ~18.6×、adaptive 的 ~22.0×。）

## 4. 事件映射与时钟对齐（FR-501 / FR-502）

- 映射：`runtime-events --map raw/<arm>_drive/request_map.jsonl` 使用 driver 落盘的
  coord id ↔ trace id 显式映射（4/4）；三臂各产出 16 条 `bench-event-v1`（matched 4 / skipped 0），
  全部通过 `validate_event`。
- 字段映射（`experiments/bench/runtime.py`）：
  - `arrival` @ `enqueued_elapsed_ms`（附 trace 的 `kind` / `prompt_tokens`）；
  - `admitted` @ `group_formed_elapsed_ms`（0 回退 `prefill_accepted_elapsed_ms`）；
  - `first_token` @ `prefill_accepted_elapsed_ms` —— **不用** `first_token_elapsed_ms`
    （后者在首个 decode step 返回后打点，对应第 2 个 token，会把 TTFT 多算 1 个 decode step）；
  - `finished` @ `completed_elapsed_ms`，`output_tokens = decode_steps + 1 = 2`
    （与 HTTP `usage.completion_tokens=2` 一致）。
- 时钟对齐：`offset = min(trace arrival_ms) − min(matched enqueued_elapsed_ms)`
  = 0 − 1529 / 1788 / 1398 = −1529 / −1788 / −1398（ring / cp1 / adaptive），全部 `ts_ms ≥ 0`。
- **重要语义**：`arrival` 事件取 coordinator 入队时刻而非客户端发送时刻；coordinator 协作循环
  在当前请求完成前不会接新请求，这段**入队前等待不计入 TTFT**，但计入 `window_ms`（窗口含
  trace 的 `arrival_ms` 与全部事件 ts）与 client wall。实例：ring r00001 trace `arrival_ms=1052`，
  事件 `arrival ts=37145`（排在 r00000 后等了约 36 s，wall 69.8 s）；cp1 r00001 trace 1052 →
  事件 arrival 2092（入队前等约 1.04 s）；adaptive r00002 trace 1927 → 事件 arrival 2120（约 0.19 s）。
  因此本文 TTFT = coordinator 入队 → 首 token；client wall 仅作旁证。
- 不伪造字段：trace 无独立 prefill/decode 阶段坐标与线上传输字节，故不发
  `prefill_start/end`、`decode_start/end`，不写 `bytes_in/bytes_out`；
  `resources.peak_mem_mb / bytes_in / bytes_out / inject_count` 三臂均为 `n/a`；
  `notes.ttft_excluded=0, tpot_excluded=0, unmatched_events=0` 三臂一致。

## 5. 诚实边界（必须明确声明）

1. **2 域下「池+固定 CP=2」与「静态大 ring」同拓扑**：两者都占满 2 个域（`cp_degree=2`），
   本实验以 `ring` 臂代表该策略，不存在独立的「池+固定 CP=2」臂（004 非目标，且 N=2 无法区分）。
2. **adaptive 预期 ≡ cp1，但本次单次实测 wall-clock 不一致（如实记录）**：
   - 结构性预期成立：adaptive 与 cp1 四个请求全部 `cp_degree=1`、`prefill_hops=decode_hops=0`；
     worker 日志均为 3 个 `StandalonePrefill`/3 个 `StandaloneDecode`（domain0）+ 1/1（domain1），
     0 个 ring Prefill、0 行 `[ring_attention]`；两臂均无 keep_kv/ring 回退。即 adaptive 的派发决策
     与 cp1 完全相同（全部选择 CP=1），未触发任何 ring 路径。
   - 但单次数字不同：adaptive goodput 0.875 vs cp1 0.555；`slo_met` 4 vs 3；TTFT p50 934 vs 1570 ms；
     window 4569 vs 5406 ms。差异来自单次运行的非调度因素：(a) 运行顺序与预热——cp1 的 r00000
     prefill 1704 ms + decode 387 ms（wall 2.10 s），明显慢于 adaptive 的 r00000（950 + 153 ms，
     wall 1.11 s）；(b) 并发配对不同——cp1 把 r00001(102 long) 与 r00002(38 short) 同批并发，
     r00001 TPOT=1465 ms 超过 1000 ms SLO（唯一 1 条违背），r00003 等待后单独跑；adaptive
     前两条 long 在 d0 串行、后两条 short 在 d0/d1 并发，long 均达标（short 无 SLO）；
     (c) 动态容量抖动——domain1 容量 6485 vs 6325 MiB。**不能据此宣称 adaptive 更快**；
     每臂仅 1 次运行、无重复样本，统计推断留 E7 仿真 / 后续重复实验。adaptive 的 ring 回退能力
     仍仅由 004 S4-5 的模型级单测证据支撑（本 trace 未触发）。
3. **ring 受 Tailscale 0.1–0.2 MB/s 拖累、小样本无统计显著性**：4 请求（2 long 2 short）单次、
   无显著性检验、无置信区间；ring 的 TTFT/TPOT 由每请求 24 次 prefill + 24 次 decode ring hops
   （24 层 × 两方向）主导（如 105-token prefill 35026−1529 ≈ 33.5 s，而 cp1 仅 1.7 s）；
   ring 2 条 long 的 SLO 全违背（TTFT 33.5/31.3 s、TPOT 3647/2453 ms）。ring goodput 0.020
   仅表示 2/100.379 s（分子是 2 条无 SLO 的 short 请求）。
4. **TTFT 时间坐标映射、时钟对齐与 client wall 边界**：见 §4——TTFT 取 `prefill_accepted_elapsed_ms`
   与 `enqueued_elapsed_ms` 的差，整体时钟按最早 arrival 对齐；`arrival` 是 coordinator 入队时刻，
   入队前等待不计入 TTFT；client wall（driver 墙钟）含入队前等待与 HTTP 开销，仅作旁证
   （ring 37.2/69.8/84.0/98.4 s；cp1 2.10/3.45/2.58/3.39 s；adaptive 1.11/1.07/2.65/2.56 s）。
   SLO 只挂在 long 请求上；short 请求按 `bench-metrics-v0` 语义计入 `slo_met`。
5. **范围边界**：仅 3 臂单次实跑；不实现「池+固定 CP=2」独立派发；不做物理长 prompt ring 回退、
   不做 E3 容量扫描 / E4 带宽曲线 / E5 同构基线 / E7 仿真器 / 显著性检验；未采集字段一律 `n/a`
   （宁缺勿造）；Rust 零改动。

## 6. 复现与验证

- 一键复跑：`PHASE=all bash scripts/run_e2_dispatch_compare.sh`（可拆 `PHASE=ring|cp1|adaptive|compare`；
  `PHASE=compare` 纯本地不触网）；完整参数与内部命令见 `cmd.txt`。
- 验证命令（S5-4 提交前）：`python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py` OK；
  `python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` **67 tests OK**；
  `bash -n scripts/run_e2_dispatch_compare.sh` OK；无 Rust 改动（`git diff 3f2b5cd..HEAD -- rust/` 为空）。
- 关键 raw 产物（不入库）：`raw/e2_trace.jsonl`、`raw/{ring,cp1,adaptive}_trace.jsonl`、
  `raw/{ring,cp1,adaptive}_drive/{responses,request_map}.jsonl`、`raw/{ring,cp1,adaptive}_events.jsonl`、
  `raw/{ring,cp1,adaptive}_bench_report.{json,md}`、`raw/e2_compare.{json,md}`、
  `raw/{ring,cp1,adaptive}_{coordinator,worker0,worker1}.log`、`raw/*_log_evidence.txt`、
  `raw/*_metrics_after.json`、`raw/*_workers_{before,after}.json`。
