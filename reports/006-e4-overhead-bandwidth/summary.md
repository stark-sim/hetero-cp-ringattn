# 006 e4-overhead-bandwidth — E4 开销分解、GQA wire 膨胀与带宽敏感

- 生成时间（UTC）：2026-12-25T08:22:18Z
- 输入：/Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn/reports/005-e2-dispatch-comparison/raw/ring_trace.jsonl + ring_worker0.log + ring_worker1.log + cp1_trace.jsonl（005 S5-4 raw）
- 分析产物：raw/e4_overhead_report.json（完整 JSON，含逐层 layer_events）与 raw/e4_overhead_report.md（本文件主体）
- 复跑命令：见同目录 cmd.txt（SKIP_RING=1 PHASE=analyze 复用 005 raw）

- commit: `16505edb195873d98746c72b916b0a9be2f3bf4c`
- geometry: bytes_per_token_per_layer_kv=512, elem_bytes=2, gqa_expansion=7, head_dim=64, heads=14, kv_heads=2, layers=24, wire_bytes_per_token_per_layer_expanded=3584

## Phase breakdown (coordinator trace)

| request_id | prompt_tokens | enqueued_ms | formed_ms | prefill_accepted_ms | completed_ms | admit_ms | prefill_ms | decode_ms | total_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 105 | 1529 | 1531 | 35026 | 38673 | 2 | 33495 | 3647 | 37144 |
| 2 | 102 | 38674 | 38675 | 69952 | 72405 | 1 | 31277 | 2453 | 33731 |
| 3 | 38 | 38675 | 72406 | 84098 | 87403 | 33731 | 11692 | 3305 | 48728 |
| 4 | 39 | 38675 | 87404 | 99720 | 101908 | 48729 | 12316 | 2188 | 63233 |

## Worker communication vs compute

| worker | request_id | layers | bytes_recv_total | recv_ms_total | compute_ms_total | recv/compute | compute_share |
|---|---|---|---|---|---|---|---|
| worker0 | 1 | 24 | 4472832 | 29187.97 | 37.02 | 788.438 | 0.001267 |
| worker0 | 2 | 24 | 4386816 | 28457.56 | 42.29 | 672.915 | 0.001484 |
| worker0 | 3 | 24 | 1634304 | 8865.97 | 58.83 | 150.705 | 0.006592 |
| worker0 | 4 | 24 | 1634304 | 10072.51 | 46.62 | 216.056 | 0.004607 |
| worker1 | 1 | 24 | 4558848 | 31610.98 | 69.89 | 452.296 | 0.002206 |
| worker1 | 2 | 24 | 4386816 | 29644.42 | 56.2 | 527.481 | 0.001892 |
| worker1 | 3 | 24 | 1634304 | 10627.92 | 64.32 | 165.235 | 0.006016 |
| worker1 | 4 | 24 | 1720320 | 11095.64 | 65.16 | 170.283 | 0.005838 |

## Per-layer recv/compute distribution (worker receipts)

| worker | request_id | layers | recv_ms_min | recv_ms_median | recv_ms_max | peak_recv_layer | compute_ms_min | compute_ms_median | compute_ms_max |
|---|---|---|---|---|---|---|---|---|---|
| worker0 | 1 | 24 | 0.01 | 1224.95 | 2742.27 | 4 | 0.77 | 1.205 | 8.21 |
| worker0 | 2 | 24 | 0.0 | 1217.59 | 2495.68 | 6 | 0.81 | 1.415 | 9.71 |
| worker0 | 3 | 24 | 0.0 | 419.425 | 576.24 | 13 | 1.01 | 1.66 | 6.57 |
| worker0 | 4 | 24 | 107.37 | 416.325 | 779.95 | 22 | 1.13 | 1.605 | 8.15 |
| worker1 | 1 | 24 | 63.17 | 1346.485 | 2813.58 | 5 | 1.87 | 2.445 | 12.93 |
| worker1 | 2 | 24 | 0.0 | 1255.13 | 2691.3 | 3 | 1.0 | 2.415 | 2.88 |
| worker1 | 3 | 24 | 40.12 | 472.155 | 920.43 | 23 | 1.94 | 2.705 | 4.28 |
| worker1 | 4 | 24 | 184.26 | 473.895 | 930.09 | 21 | 2.41 | 2.66 | 3.04 |

## GQA wire check (FR-602)

- bytes_per_token_per_layer_kv=512; gqa_expansion=7; wire_bytes_per_token_per_layer_expanded=3584; expanded_matches=True

| worker | request_id | layers | observed_bytes_total | observed_bytes_per_layer | inferred_peer_tokens | expanded_model_bytes_total | compact_model_bytes_total | observed_expansion | expanded_matches |
|---|---|---|---|---|---|---|---|---|---|
| worker0 | 1 | 24 | 4472832 | 186368.0 | 52 | 4472832 | 638976 | 7.0 | True |
| worker0 | 2 | 24 | 4386816 | 182784.0 | 51 | 4386816 | 626688 | 7.0 | True |
| worker0 | 3 | 24 | 1634304 | 68096.0 | 19 | 1634304 | 233472 | 7.0 | True |
| worker0 | 4 | 24 | 1634304 | 68096.0 | 19 | 1634304 | 233472 | 7.0 | True |
| worker1 | 1 | 24 | 4558848 | 189952.0 | 53 | 4558848 | 651264 | 7.0 | True |
| worker1 | 2 | 24 | 4386816 | 182784.0 | 51 | 4386816 | 626688 | 7.0 | True |
| worker1 | 3 | 24 | 1634304 | 68096.0 | 19 | 1634304 | 233472 | 7.0 | True |
| worker1 | 4 | 24 | 1720320 | 71680.0 | 20 | 1720320 | 245760 | 7.0 | True |

| request_id | prompt_tokens | peer_tokens_sum | matches |
|---|---|---|---|
| 1 | 105 | 105 | True |
| 2 | 102 | 102 | True |
| 3 | 38 | 38 | True |
| 4 | 39 | 39 | True |

- decode step model: layers_owned_per_domain=12, expanded_bytes_per_domain_per_step=43008, compact_bytes_per_domain_per_step=6144 (model derived; worker log has StationaryDecode sends/recvs counts only)

## Bandwidth sensitivity (model, not physical rate-limit injection)

- units: kbytes_per_s = 10^3 bytes/s
- calibration: n=186, kbytes_per_s=145.438, aggregate_kbytes_per_s=147.661, median_point_kbytes_per_s=148.6, points_min_kbytes_per_s=67.513, points_max_kbytes_per_s=18636800.0, mean_abs_rel_error=690.179182, max_abs_rel_error=128141.16426, excluded_non_positive_samples=6

| request_id | prompt_tokens | bottleneck_worker | bytes_total | compact_bytes_total | compute_ms_total | cp1_prefill_ms | crossover_kbytes_per_s_expanded | crossover_kbytes_per_s_compact |
|---|---|---|---|---|---|---|---|---|
| 1 | 105 | worker1 | 4558848 | 651264 | 69.89 | 1704 | 2789.805 | 398.544 |
| 2 | 102 | worker0 | 4386816 | 626688 | 42.29 | 942 | 4875.811 | 696.544 |
| 3 | 38 | worker0 | 1634304 | 233472 | 58.83 | 1435 | 1187.574 | 169.653 |
| 4 | 39 | worker1 | 1720320 | 245760 | 65.16 | 815 | 2294.249 | 327.75 |

| request_id | kbytes_per_s | expanded_ms | compact_ms |
|---|---|---|---|
| 1 | 50.0 | 91246.85 | 13095.17 |
| 1 | 100.0 | 45658.37 | 6582.53 |
| 1 | 150.0 | 30462.21 | 4411.65 |
| 1 | 200.0 | 22864.13 | 3326.21 |
| 1 | 500.0 | 9187.586 | 1372.418 |
| 1 | 1000.0 | 4628.738 | 721.154 |
| 1 | 10000.0 | 525.775 | 135.016 |
| 1 | 100000.0 | 115.478 | 76.403 |
| 2 | 50.0 | 87778.61 | 12576.05 |
| 2 | 100.0 | 43910.45 | 6309.17 |
| 2 | 150.0 | 29287.73 | 4220.21 |
| 2 | 200.0 | 21976.37 | 3175.73 |
| 2 | 500.0 | 8815.922 | 1295.666 |
| 2 | 1000.0 | 4429.106 | 668.978 |
| 2 | 10000.0 | 480.972 | 104.959 |
| 2 | 100000.0 | 86.158 | 48.557 |
| 3 | 50.0 | 32744.91 | 4728.27 |
| 3 | 100.0 | 16401.87 | 2393.55 |
| 3 | 150.0 | 10954.19 | 1615.31 |
| 3 | 200.0 | 8230.35 | 1226.19 |
| 3 | 500.0 | 3327.438 | 525.774 |
| 3 | 1000.0 | 1693.134 | 292.302 |
| 3 | 10000.0 | 222.26 | 82.177 |
| 3 | 100000.0 | 75.173 | 61.165 |
| 4 | 50.0 | 34471.56 | 4980.36 |
| 4 | 100.0 | 17268.36 | 2522.76 |
| 4 | 150.0 | 11533.96 | 1703.56 |
| 4 | 200.0 | 8666.76 | 1293.96 |
| 4 | 500.0 | 3505.8 | 556.68 |
| 4 | 1000.0 | 1785.48 | 310.92 |
| 4 | 10000.0 | 237.192 | 89.736 |
| 4 | 100000.0 | 82.363 | 67.618 |

## 结论摘要（模型口径）

- GQA wire 核对：展开模型逐 block 精确命中=True，两 worker chunk 和与 prompt_tokens 一致=True，膨胀因子=7（紧凑 512 B/token/层，展开 3584 B）。
- 有效带宽标定：kbytes_per_s=145.438（n=186；aggregate=147.661，median_point=148.6 kB/s；剔除 0.00ms 舍入层 6 条）。
- crossover（ring 预测耗时 == CP=1 prefill baseline）：展开 1187.574–4875.811 kB/s，紧凑 169.653–696.544 kB/s；低于 crossover 时模型预测 ring 慢于 CP=1。

## 诚实边界（spec S4）

- 带宽曲线是「实测 (bytes, recv_ms) 点标定 + 线性模型扫描」的解析预测，不是物理限速注入（dnctl/pfctl/tc 需 root，未实施）；模型曲线不写成实测结论。
- 零 Rust 改动：GQA 紧凑 wire（每 token 每层 512 B = 展开 3584 B 的 1/7）仅为影响评估，未在协议中实施；compact 列由 observed/7 推导。
- 样本仅 1 次 ring run（005 S5-4 的 4 请求 × 2 worker × 24 层，Qwen2-0.5B 几何）；无多 run 重复、无统计显著性检验。
- decode 字节为模型推导（每域 12 层 × 3584 B = 43008 B/step 展开，紧凑 6144 B/step）：worker 日志只有 StationaryDecode sends/recvs 计数，没有逐层 recv/bytes。
- 有效带宽为过原点最小二乘拟合的粗粒度值：逐层点散布大（环锁步等待；avg recv=0.00ms 的舍入层已从拟合剔除并单独计数）；crossover 随每请求 cp1 prefill baseline 与 bottleneck 字节数变化，无跨请求单一值。
- 阶段分解中后序请求的 admit_ms 含 ring 串行占满两域时的排队等待（enqueued→formed），不是传输开销；decode_ms 为 prefill_accepted→completed 的 decode 段（本 trace 每请求 1 step）。
