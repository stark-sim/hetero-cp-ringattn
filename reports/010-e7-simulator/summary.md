# 010 e7-simulator — E7 离散事件调度仿真器：实测校准 + 2 节点验证误差 + 策略空间 sweep

- 生成时间（UTC）：2026-12-25T11:34:46Z
- 代码基线：`0ed7fd8c987f7af79cc7501e00e6d8c8a728c733`（零 Rust 改动：仅 sim/、scripts/、docs/、reports/；`rust/` 未修改）
- 输出性质：`data_source=simulator:e7-discrete-event` —— 全部仿真数值为模型级输出（实测参数校准 + 合成/实测 trace），不是物理实测
- 脚本：`scripts/run_e7_simulator.sh`（本次 PHASE=analyze）；复跑命令与完整环境见同目录 `cmd.txt`
- 原始产物（`raw/`，已由 `.gitignore` 的 `reports/**/raw/` 忽略；本报告由 `PHASE=analyze` 从 raw 生成）：
- `raw/sim_calibration.json`（FR-1001 校准，sha256 `8927a585489221a7ff99dccf42dde5e33f68fc7964afb0ecc0d3090622d48c25`）
- `raw/sim_validation.json`（FR-1003 2 节点验证误差，sha256 `ac8d8940040af375eeb5537ddb38f14e22a02f9fc694d152ebfe9ac8b8e2d329`）
- `raw/sim_sweep.json`（FR-1004 五维 sweep + 策略表，sha256 `91245773131f0f41a24e4fcd05703f3b76dcebd4d83505f06e1f81fa3ecc3e89`）
- raw 内记录 commit：calibration `0aaeeb1777e9d46000d63410ecea0a4ad6f2aeea` / validation `e212051698338590c3a05764076ffbca328a374d` / sweep `4eda68818c964cb5d71941cb0dbe6a5731c5df1a`

## 1. 输入与校准（FR-1001，`raw/sim_calibration.json`）

- schema：`e7-calibration-v0`；generated_at：2026-12-25T11:11:29Z；raw commit：`0aaeeb1777e9d46000d63410ecea0a4ad6f2aeea`；skipped：0；warnings：0
- 说明：profiles are empirical CP=1 fits (prefill_ms = intercept + slope * prompt_tokens; decode per step median); intercept may be negative and is clamped to MIN_PREFILL_MS in the engine; ring bytes model follows 006 GQA-expanded wire (3584 B/token/layer) with the measured effective bandwidth; capacity demand follows 005 total_kv (prompt + max_output_tokens) * 12288 B

### 1.1 CP=1 worker profiles（per-request prefill / decode 拟合）

| profile | backend | fit | n | intercept_ms | ms_per_token | decode_ms_per_step | capacity_mb | effective_capacity_mb | mean_abs_err_ms | max_abs_err_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| laptop-4060 | cuda | origin_single_point | 1 | 0.0000 | 37.763158 | 972.0 | 6485 | 4949 | 0.00 | 0.00 |
| mac-mps | mps | least_squares | 3 | 475.1447 | 8.274658 | 387.0 | 8192 | 6656 | 251.44 | 377.16 |
| white-4090 | cuda | least_squares | 4 | -38.8612 | 1.455792 | 13.0 | 22406 | 20870 | 40.31 | 80.63 |

- 口径：`prefill_ms = intercept_ms + ms_per_token × prompt_tokens`（样本 <2 时过原点单点拟合 `origin_single_point`）；`decode_ms_per_step = median(decode_ms / max(1, output_tokens − 1))`；intercept 允许为负（引擎 clamp 到 MIN_PREFILL_MS=1.0）。

### 1.2 拟合残差（per-request prefill）

| profile | request_id | prompt_tokens | observed_ms | predicted_ms | abs_err_ms |
|---|---|---|---|---|---|
| laptop-4060 | r00002 | 38 | 1435.0 | 1435.000 | 0.000 |
| mac-mps | r00000 | 105 | 1704.0 | 1343.984 | 360.016 |
| mac-mps | r00001 | 102 | 942.0 | 1319.160 | 377.160 |
| mac-mps | r00003 | 39 | 815.0 | 797.856 | 17.144 |
| white-4090 | r00000 | 105 | 191.0 | 113.997 | 77.003 |
| white-4090 | r00001 | 102 | 29.0 | 109.630 | 80.630 |
| white-4090 | r00002 | 38 | 19.0 | 16.459 | 2.541 |
| white-4090 | r00003 | 39 | 19.0 | 17.915 | 1.085 |

### 1.3 ring 参数（006 标定 + GQA wire）

| 参数 | 值 |
|---|---|
| ring.layers | 24 |
| ring.wire_bytes_per_token_per_layer | 3584 |
| ring.effective_bandwidth_kbytes_per_s | 145.438 |
| ring.prefill_compute_ms | 57.515 |
| ring.bandwidth_sample_n | 186 |
| ring.compute_samples | 8 |
| ring.source | reports/006-e4-overhead-bandwidth/raw/e4_overhead_report.json |
| ring.decode_compute_ms | null（006 未导出；引擎按 0） |

### 1.4 容量几何（008）

| 参数 | 值 |
|---|---|
| capacity.layers | 24 |
| capacity.bytes_per_token_per_layer | 512 |
| capacity.bytes_per_token | 12288 |
| capacity.reserve_mb | 1536 |
| capacity.demand_formula | (prompt_tokens + max_output_tokens) * bytes_per_token |

### 1.5 校准来源（raw 相对路径 + sha256）

| raw 来源 | sha256 |
|---|---|
| `reports/005-e2-dispatch-comparison/raw/cp1_events.jsonl` | `40143f794a134e44ab58fe7b5fe1e3224d30e4bb41a89a52d2d3c3c703b4ad6a` |
| `reports/005-e2-dispatch-comparison/raw/cp1_coordinator.log` | `34f974dedd549351d7ced9134fccf5b2328a86a38c7310da538e3cb3db0a444e` |
| `reports/005-e2-dispatch-comparison/raw/cp1_workers_before.json` | `51612dcafc67a58016135feccd3601c367bcb7312123730f6564f6ffaa3efa8b` |
| `reports/009-e5-homogeneous-baseline/raw/e5_single_events.jsonl` | `5d5fa5544d816ed265d87a864b4bf60d406a7702c6735314797010a99e17c4b5` |
| `reports/009-e5-homogeneous-baseline/raw/e5_single_workers.json` | `48fb82675a2e3664f8afe263452af3575091563f6935cfa3bb952af696e7deb9` |
| `reports/006-e4-overhead-bandwidth/raw/e4_overhead_report.json` | `1e7b0db691f6f766cf0fcb1493ff06124f203eebcd828015e696dd86d07dffeb` |

## 2. 2 节点验证误差（FR-1003，三臂 + 009 single 自洽）

- schema：`e7-validation-v0`；generated_at：2026-12-25T11:22:59Z；raw commit：`e212051698338590c3a05764076ffbca328a374d`；trace_sha256_expected：`61c6a6cc20f1358dbf103ce3582d2d68b4607f707a7b3561f0346dd77ce58b60`
- calibration：`reports/010-e7-simulator/raw/sim_calibration.json`（sha256 `8927a585489221a7ff99dccf42dde5e33f68fc7964afb0ecc0d3090622d48c25`，schema `e7-calibration-v0`）；对比字段：window_ms / goodput / slo_met / TTFT p50·p99 / TPOT p50 / counts.*；误差如实，未调参

### 2.1 臂配置与误差摘要

| arm | workers | dispatch | bandwidth kB/s | policy | slots | self_consistency | requests | worst rel err | TTFT abs_err max/mean ms | TPOT abs_err max/mean ms |
|---|---|---|---|---|---|---|---|---|---|---|
| adaptive | mac-mps:8192 + laptop-4060:6485 | adaptive | 145.438 | fcfs | 1 | false | 4 | latency.ttft_ms.p99=149.16% | 2934.00 / 1003.25 | 1613.00 / 810.50 |
| cp1 | mac-mps:8192 + laptop-4060:6485 | cp1 | 145.438 | fcfs | 1 | false | 4 | latency.tpot_ms.p50=43.05% | 2910.00 / 1313.50 | 585.00 / 343.25 |
| ring | mac-mps:8192 + laptop-4060:6485 | ring | 145.438 | fcfs | 1 | false | 4 | latency.ttft_ms.p50=92.56% | 38461.00 / 27942.50 | 3351.00 / 2602.50 |
| single_4090 | white-4090:22406 | cp1 | 145.438 | fcfs | 1 | true | 4 | latency.ttft_ms.p50=161.22% | 81.00 / 40.75 | 8.00 / 2.00 |

### 2.2 字段误差表（sim vs measured）

| arm | field | sim | measured | signed_err | abs_err | rel_err_pct |
|---|---|---|---|---|---|---|
| adaptive | counts.finished | 4 | 4 | 0 | 0 | 0.00 |
| adaptive | counts.long_accepted | 2 | 2 | 0 | 0 | 0.00 |
| adaptive | counts.rejected | 0 | 0 | 0 | 0 | n/a |
| adaptive | latency.tpot_ms.p50 | 387.00 | 531.00 | -144.00 | 144.00 | 27.12 |
| adaptive | latency.ttft_ms.p50 | 1614.00 | 934.00 | 680.00 | 680.00 | 72.81 |
| adaptive | latency.ttft_ms.p99 | 3792.96 | 1522.30 | 2270.66 | 2270.66 | 149.16 |
| adaptive | throughput.goodput_per_s | 0.6807 | 0.8755 | -0.1947 | 0.1947 | 22.24 |
| adaptive | throughput.slo_met | 4 | 4 | 0 | 0 | 0.00 |
| adaptive | window_ms | 5876 | 4569 | 1307.0 | 1307.0 | 28.61 |
| cp1 | counts.finished | 4 | 4 | 0 | 0 | 0.00 |
| cp1 | counts.long_accepted | 2 | 2 | 0 | 0 | 0.00 |
| cp1 | counts.rejected | 0 | 0 | 0 | 0 | n/a |
| cp1 | latency.tpot_ms.p50 | 387.00 | 679.50 | -292.50 | 292.50 | 43.05 |
| cp1 | latency.ttft_ms.p50 | 1614.00 | 1570.00 | 44.00 | 44.00 | 2.80 |
| cp1 | latency.ttft_ms.p99 | 3792.96 | 3176.49 | 616.47 | 616.47 | 19.41 |
| cp1 | throughput.goodput_per_s | 0.6807 | 0.5549 | 0.1258 | 0.1258 | 22.67 |
| cp1 | throughput.slo_met | 4 | 3 | 1 | 1 | 33.33 |
| cp1 | window_ms | 5876 | 5406 | 470.0 | 470.0 | 8.69 |
| ring | counts.finished | 4 | 4 | 0 | 0 | 0.00 |
| ring | counts.long_accepted | 2 | 2 | 0 | 0 | 0.00 |
| ring | counts.rejected | 0 | 0 | 0 | 0 | n/a |
| ring | latency.tpot_ms.p50 | 296.00 | 2879.00 | -2583.00 | 2583.00 | 89.72 |
| ring | latency.ttft_ms.p50 | 75983.50 | 39460.00 | 36523.50 | 36523.50 | 92.56 |
| ring | latency.ttft_ms.p99 | 95104.75 | 60576.34 | 34528.41 | 34528.41 | 57.00 |
| ring | throughput.goodput_per_s | 0.0204 | 0.0199 | 0.0005 | 0.0005 | 2.62 |
| ring | throughput.slo_met | 2 | 2 | 0 | 0 | 0.00 |
| ring | window_ms | 97816 | 100379 | -2563.0 | 2563.0 | 2.55 |
| single_4090 | counts.finished | 4 | 4 | 0 | 0 | 0.00 |
| single_4090 | counts.long_accepted | 2 | 2 | 0 | 0 | 0.00 |
| single_4090 | counts.rejected | 0 | 0 | 0 | 0 | n/a |
| single_4090 | latency.tpot_ms.p50 | 13.00 | 13.00 | 0.00 | 0.00 | 0.00 |
| single_4090 | latency.ttft_ms.p50 | 64.00 | 24.50 | 39.50 | 39.50 | 161.22 |
| single_4090 | latency.ttft_ms.p99 | 113.88 | 186.14 | -72.26 | 72.26 | 38.82 |
| single_4090 | throughput.goodput_per_s | 1.9531 | 1.9259 | 0.0273 | 0.0273 | 1.42 |
| single_4090 | throughput.slo_met | 4 | 4 | 0 | 0 | 0.00 |
| single_4090 | window_ms | 2048 | 2077 | -29.0 | 29.0 | 1.40 |

### 2.3 逐请求误差（TTFT / TPOT）

| arm | request_id | kind | prompt_tokens | ttft sim | ttft measured | ttft signed_err | tpot sim | tpot measured | tpot signed_err |
|---|---|---|---|---|---|---|---|---|---|
| adaptive | r00000 | long | 105 | 1344 | 950.0 | 394.0 | 387.0 | 153.0 | 234.0 |
| adaptive | r00001 | long | 102 | 3852 | 918.0 | 2934.0 | 972.0 | 99.0 | 873.0 |
| adaptive | r00002 | short | 38 | 790 | 449.0 | 341.0 | 387.0 | 2000.0 | -1613.0 |
| adaptive | r00003 | short | 39 | 1884 | 1540.0 | 344.0 | 387.0 | 909.0 | -522.0 |
| cp1 | r00000 | long | 105 | 1344 | 1705.0 | -361.0 | 387.0 | 387.0 | 0.0 |
| cp1 | r00001 | long | 102 | 3852 | 942.0 | 2910.0 | 972.0 | 1465.0 | -493.0 |
| cp1 | r00002 | short | 38 | 790 | 1435.0 | -645.0 | 387.0 | 972.0 | -585.0 |
| cp1 | r00003 | short | 39 | 1884 | 3222.0 | -1338.0 | 387.0 | 92.0 | 295.0 |
| ring | r00000 | long | 105 | 35543 | 33497.0 | 2046.0 | 296.0 | 3647.0 | -3351.0 |
| ring | r00001 | long | 102 | 69739 | 31278.0 | 38461.0 | 295.0 | 2453.0 | -2158.0 |
| ring | r00002 | short | 38 | 82228 | 45423.0 | 36805.0 | 296.0 | 3305.0 | -3009.0 |
| ring | r00003 | short | 39 | 95503 | 61045.0 | 34458.0 | 296.0 | 2188.0 | -1892.0 |
| single_4090 | r00000 | long | 105 | 114 | 191.0 | -77.0 | 13.0 | 21.0 | -8.0 |
| single_4090 | r00001 | long | 102 | 110 | 29.0 | 81.0 | 13.0 | 13.0 | 0.0 |
| single_4090 | r00002 | short | 38 | 16 | 20.0 | -4.0 | 13.0 | 13.0 | 0.0 |
| single_4090 | r00003 | short | 39 | 18 | 19.0 | -1.0 | 13.0 | 13.0 | 0.0 |

- note：simulator outputs are model-level only (data_source=simulator:e7-discrete-event); measured metrics come from 005 raw/<arm>_bench_report.json and 009 raw/e5_single_bench_report.json
- note：two-node config: mac-mps 8192 MiB + laptop-4060 6485 MiB (005 cp1 workers_before; the three measured 005 arms recorded 6485/6505/6325 MiB), reserve 1536 MiB each, policy fcfs, slots 1, bandwidth from calibration ring.effective_bandwidth_kbytes_per_s
- note：single_4090 carries self_consistency=true: the white-4090 profile was fitted from the same 009 single events (same trace), so this arm checks engine/model consistency rather than out-of-sample accuracy
- note：simplifications: no coordinator serialization / cold start / capacity jitter; ring decode compute is not exported by 006 (modelled as 0); no parameter tuning was applied to reduce error

## 3. 五维 sweep 表 + 关键阈值（FR-1004，`raw/sim_sweep.json`）

- schema：`e7-sweep-v0`；generated_at：2026-12-25T11:26:33Z；raw commit：`4eda68818c964cb5d71941cb0dbe6a5731c5df1a`；calibration：`reports/010-e7-simulator/raw/sim_calibration.json`（sha256 `8927a585489221a7ff99dccf42dde5e33f68fc7964afb0ecc0d3090622d48c25`，schema `e7-calibration-v0`）；base trace_sha256：`5107820a2abff78c7ced8f6f426ae6a995aafc49af8b33e2be05c209c8d38249`
- base 场景：4 × white-4090（capacity 22406 MiB，reserve 1536 MiB）| bw 1500.000 kB/s | long_ratio 0.25 | slots 1 | policy fcfs | dispatch adaptive
- base trace（`gen-trace` 合成）：seed=101，num_requests=64，short_prompt=32–64，long_prompt=2048–8192，short_output=2–4，long_output=4–8，arrival_rate=0.500/s，start_ms=0，long SLO ttft=5000 ms / tpot=200 ms

### 3.1 workers（white-4090 数）

| workers | dispatch | goodput/s | slo_met | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | long_acceptance | rejected | window_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cp1 | 0.3108 | 48 | 18740.5 | 36288.3 | 13.0 | 64 | 1.00 | 0 | 154430 |
| 1 | adaptive | 0.3108 | 48 | 18740.5 | 36288.3 | 13.0 | 64 | 1.00 | 0 | 154430 |
| 1 | ring | 0.4897 | 64 | 58.0 | 68.7 | 0.0 | 64 | 1.00 | 0 | 130699 |
| 2 | cp1 | 0.3584 | 49 | 485.0 | 13668.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 2 | adaptive | 0.3584 | 49 | 485.0 | 13668.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 2 | ring | 0.0174 | 47 | 1522959.5 | 2568231.9 | 28.7 | 64 | 1.00 | 0 | 2699410 |
| 4 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 4 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 4 | ring | 0.0116 | 47 | 2314304.0 | 3911289.8 | 43.0 | 64 | 1.00 | 0 | 4042913 |
| 8 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 8 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 8 | ring | 0.0100 | 47 | 2710719.5 | 4583795.5 | 50.0 | 64 | 1.00 | 0 | 4715622 |

### 3.2 hetero（4 worker，最后一个 worker speed_scale = 值；1.0 = 同构）

| hetero | dispatch | goodput/s | slo_met | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | long_acceptance | rejected | window_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 1.0 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 1.0 | ring | 0.0116 | 47 | 2314304.0 | 3911289.8 | 43.0 | 64 | 1.00 | 0 | 4042913 |
| 2.0 | cp1 | 0.3657 | 50 | 40.5 | 12537.5 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 2.0 | adaptive | 0.3657 | 50 | 40.5 | 12537.5 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 2.0 | ring | 0.0116 | 47 | 2314304.0 | 3911289.8 | 43.0 | 64 | 1.00 | 0 | 4042913 |
| 4.0 | cp1 | 0.3657 | 50 | 48.0 | 17736.7 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 4.0 | adaptive | 0.3657 | 50 | 48.0 | 17736.7 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 4.0 | ring | 0.0116 | 47 | 2314304.0 | 3911289.8 | 43.0 | 64 | 1.00 | 0 | 4042913 |
| 8.0 | cp1 | 0.3657 | 50 | 48.0 | 28135.6 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 8.0 | adaptive | 0.3657 | 50 | 48.0 | 28135.6 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 8.0 | ring | 0.0116 | 47 | 2314304.0 | 3911289.8 | 43.0 | 64 | 1.00 | 0 | 4042913 |

### 3.3 bandwidth（ring 带宽 kB/s）

| bandwidth | dispatch | goodput/s | slo_met | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | long_acceptance | rejected | window_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 50.0 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 50.0 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 50.0 | ring | 0.0004 | 47 | 71292685.0 | 120919189.8 | 1290.2 | 64 | 1.00 | 0 | 121088404 |
| 145.438 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 145.438 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 145.438 | ring | 0.0011 | 47 | 24465509.5 | 41487594.2 | 443.6 | 64 | 1.00 | 0 | 41631290 |
| 500.0 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 500.0 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 500.0 | ring | 0.0039 | 47 | 7068731.0 | 11977938.3 | 129.0 | 64 | 1.00 | 0 | 12112153 |
| 1500.0 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 1500.0 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 1500.0 | ring | 0.0116 | 47 | 2314304.0 | 3911289.8 | 43.0 | 64 | 1.00 | 0 | 4042913 |
| 5000.0 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 5000.0 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 5000.0 | ring | 0.0385 | 47 | 653162.5 | 1091382.5 | 13.0 | 64 | 1.00 | 0 | 1222098 |
| 50000.0 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 50000.0 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 50000.0 | ring | 0.3319 | 48 | 14168.0 | 29421.7 | 1.3 | 64 | 1.00 | 0 | 144619 |

### 3.4 long_ratio（长请求占比；每个占比用同 seed 重新生成 trace）

| long_ratio | dispatch | goodput/s | slo_met | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | long_acceptance | rejected | window_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | cp1 | 0.4918 | 64 | 30.0 | 54.0 | 13.0 | 64 | n/a | 0 | 130121 |
| 0.0 | adaptive | 0.4918 | 64 | 30.0 | 54.0 | 13.0 | 64 | n/a | 0 | 130121 |
| 0.0 | ring | 0.4421 | 64 | 12551.5 | 25970.6 | 43.0 | 64 | n/a | 0 | 144759 |
| 0.25 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 0.25 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 0.25 | ring | 0.0116 | 47 | 2314304.0 | 3911289.8 | 43.0 | 64 | 1.00 | 0 | 4042913 |
| 0.5 | cp1 | 0.2158 | 30 | 6522.5 | 15092.5 | 13.0 | 64 | 1.00 | 0 | 139011 |
| 0.5 | adaptive | 0.2158 | 30 | 6522.5 | 15092.5 | 13.0 | 64 | 1.00 | 0 | 139011 |
| 0.5 | ring | 0.0030 | 27 | 5178832.5 | 8860400.4 | 43.0 | 64 | 1.00 | 0 | 8991728 |
| 0.75 | cp1 | 0.1315 | 19 | 8300.0 | 18637.0 | 13.0 | 64 | 1.00 | 0 | 144518 |
| 0.75 | adaptive | 0.1315 | 19 | 8300.0 | 18637.0 | 13.0 | 64 | 1.00 | 0 | 144518 |
| 0.75 | ring | 0.0012 | 13 | 6183965.5 | 11013201.0 | 43.0 | 64 | 1.00 | 0 | 11150036 |
| 1.0 | cp1 | 0.0318 | 5 | 10397.5 | 21049.4 | 13.0 | 64 | 1.00 | 0 | 157152 |
| 1.0 | adaptive | 0.0318 | 5 | 10397.5 | 21049.4 | 13.0 | 64 | 1.00 | 0 | 157152 |
| 1.0 | ring | 0.0000 | 0 | 6851316.0 | 13849360.2 | 43.0 | 64 | 1.00 | 0 | 14192020 |

### 3.5 quota（slots_per_worker）

| quota | dispatch | goodput/s | slo_met | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | long_acceptance | rejected | window_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 1 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 1 | ring | 0.0116 | 47 | 2314304.0 | 3911289.8 | 43.0 | 64 | 1.00 | 0 | 4042913 |
| 2 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 2 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 2 | ring | 0.0231 | 47 | 1107722.0 | 1904267.6 | 43.0 | 64 | 1.00 | 0 | 2034544 |
| 4 | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 4 | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 1.00 | 0 | 136729 |
| 4 | ring | 0.0423 | 47 | 506681.0 | 989464.7 | 43.0 | 64 | 1.00 | 0 | 1112389 |

### 3.6 关键阈值与派生观察（`sim/report.py` 由 raw 计算）

- adaptive ≡ cp1：全部 22 对 (axis, value) 点的 metrics 9 字段逐项相等（容量墙不生效，见下）。
- 容量余量（解释 adaptive ≡ cp1）：base trace 最长 long 请求 demand = (8192 + 8) × 12288 B = 96.09 MiB；单域预算 (22406 − 1536) MiB = 20870 MiB（≈ 1780906 tokens，217.2× 最长请求）；fits=true → adaptive 不触发 ring，ring 仅在显式 dispatch=ring 时出现。
- workers 扩展性：cp1 TTFT p50 1→18740.5、2→485.0、4→38.0、8→38.0（首档→基准 4 worker 比值 493.17×）；cp1 goodput 1→0.3108、2→0.3584、4→0.3657、8→0.3657（基准/首档 1.18×）；最后两档 metrics 完全相同（饱和）。
- ring TTFT p50 1→58.0、2→1522959.5、4→2314304.0、8→2710719.5；ring goodput 1→0.4897、2→0.0174、4→0.0116、8→0.0100；k=1 退化（零域间通信：tpot_p50=0.0）。
- hetero 衰减：cp1 TTFT p99 1.0→10619.2、2.0→12537.5、4.0→17736.7、8.0→28135.6（最高档/基准 2.65×）；cp1 window_ms 取值 136729（arrival span 约束）；ring 各档 metrics 完全相同（模型 ring 不乘 speed_scale）。
- bandwidth 阈值：ring/cp1 TTFT p50 比值 50.0→1876123.3×、145.438→643829.2×、500.0→186019.2×、1500.0→60902.7×、5000.0→17188.5×、50000.0→372.8×；扫描范围内 ring TTFT 始终劣于 cp1（最小比值 372.8× @ 50000.0 kB/s）；按 ring TTFT ∝ 1/bw 从最大档外推 parity 带宽 ≈ 18642105 kB/s（模型级外推，远超扫描范围，仅示阈值量级）；最大档 50000.0 kB/s 下 ring/cp1 goodput 比值 0.9076。
- long_ratio：cp1 goodput 0.0→0.4918、0.25→0.3657、0.5→0.2158、0.75→0.1315、1.0→0.0318；slo_met 0.0→64、0.25→50、0.5→30、0.75→19、1.0→5；long_acceptance 0.0→n/a、0.25→1.00、0.5→1.00、0.75→1.00、1.0→1.00（0.0 无 long 请求时为 n/a）；ring slo_met 0.0→64、0.25→47、0.5→27、0.75→13、1.0→0；goodput 最高/最低 = 0.0647。
- quota（slots_per_worker）：cp1 各档 metrics 完全相同（轻载无排队）；ring goodput 1→0.0116、2→0.0231、4→0.0423；ring TTFT p50 1→2314304.0、2→1107722.0、4→506681.0；ring window_ms 1→4042913、2→2034544、4→1112389。

## 4. 策略对照（基准场景 × policy × dispatch）

| policy | dispatch | goodput/s | slo_met | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | rejected | long_acceptance | window_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| fcfs | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 0 | 1.00 | 136729 |
| capacity-greedy | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 0 | 1.00 | 136729 |
| slo-aware | cp1 | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 0 | 1.00 | 136729 |
| fcfs | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 0 | 1.00 | 136729 |
| capacity-greedy | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 0 | 1.00 | 136729 |
| slo-aware | adaptive | 0.3657 | 50 | 38.0 | 10619.2 | 13.0 | 64 | 0 | 1.00 | 136729 |

- 派生观察：6/6 行 metrics 完全相同（goodput=0.3657 / slo_met=50 / TTFT p50=38.0 ms / TTFT p99=10619.2 ms / TPOT p50=13.0 ms / window_ms=136729）。基准负载轻（trace seed=101，num_requests=64，arrival_rate=0.5/s）：pending 队列几乎不超过 1，三种策略排序在本基准负载下不可区分；策略语义排序（fcfs / capacity-greedy / slo-aware）由 S10-2 `sim/tests/test_engine.py` 单测覆盖，本表仅为基准场景模型级观测。

## 5. 诚实边界

- **模型级输出**：全部数值为校准参数 + 合成/实测 trace 的离散事件仿真结果（`data_source=simulator:e7-discrete-event`），不是物理实测；不得写成实测结论。
- **单一确定性种子**：sweep 用合成 trace（seed=101，64 请求）；无置信区间、无统计显著性、无多次重复。
- **未建模项**：coordinator 协作循环串行、冷启动、动态容量抖动、网络抖动；`slots_per_worker > 1` 是纯并发配额，不含算力/带宽争用减速。
- **ring 模型简化**：decode compute 未被 006 导出 → 引擎按 0（ring TPOT 偏低）；ring 模型不乘 worker `speed_scale`（hetero 轴 ring metrics 不变）；`ring_k=1` 为零域间通信退化边界；bandwidth 轴采用校准标定值/线性带宽模型，无物理限速注入。
- **验证误差如实**：三臂 sim vs measured 与 009 single 误差见 §2，未调参硬拟合；`single_4090` 的 white-4090 profile 与 009 single 同源（同一 trace 拟合）→ `self_consistency=true` 仅验引擎/模型自洽，不是样本外精度。
- **容量墙不生效**：base 场景单域预算（22406−1536 MiB）≫ 最长 long 请求 demand（≈96 MiB）→ adaptive ≡ cp1（§3.6）；不得把容量墙写成「CP 必须」：对 Qwen2-0.5B 真实容量下绑定约束是模型上下文 131072，超容量场景仅为模型级探索。
- **策略差异**：基准负载轻，policy table 6 行 metrics 相同（§4）；策略语义排序由 S10-2 单测覆盖，不代表负载压力下无可区分。
- **非目标**：不做 RL（E6/007）；零 Rust 改动；不改 005/006/008/009 已有产物与 raw 定义；raw 缺失时对应节写 skipped（fail-closed，不伪造数值）。

## 6. 复现命令

```bash
# 在仓库根目录（hetero-cp-ringattn）执行
bash -n scripts/run_e7_simulator.sh
python3 -m py_compile sim/*.py sim/tests/*.py experiments/bench/*.py
python3 -m unittest discover -s sim/tests -p 'test_*.py'
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'

# 整链（calibrate -> validate -> sweep -> analyze；只读本地 raw，不触网）
PHASE=all bash scripts/run_e7_simulator.sh

# 分阶段（SKIP_*=1 复用已有 raw）
PHASE=calibrate bash scripts/run_e7_simulator.sh  # -> raw/sim_calibration.json
PHASE=validate bash scripts/run_e7_simulator.sh   # -> raw/sim_validation.json
PHASE=sweep bash scripts/run_e7_simulator.sh      # -> raw/sim_sweep.json
SKIP_CALIBRATE=1 SKIP_VALIDATE=1 SKIP_SWEEP=1 PHASE=analyze bash scripts/run_e7_simulator.sh  # -> summary.md + cmd.txt

# 等价直接调用
python3 -m sim.cli calibrate
python3 -m sim.cli validate
python3 -m sim.cli sweep
python3 -m sim.cli report
```
