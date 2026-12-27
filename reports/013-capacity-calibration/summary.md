# 013 capacity-calibration — 设备/链路画像、计时修正、五要素账本与三类样例（E8 首批）

- 生成时间（UTC）：2026-12-27T15:15:40Z
- 规格：`docs/specs/013-capacity-calibration/{spec,plan,tasks}.md`；脚本：`scripts/run_013_capacity_calibration.sh`
- 原始产物（`raw/`，不入库）：`raw/profile/*`、`raw/device_profile.json`、`raw/link_profile.json`、`raw/e2_timing_correction.{json,md}`、`raw/timing/*`、`raw/capacity_ledger.{json,md}`、`raw/admission_errors.json`、`raw/checks/*`、`raw/probe/*`、`raw/samples.json`。本报告由 `PHASE=analyze` 从 raw 生成。

## 1. 输入与拓扑

| host | backend | device | memory total MiB | memory used MiB | memory free MiB | system RAM MiB | CPU | raw 规则 | 采集模型 |
|---|---|---|---|---|---|---|---|---|---|
| mac | mps | Apple M1 Pro (MPS, macOS 27.4) | n/a | n/a | n/a | 16384 | Apple M1 Pro | mps_total_ram_over_2 | qwen2-0.5b |
| white | cuda | NVIDIA GeForce RTX 4090 | 24564 | 245 | 23886 | 91835 | AMD Ryzen 7 9800X3D 8-Core Processor | cuda_free_vram | qwen2-0.5b, qwen2-0.5b-1m, qwen2.5-3b-instruct, qwen2.5-7b-instruct |
| pearl | hip | AMD Radeon RX 9060 XT | 16304 | 89 | 16215 | 31881 | 12th Gen Intel(R) Core(TM) i7-12700KF | rocm_free_vram | qwen2-0.5b-1m, qwen2.5-3b-instruct, qwen2.5-7b-instruct |
| laptop | cuda | NVIDIA GeForce RTX 4060 Laptop GPU | 8188 | 20 | 7766 | 15722 | 12th Gen Intel(R) Core(TM) i7-12650H | cuda_free_vram | qwen2-0.5b, qwen2-0.5b-1m |

- 拓扑：本地 Mac（MPS，coordinator 不参与计算时仅客户端）↔ white RTX 4090（CUDA，100.118.253.68）↔ pearl RX 9060 XT（ROCm/HIP，100.111.242.55）↔ laptop RTX 4060（CUDA，100.96.154.1）。端口段 30010–30012 / 18193（与 004/005/008/009 不重叠）。
- 数据来源分级：`measured`（本次真机探针/画像）、`existing_measured`（004/005/008/009 raw 复算）、`model_level`（公式与账本复算）、`mechanism_validation`、`blocked`；表内显式标注。
- 模型几何来自各主机 `config.json` 与权重文件字节和（`raw/profile/device_<host>.json`），与 `experiments/bench/calibration.py` 注册表一致：Qwen2-0.5B / 0.5B-1M 24 层 × 2 kv_heads × 64 = 512 B/token/layer（12,288 B/token），Qwen2.5-3B 36×2×128 = 1024 B/token/layer（36,864 B/token），Qwen2.5-7B 28×4×128 = 2048 B/token/layer（57,344 B/token）。
- 不可达/未纳入：sd-1、sd-2、v100-1/2、npu-910a、a100-4x 维持 blocked（沿用 009 审计，不重试）。

## 2. 设备与链路画像（FR-1301）

### 2.1 链路（`raw/link_profile.json`）

| pair | RTT from | RTT avg ms (min/max) | loss % | a→b MB/s | b→a MB/s | 方法/备注 |
|---|---|---|---|---|---|---|
| mac↔white | mac | 113.107 (88.488/125.904) | 0 | 0.4002 (10.48s, 4194304 B) | 0.5163 (8.12s, 4194304 B) | direction = data flow; mac pairs use local upload/download, remote pairs try nested-ssh push (a initiates to b) then pul |
| mac↔pearl | mac | 155.494 (85.022/285.938) | 0 | 0.461 (9.10s, 4194304 B) | 0.5096 (8.23s, 4194304 B) | direction = data flow; mac pairs use local upload/download, remote pairs try nested-ssh push (a initiates to b) then pul |
| mac↔laptop | mac | 129.288 (93.243/196.918) | 0 | 0.4039 (10.38s, 4194304 B) | 0.5184 (8.09s, 4194304 B) | direction = data flow; mac pairs use local upload/download, remote pairs try nested-ssh push (a initiates to b) then pul |
| white↔pearl | white | 16.212 (5.479/36.572) | 0 | 2.0997 (2.00s, 4194304 B) | 1.9698 (2.13s, 4194304 B) | direction = data flow; mac pairs use local upload/download, remote pairs try nested-ssh push (a initiates to b) then pul |
| white↔laptop | white | 20.652 (5.102/43.698) | 0 | 2.1664 (1.94s, 4194304 B) | 2.2627 (1.85s, 4194304 B) | direction = data flow; mac pairs use local upload/download, remote pairs try nested-ssh push (a initiates to b) then pul |
| pearl↔laptop | pearl | 43.836 (3.477/111.506) | 0 | error: nested-ssh-push(pearl->laptop): rc=255 received=None Host key verifica | error: nested-ssh-push(laptop->pearl): rc=255 received=None stark@100.111.242 | direction = data flow; mac pairs use local upload/download, remote pairs try nested-ssh push (a initiates to b) then pul |

- RTT 为 `ping -c 3 -i 0.2`（macOS `-W 1000`，Linux `-W 1`）；带宽为 `ssh-pipe`（`dd bs=1048576 count=4 | ssh peer 'cat > /dev/null'`），墙钟含 ssh 建连开销，故为下界；`a→b` 表示数据从 a 流向 b。
- 不同方法（iperf3 vs ssh-pipe）不混比；ssh 不通的方向如实记 error（pearl↔laptop: a_to_b=nested-ssh-push(pearl->laptop): rc=255 received=None Host key verification failed. \| neste; b_to_a=nested-ssh-push(laptop->pearl): rc=255 received=None stark@100.111.242.55: Permission deni），不伪造。
- 链路为 2026-12-27T15:12:53Z 快照：RTT 仅 3 次 ping 且 Tailscale 路径抖动明显（同一对链路在不同次画像中 avg/max 波动大），带宽为含建连开销的 ssh-pipe 下界；只作画像记录，不作为带宽扫描结论。

### 2.2 画像规则

- CUDA（white/laptop）：raw = 采集时 free VRAM（`nvidia-smi`）；ROCm（pearl）：raw = total − used（`rocm-smi --showmeminfo vram --csv`）；MPS（Mac）：raw = 系统 RAM / 2（`rust/src/capacity.rs`，不扣权重）。
- 实测握手 raw 来源（fold-in 自 E5/E2/013 探针 `GET /workers` 动态握手，多次取 min）：mac=n/a; white: qwen2-0.5b 22406 MiB, qwen2-0.5b-1m 21960 MiB, qwen2.5-3b-instruct 17290 MiB; pearl: qwen2-0.5b-1m 14507 MiB; laptop: qwen2-0.5b 6325 MiB；未列入的模型为 `projected`（见 §4.1 `raw_source`），MPS 恒为 RAM/2。每次握手值可在 raw/profile 与 raw/probe/*/workers_before.json 回溯。

## 3. 端到端计时修正（FR-1302，E2 三臂复算）

口径：`coordinator_ttft_ms = prefill_accepted − enqueued`（E2 原口径）；`client_perceived_ttft_ms = (enqueued − trace_arrival) + coordinator_ttft_ms`；`pre_enqueue_wait_ms = enqueued − trace_arrival`；`queue_ms = formed − enqueued`；`prefill_ms = prefill_accepted − formed`；`decode_ms = completed − prefill_accepted`；`service_ms = completed − enqueued`；`residual_ms = client_wall_ms − (pre_enqueue_wait + service)`（HTTP/时钟残差，仅信息项）。

| arm | matched | TTFT coord p50 (ms) | TTFT client p50 (ms) | wait p50 | queue p50 | prefill p50 | decode p50 | service p50 | wall p50 | residual p50 | self-check |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ring | 4 | 39460 | 74006.5 | 35174 | 16866.5 | 21796.5 | 2879 | 42936 | 76896.713 | 11.423 | ok |
| cp1 | 4 | 1570 | 1843.5 | 120 | 0.5 | 1188.5 | 679.5 | 2407 | 2986.475 | 6.025 | ok |
| adaptive | 4 | 934 | 959.5 | 77 | 0 | 934 | 531 | 1776 | 1834.485 | 5.454 | ok |

- 自检：三臂复算 `coordinator_ttft_ms` 的 count/p50/p99 与原 bench report `latency.ttft_ms` 一致（`--check-bench-report` 通过）；原报告数字未被覆盖。
- 读法修正：E2 报告的 TTFT（coordinator 口径）不含入队前等待；ring 臂因请求串行占满两域，r00001–r00003 在 coordinator 协作循环外等待（本次复算：最长入队前等待 36.1 s，coordinator TTFT 最长 61.0 s），客户端感知 TTFT 远大于 coordinator 口径。两口径并列，不相互替代。
- 逐请求明细见 `raw/timing/<arm>.md` 与 `raw/e2_timing_correction.md`。

## 4. 容量五要素账本、策略对比与准入误差（FR-1303）

### 4.1 五要素账本（reserve=1536 MiB，max_tokens=1；`kind=model_level`）

| host | model | weights MiB | raw MiB | raw_source | workspace MiB | kv_budget MiB | B/token | ledger ceiling | context limit | binding wall | effective max prompt | output growth 1→128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mac | qwen2-0.5b | 942.324 | 8192 | rule_mps_total_ram_over_2 | 1536 | 6656 | 12288 | 567977 | 131072 | model_context | 131072 | 1: 567977 / 2: 567976 / 16: 567962 / 128: 567850 |
| white | qwen2-0.5b | 942.324 | 22406 | measured_handshake | 1536 | 20870 | 12288 | 1780905 | 131072 | model_context | 131072 | 1: 1780905 / 2: 1780904 / 16: 1780890 / 128: 1780778 |
| white | qwen2-0.5b-1m | 942.324 | 21960 | measured_handshake | 1536 | 20424 | 12288 | 1742847 | 1048576 | model_context | 1048576 | 1: 1742847 / 2: 1742846 / 16: 1742832 / 128: 1742720 |
| white | qwen2.5-3b-instruct | 5886.008 | 17290 | measured_handshake | 1536 | 15754 | 36864 | 448112 | 32768 | model_context | 32768 | 1: 448112 / 2: 448111 / 16: 448097 / 128: 447985 |
| white | qwen2.5-7b-instruct | 14525.673 | 8823 | projected(measured_baseline_from:qwen2-0.5b) | 1536 | 7287 | 57344 | 133247 | 32768 | model_context | 32768 | 1: 133247 / 2: 133246 / 16: 133232 / 128: 133120 |
| pearl | qwen2-0.5b-1m | 942.324 | 14507 | measured_handshake | 1536 | 12971 | 12288 | 1106857 | 1048576 | model_context | 1048576 | 1: 1106857 / 2: 1106856 / 16: 1106842 / 128: 1106730 |
| pearl | qwen2.5-3b-instruct | 5886.008 | 9563 | projected(measured_baseline_from:qwen2-0.5b-1m) | 1536 | 8027 | 36864 | 228322 | 32768 | model_context | 32768 | 1: 228322 / 2: 228321 / 16: 228307 / 128: 228195 |
| pearl | qwen2.5-7b-instruct | 14525.673 | 924 | projected(measured_baseline_from:qwen2-0.5b-1m) | 1536 | 0 | 57344 | 0 | 32768 | ledger | 0 | 1: 0 / 2: 0 / 16: 0 / 128: 0 |
| laptop | qwen2-0.5b | 942.324 | 6325 | measured_handshake | 1536 | 4789 | 12288 | 408660 | 131072 | model_context | 131072 | 1: 408660 / 2: 408659 / 16: 408645 / 128: 408533 |
| laptop | qwen2-0.5b-1m | 942.324 | 6325 | projected(measured_baseline_from:qwen2-0.5b) | 1536 | 4789 | 12288 | 408660 | 1048576 | ledger | 408660 | 1: 408660 / 2: 408659 / 16: 408645 / 128: 408533 |

- 说明：`workspace_mib` 是配置常量 `--activation-reserve-mb`（不是实测峰值；实测峰值见 §5 探针内存采样）；`output growth` 表示不同 max_tokens 下的账本 prompt 上限（每多 1 token 输出占用 `bytes_per_token_all_layers`）。
- 绑定墙：`ledger` = 可用 KV 账本先耗尽；`model_context` = 模型 `max_position_embeddings` 先耗尽；`tie` = 相等。四模型几何与权重字节见 §1。

### 4.2 策略对比（单域 CP=1 / 均分 ring / 容量感知 ring / 安全拒绝）

| devices | model | context | beyond_model_context | single CP=1 verdicts | ring_even | ring_capacity_aware | safe_reject |
|---|---|---|---|---|---|---|---|
| mac | qwen2-0.5b | 512 | False | mac=accepted | n/a | n/a | False |
| mac | qwen2-0.5b | 4096 | False | mac=accepted | n/a | n/a | False |
| mac | qwen2-0.5b | 32768 | False | mac=accepted | n/a | n/a | False |
| mac | qwen2-0.5b | 131072 | False | mac=accepted | n/a | n/a | False |
| mac | qwen2-0.5b | 524288 | True | mac=accepted | n/a | n/a | False |
| mac | qwen2-0.5b | 1048576 | True | mac=rejected | n/a | n/a | True |
| white | qwen2-0.5b | 512 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b | 4096 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b | 32768 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b | 131072 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b | 524288 | True | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b | 1048576 | True | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b-1m | 512 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b-1m | 4096 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b-1m | 32768 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b-1m | 131072 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b-1m | 524288 | False | white=accepted | n/a | n/a | False |
| white | qwen2-0.5b-1m | 1048576 | False | white=accepted | n/a | n/a | False |
| white | qwen2.5-3b-instruct | 512 | False | white=accepted | n/a | n/a | False |
| white | qwen2.5-3b-instruct | 4096 | False | white=accepted | n/a | n/a | False |
| white | qwen2.5-3b-instruct | 32768 | False | white=accepted | n/a | n/a | False |
| white | qwen2.5-3b-instruct | 131072 | True | white=accepted | n/a | n/a | False |
| white | qwen2.5-3b-instruct | 524288 | True | white=rejected | n/a | n/a | True |
| white | qwen2.5-3b-instruct | 1048576 | True | white=rejected | n/a | n/a | True |
| white | qwen2.5-7b-instruct | 512 | False | white=accepted | n/a | n/a | False |
| white | qwen2.5-7b-instruct | 4096 | False | white=accepted | n/a | n/a | False |
| white | qwen2.5-7b-instruct | 32768 | False | white=accepted | n/a | n/a | False |
| white | qwen2.5-7b-instruct | 131072 | True | white=accepted | n/a | n/a | False |
| white | qwen2.5-7b-instruct | 524288 | True | white=rejected | n/a | n/a | True |
| white | qwen2.5-7b-instruct | 1048576 | True | white=rejected | n/a | n/a | True |
| laptop | qwen2-0.5b | 512 | False | laptop=accepted | n/a | n/a | False |
| laptop | qwen2-0.5b | 4096 | False | laptop=accepted | n/a | n/a | False |
| laptop | qwen2-0.5b | 32768 | False | laptop=accepted | n/a | n/a | False |
| laptop | qwen2-0.5b | 131072 | False | laptop=accepted | n/a | n/a | False |
| laptop | qwen2-0.5b | 524288 | True | laptop=rejected | n/a | n/a | True |
| laptop | qwen2-0.5b | 1048576 | True | laptop=rejected | n/a | n/a | True |
| laptop | qwen2-0.5b-1m | 512 | False | laptop=accepted | n/a | n/a | False |
| laptop | qwen2-0.5b-1m | 4096 | False | laptop=accepted | n/a | n/a | False |
| laptop | qwen2-0.5b-1m | 32768 | False | laptop=accepted | n/a | n/a | False |
| laptop | qwen2-0.5b-1m | 131072 | False | laptop=accepted | n/a | n/a | False |
| laptop | qwen2-0.5b-1m | 524288 | False | laptop=rejected | n/a | n/a | True |
| laptop | qwen2-0.5b-1m | 1048576 | False | laptop=rejected | n/a | n/a | True |
| mac+white | qwen2-0.5b | 512 | False | mac+white: accepted | accepted | accepted | False |
| mac+white | qwen2-0.5b | 4096 | False | mac+white: accepted | accepted | accepted | False |
| mac+white | qwen2-0.5b | 32768 | False | mac+white: accepted | accepted | accepted | False |
| mac+white | qwen2-0.5b | 131072 | False | mac+white: accepted | accepted | accepted | False |
| mac+white | qwen2-0.5b | 524288 | True | mac+white: accepted | accepted | accepted | False |
| mac+white | qwen2-0.5b | 1048576 | True | mac+white: accepted | accepted | accepted | False |
| mac+laptop | qwen2-0.5b | 512 | False | mac+laptop: accepted | accepted | accepted | False |
| mac+laptop | qwen2-0.5b | 4096 | False | mac+laptop: accepted | accepted | accepted | False |
| mac+laptop | qwen2-0.5b | 32768 | False | mac+laptop: accepted | accepted | accepted | False |
| mac+laptop | qwen2-0.5b | 131072 | False | mac+laptop: accepted | accepted | accepted | False |
| mac+laptop | qwen2-0.5b | 524288 | True | mac+laptop: accepted | accepted | accepted | False |
| mac+laptop | qwen2-0.5b | 1048576 | True | mac+laptop: rejected | rejected | rejected | True |
| white+laptop | qwen2-0.5b | 512 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b | 4096 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b | 32768 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b | 131072 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b | 524288 | True | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b | 1048576 | True | white+laptop: accepted | rejected | accepted | False |
| white+laptop | qwen2-0.5b-1m | 512 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b-1m | 4096 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b-1m | 32768 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b-1m | 131072 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b-1m | 524288 | False | white+laptop: accepted | accepted | accepted | False |
| white+laptop | qwen2-0.5b-1m | 1048576 | False | white+laptop: accepted | rejected | accepted | False |
| pearl | qwen2-0.5b-1m | 512 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2-0.5b-1m | 4096 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2-0.5b-1m | 32768 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2-0.5b-1m | 131072 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2-0.5b-1m | 524288 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2-0.5b-1m | 1048576 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2.5-3b-instruct | 512 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2.5-3b-instruct | 4096 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2.5-3b-instruct | 32768 | False | pearl=accepted | n/a | n/a | False |
| pearl | qwen2.5-3b-instruct | 131072 | True | pearl=accepted | n/a | n/a | False |
| pearl | qwen2.5-3b-instruct | 524288 | True | pearl=rejected | n/a | n/a | True |
| pearl | qwen2.5-3b-instruct | 1048576 | True | pearl=rejected | n/a | n/a | True |
| pearl | qwen2.5-7b-instruct | 512 | False | pearl=rejected | n/a | n/a | True |
| pearl | qwen2.5-7b-instruct | 4096 | False | pearl=rejected | n/a | n/a | True |
| pearl | qwen2.5-7b-instruct | 32768 | False | pearl=rejected | n/a | n/a | True |
| pearl | qwen2.5-7b-instruct | 131072 | True | pearl=rejected | n/a | n/a | True |
| pearl | qwen2.5-7b-instruct | 524288 | True | pearl=rejected | n/a | n/a | True |
| pearl | qwen2.5-7b-instruct | 1048576 | True | pearl=rejected | n/a | n/a | True |
| white+pearl | qwen2-0.5b-1m | 512 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2-0.5b-1m | 4096 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2-0.5b-1m | 32768 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2-0.5b-1m | 131072 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2-0.5b-1m | 524288 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2-0.5b-1m | 1048576 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2.5-3b-instruct | 512 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2.5-3b-instruct | 4096 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2.5-3b-instruct | 32768 | False | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2.5-3b-instruct | 131072 | True | white+pearl: accepted | accepted | accepted | False |
| white+pearl | qwen2.5-3b-instruct | 524288 | True | white+pearl: rejected | rejected | accepted | False |
| white+pearl | qwen2.5-3b-instruct | 1048576 | True | white+pearl: rejected | rejected | rejected | True |
| white+pearl | qwen2.5-7b-instruct | 512 | False | white+pearl: accepted | rejected | rejected | False |
| white+pearl | qwen2.5-7b-instruct | 4096 | False | white+pearl: accepted | rejected | rejected | False |
| white+pearl | qwen2.5-7b-instruct | 32768 | False | white+pearl: accepted | rejected | rejected | False |
| white+pearl | qwen2.5-7b-instruct | 131072 | True | white+pearl: accepted | rejected | rejected | False |
| white+pearl | qwen2.5-7b-instruct | 524288 | True | white+pearl: rejected | rejected | rejected | True |
| white+pearl | qwen2.5-7b-instruct | 1048576 | True | white+pearl: rejected | rejected | rejected | True |
| pearl+laptop | qwen2-0.5b-1m | 512 | False | pearl+laptop: accepted | accepted | accepted | False |
| pearl+laptop | qwen2-0.5b-1m | 4096 | False | pearl+laptop: accepted | accepted | accepted | False |
| pearl+laptop | qwen2-0.5b-1m | 32768 | False | pearl+laptop: accepted | accepted | accepted | False |
| pearl+laptop | qwen2-0.5b-1m | 131072 | False | pearl+laptop: accepted | accepted | accepted | False |
| pearl+laptop | qwen2-0.5b-1m | 524288 | False | pearl+laptop: accepted | accepted | accepted | False |
| pearl+laptop | qwen2-0.5b-1m | 1048576 | False | pearl+laptop: accepted | rejected | accepted | False |

- 超过 `context_limit` 的档位标 `beyond_model_context=true`：属于模型级限制，多域不能解决（应由策略安全拒绝；本次 P2 32769 实测仍触发 worker panic，见 §5.2 与 §6）。
- 单域集合只列 CP=1；两域集合复用 `capacity.py` 同构模型（均分与容量感知切分、冻结解码分配）。
- 派生观察（上下文内物理容量正窗口）：所有设备组合中，`beyond_model_context=false` 且所有单域 CP=1 拒绝、`ring_even`/`ring_capacity_aware` 至少一者接受的档位计数 = **0**。
- 账本上限低于模型上下文的单域记录：pearl/qwen2.5-7b-instruct（ledger ceiling 0 < ctx 32768，binding=ledger）；laptop/qwen2-0.5b-1m（ledger ceiling 408660 < ctx 1048576，binding=ledger）。其中 laptop 0.5B-1M 单域 ledger 先耗尽，但 white/pearl 单域 CP=1 已覆盖完整 1M 上下文；pearl 7B 账本为 0，但 white 单域 CP=1 覆盖 32k 上下文；当前库存（设备×模型×共享模型）在模型上下文内没有 ① 物理容量正窗口，E3/当前账本 Mac+laptop 两域窗口（567,977–976,638 tokens，E3 历史至 991,998）全部超出 Qwen2-0.5B 的 131,072 上下文，属模型级结论。

### 4.3 准入预测误差（真实 coordinator 日志核对）

- 汇总：checked=41，mismatches=0，skipped=0，unparsed=0，prediction_error_rate=0。

| check | log | checked | mismatches | skipped | unparsed | status | note |
|---|---|---|---|---|---|---|---|
| 004-cp1 | reports/004-cp1-smoke/raw/cp1_coordinator.log | 4 | 0 | 0 | 0 | ok | 004 CP=1 smoke (reserve 6000); includes one oversized rejection |
| 005-cp1 | reports/005-e2-dispatch-comparison/raw/cp1_coordinator.log | 5 | 0 | 0 | 0 | ok | E2 cp1 arm dynamic handshake |
| 005-ring | reports/005-e2-dispatch-comparison/raw/ring_coordinator.log | 5 | 0 | 0 | 0 | ok | E2 ring arm dynamic handshake |
| 005-adaptive | reports/005-e2-dispatch-comparison/raw/adaptive_coordinator.log | 5 | 0 | 0 | 0 | ok | E2 adaptive arm dynamic handshake |
| 008-probe | reports/008-e3-capacity-scan/raw/probe_coordinator.log | 8 | 0 | 0 | 0 | ok | E3 physical probe (Mac MPS + laptop CUDA, Qwen2-0.5B) |
| 013-p1_white_0.5b1m | reports/013-capacity-calibration/raw/probe/p1_white_0.5b1m/coordinator.log | 5 | 0 | 0 | 0 | ok | 013 probe: hosts=['white'] model=qwen2-0.5b-1m mode=cp1 |
| 013-p2_white_3b | reports/013-capacity-calibration/raw/probe/p2_white_3b/coordinator.log | 3 | 0 | 0 | 0 | ok | 013 probe: hosts=['white'] model=qwen2.5-3b-instruct mode=cp1 |
| 013-p3_cp1_white_pearl_0.5b1m | reports/013-capacity-calibration/raw/probe/p3_cp1_white_pearl_0.5b1m/coordinator.log | 3 | 0 | 0 | 0 | ok | 013 probe: hosts=['white', 'pearl'] model=qwen2-0.5b-1m mode=cp1 |
| 013-p3_ring_white_pearl_0.5b1m | reports/013-capacity-calibration/raw/probe/p3_ring_white_pearl_0.5b1m/coordinator.log | 3 | 0 | 0 | 0 | ok | 013 probe: hosts=['white', 'pearl'] model=qwen2-0.5b-1m mode=ring |

- 预测误差 = mismatches / checked；缺失日志标 skipped（不伪造）。新探针日志核对结果按实际 `GET /workers` 动态 raw 与模型几何计算。

## 5. 真机探针与三类样例（FR-1304，E8 首批）

### 5.1 探针配置 `p1_white_0.5b1m`（completed）

- hosts=['white']，mode=cp1，model=qwen2-0.5b-1m，reserve=1536 MiB，lengths=[512, 4096, 32768]，repeat=[512]，expected_failure=[]，status=completed

| seq | length | kind | status | HTTP | finish | usage prompt/comp | wall ms | prefill ms | decode ms | service ms | TTFT coord ms | admission | worker_panic | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 512 | ladder | ok | 200 | length | 512/2 | 539.341 | 252 | 15 | 268 | 253 | accepted | no |  |
| 2 | 512 | repeat | ok | 200 | length | 512/2 | 458.049 | 87 | 13 | 101 | 88 | accepted | no |  |
| 3 | 4096 | ladder | ok | 200 | length | 4096/2 | 1040.627 | 679 | 17 | 699 | 682 | accepted | no |  |
| 4 | 32768 | ladder | ok | 200 | length | 32768/2 | 10482.962 | 9499 | 51 | 9576 | 9525 | accepted | no |  |

- 确定性复跑：seq 2 repeat_of 1 matches_first=True。

- 内存采样（white，间隔约 0.3s，样本 81）：baseline=245 MiB，peak=6065 MiB，end=245 MiB，peak−baseline=5820 MiB。
- 释放检查（cleanup_confirmed=True）：metrics_after active/queued=0/0（idle_after=True）；workers before/after caps=[21960]/[21960]（restored=True）；stop 后显存相对服务前=white=0 MiB；残留进程=white=none。

### 5.2 探针配置 `p2_white_3b`（completed）

- hosts=['white']，mode=cp1，model=qwen2.5-3b-instruct，reserve=1536 MiB，lengths=[512, 32769]，repeat=[]，expected_failure=[32769]，status=completed

| seq | length | kind | status | HTTP | finish | usage prompt/comp | wall ms | prefill ms | decode ms | service ms | TTFT coord ms | admission | worker_panic | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 512 | ladder | ok | 200 | length | 512/2 | 522.121 | 294 | 26 | 321 | 295 | accepted | no |  |
| 2 | 32769 | expected_failure | failure | 200 | error | 0/0 | 720.358 | n/a | n/a | n/a | n/a | accepted | yes | finish_reason=error: [error: recv StandalonePrefillDone failed: read_frame_quic length failed: connection lost] |

- 内存采样（white，间隔约 0.3s，样本 54）：baseline=245 MiB，peak=7331 MiB，end=245 MiB，peak−baseline=7086 MiB。
- 释放检查（cleanup_confirmed=True）：metrics_after active/queued=0/0（idle_after=True）；workers before/after caps=[17290]/[17290]（restored=True）；stop 后显存相对服务前=white=0 MiB；残留进程=white=none。
- worker 日志检查（worker0.log）：panic_detected=True，prompt_too_long=True；摘录：thread '<unnamed>' (3979387) panicked at src/distributed/worker.rs:273:27: / runtime failed: "standalone prefill failed: prefill forward failed: Generation error: position id 32768 exceeds max_position_embeddings 32768; prompt too long"
- 注：失败请求（length=32769）触发 worker panic，由 coordinator 返回错误；客户端可见错误且 KV 释放，但并非进程级安全拒绝（见 §5.5 与诚实边界）。

### 5.3 探针配置 `p3_cp1_white_pearl_0.5b1m`（completed）

- hosts=['white', 'pearl']，mode=cp1，model=qwen2-0.5b-1m，reserve=1536 MiB，lengths=[512, 4096]，repeat=[]，expected_failure=[]，status=completed

| seq | length | kind | status | HTTP | finish | usage prompt/comp | wall ms | prefill ms | decode ms | service ms | TTFT coord ms | admission | worker_panic | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 512 | ladder | ok | 200 | length | 512/2 | 466.115 | 248 | 15 | 263 | 248 | accepted | no |  |
| 2 | 4096 | ladder | ok | 200 | length | 4096/2 | 1170.37 | 683 | 17 | 704 | 687 | accepted | no |  |

- 内存采样（pearl，间隔约 0.3s，样本 68）：baseline=88 MiB，peak=1622 MiB，end=88 MiB，peak−baseline=1534 MiB。
- 内存采样（white，间隔约 0.3s，样本 86）：baseline=245 MiB，peak=6117 MiB，end=245 MiB，peak−baseline=5872 MiB。
- 释放检查（cleanup_confirmed=True）：metrics_after active/queued=0/0（idle_after=True）；workers before/after caps=[22020, 14681]/[22020, 14681]（restored=True）；stop 后显存相对服务前=pearl=0 MiB, white=0 MiB；残留进程=pearl=none, white=none。

### 5.4 探针配置 `p3_ring_white_pearl_0.5b1m`（completed）

- hosts=['white', 'pearl']，mode=ring，model=qwen2-0.5b-1m，reserve=1536 MiB，lengths=[512, 4096]，repeat=[]，expected_failure=[]，status=completed

| seq | length | kind | status | HTTP | finish | usage prompt/comp | wall ms | prefill ms | decode ms | service ms | TTFT coord ms | admission | worker_panic | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 512 | ladder | ok | 200 | length | 512/2 | 5506.154 | 5107 | 170 | 5277 | 5107 | accepted | no |  |
| 2 | 4096 | ladder | ok | 200 | length | 4096/2 | 28889.643 | 28314 | 190 | 28508 | 28318 | accepted | no |  |

- 内存采样（pearl，间隔约 0.3s，样本 153）：baseline=88 MiB，peak=4017 MiB，end=88 MiB，peak−baseline=3929 MiB。
- 内存采样（white，间隔约 0.3s，样本 190）：baseline=245 MiB，peak=4061 MiB，end=245 MiB，peak−baseline=3816 MiB。
- 释放检查（cleanup_confirmed=True）：metrics_after active/queued=0/0（idle_after=True）；workers before/after caps=[22054, 14507]/[22054, 14507]（restored=True）；stop 后显存相对服务前=pearl=0 MiB, white=0 MiB；残留进程=pearl=none, white=none。

### 5.5 三类可复查样例归类

| class | cause | kind | evidence | conclusion |
|---|---|---|---|---|
| 2 | 单域与两域账本都可容纳（账本上限远大于模型上下文） | measured | probe:p1_white_0.5b1m (len 512 prefill=252 ms wall=539.341 ms; len 4096 prefill=679 ms wall=1040.627 ms; len 32768 prefill=9499 ms wall=10482.962 ms) | white 单域 0.5B-1M 在 512,4096,32768 全部 HTTP 200、usage 匹配、finish_reason 合法；单域已足够，无需合作 |
| 2 | 单域可容纳（3B 512） | measured | probe:p2_white_3b len=512 prefill=294 ms service=321 ms | 3B 512 token 单域成功，与账本预测一致 |
| 1 | 模型长度限制（prompt 32769 > max_position_embeddings 32768；容量准入 accepted，但 worker panic） | measured | probe:p2_white_3b len=32769 http=200 finish=error error=finish_reason=error: [error: recv StandalonePrefillDone failed: read_frame_quic length failed: connection lost] admission=accepted worker_panic=True；worker_log prompt_too_long=True；release cleanup_confirmed=True residual={'white': 0}；metrics failed_requests=0 | 客户端收到错误且请求后 KV 释放/无残留（cleanup_confirmed=True），但 worker 在 `src/distributed/worker.rs:273` panic（非进程级安全拒绝），metrics failed_requests=0；多域协作不能解决模型长度限制，进程级安全拒绝需后续 Rust 规格 |
| 3 | 合作无收益/负收益（ring 服务时间 5277.0 ms ≥ cp1 263.0 ms） | measured | probe:p3_cp1 vs p3_ring len=512 (service 263 vs 5277 ms, prefill 248 vs 5107 ms) | 两臂均成功；单域 cp1 更快，合作不划算（应独立/回退单域） |
| 3 | 合作无收益/负收益（ring 服务时间 28508.0 ms ≥ cp1 704.0 ms） | measured | probe:p3_cp1 vs p3_ring len=4096 (service 704 vs 28508 ms, prefill 683 vs 28314 ms) | 两臂均成功；单域 cp1 更快，合作不划算（应独立/回退单域） |
| 3 | 合作无收益/负收益（E2：两域 ring vs cp1） | existing_measured | reports/005-e2-dispatch-comparison/summary.md：goodput ring 0.020 / cp1 0.555 / adaptive 0.875 req/s；TTFT p50 39460/1570/934 ms | 全部请求单域可容纳时，静态 ring 将串行且通信主导，劣于 cp1；独立单域/回退是正确决策 |
| 3 | 单域已足够（E5：white 4090 单域） | existing_measured | reports/009-e5-homogeneous-baseline/summary.md：goodput 1.9259/s，TTFT p50 24.50 ms，峰值有效容量 20870 MiB | 强单域可满足时无需多域合作；多域只在单域不可行或并行收益超过通信代价时考虑 |
| 1 | 物理容量不足（模型级：单域 CP=1 上限 < 两域容量感知上限） | model_level | reports/008-e3-capacity-scan/summary.md（E3 历史 raw [8192,6587]，ceiling 567,977/848,041/991,998）与当前 raw/capacity_ledger.json 复算（raw [8192, 6325]，CP=1 max=567977 / ring_even=817321 / ring_capacity_aware=976638 tokens） | 单域账本拒绝而两域容量感知接受的长度区间存在（当前复算 568k–976638），但全部超过 Qwen2-0.5B 模型上下文 131,072（beyond_model_context=true）；当前库存上下文内无此类正窗口（见 §4.2 派生观察），属模型级结论，不能作为 ① 物理容量真机正样例 |
| 1 | 物理容量不足（当前设备×模型库存：上下文内无单域拒绝→多域接受正窗口） | model_level | raw/capacity_ledger.json strategy_comparison：within_ctx_positive_windows=0；账本低于 ctx：pearl/qwen2.5-7b-instruct（ledger ceiling 0 < ctx 32768，binding=ledger）; laptop/qwen2-0.5b-1m（ledger ceiling 408660 < ctx 1048576，binding=ledger） | laptop 0.5B-1M 单域 ledger ceiling 408660 < ctx 1048576，但 white/pearl 单域 CP=1 覆盖完整 1M 上下文；pearl 7B 单域 ledger ceiling 0（binding=ledger），但 white 单域 CP=1 覆盖 32k 上下文；需新增受限显存设备或模型共享组合才能构造 ① 物理容量实测正样例 |
| 1 | 暂时繁忙 / 配置限额 | blocked | 013 未构造：E2 实测 busy 表现为排队（最长入队前等待 36.1 s，coordinator TTFT 最长 61.0 s）而非拒绝；提高 reserve 的人为缩减预算仅属 mechanism_validation，本次未执行 | 优先级/等待/回退策略留待 016；不在 013 伪造真机样例 |

- 三类定义：① 单域不能→多域能（并区分原因：物理容量不足/配置限额/模型长度限制/暂时繁忙）；② 都能→比较时延/吞吐/占用（允许无收益）；③ 合作得不偿失→独立/等待/回退/拒绝。
- 本批真机样例仅覆盖 ② 与 ③ 的实测（white 单域、white+pearl 两域），① 中物理容量不足为模型级（当前库存上下文内无正窗口）、模型长度限制为实测（P2 32769：客户端错误+KV 释放但 worker panic，非进程级安全拒绝），配置限额与暂时繁忙未构造真机样例，列入诚实边界。

## 6. 结论摘要与诚实边界

- 画像：4 台可达设备（Mac MPS / white 4090 CUDA / pearl RX 9060 XT ROCm / laptop 4060 CUDA）与 6 对链路（RTT + ssh-pipe 双向，ssh 不通方向记 error）落盘 `raw/device_profile.json`、`raw/link_profile.json`。
- 计时：E2 三臂复算通过原 bench report 自检；`coordinator_ttft_ms` 与 `client_perceived_ttft_ms` 两口径并列，后者把入队前等待计入客户端体验（最长入队前等待 36.1 s，coordinator TTFT 最长 61.0 s）；原报告数字未被覆盖。
- 账本：10 条设备×模型五要素齐全（reserve=1536 MiB、max_tokens=1）：white 0.5B-1M raw 21960 MiB（binding=model_context，ceiling 1742847 / ctx 1048576）；white 3B raw 17290（ceiling 448112 / ctx 32768，binding=model_context）；laptop 0.5B raw 6325（ceiling 408660 / ctx 131072）；laptop 0.5B-1M raw 6325（ceiling 408660 / ctx 1048576，binding=ledger，effective 408660）；Mac MPS raw 8192（RAM/2）。当前库存上下文内单域全拒→多域接受的物理容量正窗口数 = 0；账本低于上下文仅 pearl/qwen2.5-7b-instruct（ledger ceiling 0 < ctx 32768，binding=ledger）；laptop/qwen2-0.5b-1m（ledger ceiling 408660 < ctx 1048576，binding=ledger）。
- 准入预测误差：来自 004/005/008 与本次探针真实 coordinator 日志，total checked=41 / mismatches=0 / skipped=0 / error_rate=0（mismatches 必须为 0，否则脚本非零退出）；P2 32769 在准入处记为 accepted，失败发生在 worker 模型位置检查，预测误差不覆盖模型长度拒绝策略。
- 探针：P1 white 单域 0.5B-1M ladder、P2 white 单域 3B 512+32769、P3 white+pearl 两域 0.5B-1M cp1 vs ring 按实际执行结果记录（失败/超时/blocked 如实保留）；每档含 HTTP/finish_reason/usage/trace 阶段/峰值显存/释放检查/确定性复跑。P2 32769 实测客户端收到错误、请求后 KV 释放/cleanup_confirmed 且显存恢复，但 worker 在 `worker.rs:273` panic（非进程级安全拒绝，metrics failed_requests=0）。

### 诚实边界

1. **零 Rust 改动**：013 只新增 Python 脚本/模块与规格文档；行为与协议未变。
2. **不上 bench 套件/数据集**：RULER、LongBench v2、InfiniteBench、NIAH、ShareGPT/Azure trace 等仅在规格与后续材料清单中列出需求，本批未安装/运行；结论限定于协议正确性、容量账本与模型级/实测时延，不声称语义质量。
3. **模型级 ≠ 实测**：账本 ceiling、两域容量感知/均分上限是模型级（`kind=model_level`）；探针只验证到 P1/P2/P3 的档位（512/4096/32768/32769），未在 60 万/100 万 token 上做物理实测（环注意力 O(T²) 计算与 2048 chunk 的物理可达墙）。
4. **物理容量不足样例**：本批无单域物理容量拒绝的真机样例；当前设备×模型库存上下文内无单域拒绝→多域接受正窗口（§4.2 派生观察），E3 两域窗口超出 Qwen2-0.5B 上下文，仅作 `model_level` 证据。
5. **配置限额/暂时繁忙**：未构造人为缩减预算（reserve 调大）的机制验证样例；E2 busy 表现为排队等待（最长入队前等待 36.1 s，coordinator TTFT 最长 61.0 s）而非拒绝。
6. **峰值显存**：来自远端 0.3 s 间隔采样（`mem_samples_*.txt`），短时尖峰可能漏采；报告记录样本数与基线/峰值/结束值，不当作精确峰值。
7. **投影 raw**：未实测握手的模型（如 laptop 0.5B-1M、pearl 3B/7B）标 `projected(...)`，overhead 取同设备已实测模型的差值或采集时 idle used；不伪造实测。
8. **链路方法**：带宽用 ssh-pipe（含建连开销，下界），与 E4 的 ring 有效带宽（145.438 kB/s）不同方法，不混比；RTT 为 3 次 ping。
9. **3B 32769 实测行为（重要）**：模型长度限制下客户端收到错误、请求后 KV 释放且 cleanup_confirmed=true、显存恢复；但 worker 在 `src/distributed/worker.rs:273` panic（主线程 `:279` 再次 panic），并非进程级安全拒绝；`metrics_after.failed_requests=0`（未计为 failed）。多域不改变 max_position_embeddings；进程级安全拒绝需后续 Rust 规格修复。
10. **准入日志边界**：P2 32769 在 coordinator 准入处记为 accepted（容量账本内），失败发生在 worker 模型位置检查；因此预测误差 0 仅说明容量准入公式与真实日志一致，不覆盖模型长度限制的拒绝策略与 failed 指标口径。

