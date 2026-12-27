# 013 capacity-calibration — 技术方案

## 0. 总体思路

在 `experiments/bench` 新增纯 Python 3.9 stdlib 模块 `calibration.py` 和脚本 `scripts/run_013_capacity_calibration.sh`，用现成 raw（E2/E3）与可达 4 台设备（Mac MPS / white 4090 / pearl 9060 XT / laptop 4060）先产出可复算的画像、计时、账本与探针证据；零 Rust 改动。

数据流：

```
ssh/local 采集 ──► raw/profile/*.txt|json ──► calibration.py profile ──► raw/device_profile.json + link_profile.json
E2 raw (005)   ─────────────────────────────► calibration.py timing ──► raw/e2_timing_correction.{json,md}
device_profile + 004/005/008 raw 日志 ─────► calibration.py ledger ──► raw/capacity_ledger.{json,md}
white (pearl) 探针 ────────────────────────► raw/probe_*.json + 日志 ─┐
                                                                    ├─► analyze ──► reports/013-capacity-calibration/summary.md
全部 raw ───────────────────────────────────────────────────────────┘
```

## 1. 模块与改动点

| 文件 | 改动 |
|---|---|
| `experiments/bench/calibration.py` | 新增：模型注册表/几何、设备画像解析、链路画像解析、计时修正、五要素账本、策略对比、准入误差汇总、Markdown 渲染 |
| `experiments/bench/cli.py` | 新增子命令 `calibration-profile` / `timing-correct` / `capacity-ledger` |
| `experiments/bench/tests/test_calibration.py` | 新增单测（夹具手算 + fail-closed） |
| `scripts/run_013_capacity_calibration.sh` | 新增：`PHASE=profile|timing|ledger|probe|analyze|all`、`SKIP_PROBE=1` |
| `docs/specs/013-capacity-calibration/*` + `docs/specs/README.md` | 规格与索引 |
| `docs/METRICS.md` §14 | 新增 013 口径（客户端感知 TTFT、五要素、画像/账本 schema；接在 §13 之后） |
| `reports/013-capacity-calibration/{summary.md,cmd.txt}` | 报告与复跑配方（raw/ 不入库） |

不改 `rust/`、不动 `docs/specs/000–012` 结论（只追加 013 引用注记）。

## 2. FR-1301 画像

- 原始采集由脚本 `PHASE=profile` 执行（ssh BatchMode + 本地命令），落 `raw/profile/`：
  - 设备：`nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits`（CUDA）；`rocm-smi --showmeminfo vram --csv`（ROCm，解析 total/used）；`sysctl -n hw.memsize hw.ncpu machdep.cpu.brand_string`（macOS）/ `nproc` + `free -b` 或 `/proc/meminfo`（Linux）；模型目录 `config.json` 关键字段与权重文件字节和。
  - 链路：RTT 用 `ping -c 5 -i 0.2`（Linux `-W 1`；macOS `-W 1000` 可用则用，否则默认超时）解析 min/avg/max；带宽优先 `iperf3`（white↔pearl，3 s），无 iperf3 的对用 `ssh-pipe`（`dd if=/dev/zero bs=1048576 count=4 | ssh host "cat > /dev/null"`，测 3 次取中位或如实记录超时）；记录方向、方法、字节/时长。
- `calibration.py`：
  - `MODEL_REGISTRY`（见 spec FR-1301）；`model_geometry(name)` 返回验证后的几何（`head_dim` 缺省时由 `hidden_size // heads` 派生）。
  - `parse_ping(text)` → `{transmitted, received, loss_pct, min_ms, avg_ms, max_ms}`；`parse_iperf3_json(text)` → `{bits_per_second, bytes, seconds, method:"iperf3"}`；`parse_ssh_pipe(seconds, bytes)` → `{bytes, seconds, mb_per_s, method:"ssh-pipe"}`。
  - `build_device_profile(raw_entries)` 校验必填字段（host/backend/device/memory），按 backend 规则给出 `raw_capacity_rule`（`cuda_free_vram` / `rocm_free_vram` / `mps_total_ram_over_2`），计算每设备可用模型的 `bptpl / bytes_per_token_all_layers / weights_fit`。
  - 写 `raw/device_profile.json`、`raw/link_profile.json`（schema 版本号 + captured_at + 来源命令）。

## 3. FR-1302 计时修正

- `correct_timing(trace_requests, coord_trace, responses)`：
  - 输入约定：trace 列表含 `request_id, arrival_ms`；coord trace 含 `request_id, enqueued_elapsed_ms, group_formed_elapsed_ms, prefill_accepted_elapsed_ms, completed_elapsed_ms`；responses 含 `trace_request_id, coord_request_id, send_at_ms, arrival_ms, wall_ms, http_code, finish_reason, usage`。
  - 用 responses 的 `coord_request_id ↔ trace_request_id` 匹配（与 `runtime.py` 一致），只用两边都存在的请求；`offset = min(trace arrival_ms) − min(matched enqueued_elapsed_ms)`；缺少匹配的请求计入 `excluded`，不伪造。
  - 逐请求字段见 spec FR-1302；`client_perceived_total_ms = pre_enqueue_wait_ms + coordinator_service_ms`；`residual_ms = wall_ms − client_perceived_total_ms`。
  - 聚合 `summarize_timing`：`count / matched / excluded` + 每字段 `p50 / p99 / max`（沿用 `metrics.percentile` 语义，保证与 E2 报告可比）。
- CLI `timing-correct --trace <e2_trace.jsonl> --coord-trace <arm_trace.jsonl> --responses <arm_drive/responses.jsonl> --out-json --out-md`；脚本对三臂循环调用并合并 `raw/e2_timing_correction.json`。
- 自检：对 E2 ring/cp1/adaptive 的 `coordinator_ttft_ms` 复算必须等于原 bench report 的 TTFT（p50 及逐请求值），以此为对齐校验；不一致则 fail-closed 退出。

## 4. FR-1303 五要素账本与策略/准入误差

- `device_profile.json` 提供每设备每模型的实测/投影 raw：
  - 已实测握手 raw（E5 white 0.5B 22406 MiB；E2 Mac 8192、laptop 0.5B 6505 MiB；本次探针 white 0.5B-1M / 3B 等）直接使用（`raw_source="measured_handshake"`）；
  - 未实测的标 `raw_source="projected"`，投影公式：CUDA/ROCm `total_vram_mib − weights_mib − measured_overhead_mib`（overhead 取同设备已实测模型的差值，如 white 约 1216 MiB、laptop 约 741 MiB；无同设备样本则 `n/a` 不猜）；MPS 恒为 `total_ram_mib / 2`（与 `capacity.rs` 一致，不扣权重）。
- `build_capacity_ledger(device_profile, reserve_mb=1536, max_tokens=1)`：
  - 每行：`weights_mib`、`raw_capacity_mib`、`raw_source`、`workspace_mib`、`kv_budget_mib`、`bytes_per_token_all_layers`、`ledger_prompt_ceiling_tokens`、`output_growth`（max_tokens 1/2/16/128）、`model_context_limit`、`binding_wall`、`effective_max_prompt_tokens`、`weights_fit`、`kind="model_level"`。
  - `strategy_comparison`：对每个设备组（单域每台；两域：white+pearl、Mac+laptop）调用 `capacity.capacity_scan(raw_caps_for_model, reserve_mb, geometry, contexts, max_tokens, context_limit=model.max_pos)`，得到 `cp1` / `ring_even` / `ring_capacity_aware` 的 verdict 与 ceiling；`safe_reject` 判定 = 三者全 rejected。超过 context_limit 的标 `beyond_model_context`。
  - 输出 `raw/capacity_ledger.json` + `.md`。
- `admission_errors`：由脚本收集
  - 004 (`reports/004-cp1-smoke/raw/cp1_coordinator.log`, reserve 6000, raw 8192, Qwen2-0.5B 几何)；
  - 005 (`reports/005-e2-dispatch-comparison/raw/{ring,cp1,adaptive}_coordinator.log`, reserve 1536, 各臂 `raw/<arm>_workers_before.json` 动态 raw, Qwen2-0.5B)；
  - 008 (`reports/008-e3-capacity-scan/raw/probe_coordinator.log`, reserve 1536, 动态 raw, Qwen2-0.5B)；
  - 以及本次 probe 日志（按实际几何/reserve/raw）。
  逐个调用 `capacity.check_admission_log`，汇总 `checked / mismatches / skipped` → 预测误差 `mismatches/checked`。
- CLI `capacity-ledger --device-profile <json> --reserve-mb 1536 --out-json --out-md [--contexts ...]`。

## 5. FR-1304 真机探针（E8 首批）

- 脚本 `PHASE=probe`（默认 `RUN_PROBE=all`：white P1/P2 + white+pearl P3；`RUN_PROBE=white` 只跑 P1/P2；不改 Rust）：
  - **P1 white 单域 0.5B-1M**：同机 coordinator+worker（端口 30010–30012 / 18193，`--num-domains 1 --dispatch-mode cp1 --activation-reserve-mb 1536 --trace-jsonl ...`）。`gen_prompt` 本地生成 prompt 后 scp 到 white `/tmp/hcp013_probe/`。探针客户端（Python 内嵌或 `calibration.py` 内）顺序发 `POST /v1/completions`（`max_tokens=1`、`stream=false`），记录耗时/响应/usage/trace 行/准入日志行；远端后台采样 `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`（每 ~0.3 s，记录样本数/峰值/基线/结束）；每档前后 `GET /workers`、结束后 `GET /metrics`；服务停止后采样残留显存与进程。
    - 槽位：512 请求重复一次验证输出确定性；超时 300/600/900/180 s（512/4096/32768/32769，可 env 覆盖）；失败即停并记录。
  - **P2 white 单域 3B**：`512` 成功 + `32769`（> max_position_embeddings=32768）期望失败，记录 HTTP/错误文本（`prompt too long`）与释放指标；标记为「模型长度限制 → 安全拒绝」样例。
  - **P3 两域对照（条件执行）**：若 pearl 升级到同版本二进制且 /health 就绪，white coordinator + white worker0 + pearl worker1（`--num-domains 2`）对 `Qwen2-0.5B-1M` 在 `512 / 4096` 各跑一次 `ring` 与 `cp1`（同 reserve），记录 setup 耗时、prefill/decode ms、输出正确性；如 pearl 不可用则如实记 `blocked` 并引用 E2/E3 既有证据作为第 2/3 类样例。可选用提高 reserve 制造「单域账本失败、两域成功」的机制验证样例（必须标 `mechanism_validation_only`）。
- 所有探针原始响应、日志、trace、内存采样存 `raw/probe/<name>/`，汇总 `raw/probe_results.json`（schema `hcp-013-probe-v0`：配置 + 行 + 释放 + 内存 + 样例归类）。
- 清理：脚本 `trap` 停本地/远端进程，端口不残留。

## 6. FR-1305 报告与验证

- `PHASE=analyze`：读 raw → 生成 `reports/013-capacity-calibration/summary.md`（6 节）+ `cmd.txt`。
- 单测：`python3 -m unittest discover -s experiments/bench/tests -p 'test_calibration.py'`；全量回归 `python3 -m unittest discover -s experiments/bench/tests`（166 基线不回归）。
- 脚本 `bash -n scripts/run_013_capacity_calibration.sh`；`PHASE=timing`、`PHASE=ledger` 离线 exit 0；`PHASE=profile` 在 4 台设备可达时 exit 0（单台失败记录 blocked 不崩）；`PHASE=probe` 按实际结果 exit 0 或记录 blocked。

## 7. 风险与回退

- **pearl 重建耗时/失败**：后台尝试 `git merge --ff-only origin/main` + `cargo build --release --features tch-backend`；失败或超时则 P3 记 blocked，不阻塞 P1/P2 与离线部分。
- **32k 探针耗时**：4090 上预计远快于 MPS 的 359s；先跑 512/4096 按耗时决定是否执行 32768；超时如实记录并停止。
- **3B 加载/失败耗时**：单次 launch 超时 300s；失败不重试。
- **模型级 vs 实测混淆**：所有表带 `kind` 列；投影 raw 带 `raw_source="projected"` 与 overhead 来源。
- **时钟残差**：`residual_ms` 仅信息项，不纳入 TTFT；若残差为负或异常大，报告里说明来自 driver 非流式与时钟对齐。
