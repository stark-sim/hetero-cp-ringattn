# 013 capacity-calibration — 设备/链路画像、端到端计时修正、容量五要素账本与三类样例（E8 首批）

状态：closed（2026-12-27 首批完成；S13-4 记 `[~]`：① 物理容量正样例缺真机配置、配置限额/暂时繁忙未构造、P2 32769 实测为 worker panic 而非进程级安全拒绝，详见 `tasks.md` 与报告诚实边界）
来源：`docs/thesis/plan.md` 第一阶段 013 行 / E8 行 /「013 要寻找三类可复查的样例」；`docs/thesis/blueprint.md` 第一、二章缺口清单；既有 004/005/008/009 规格与 E2/E3/E5 raw；`docs/CAPACITY_MODEL.md`；`docs/METRICS.md` §10。

## 1. 问题

- plan.md 要求 013 完成：校准设备与链路画像；修正端到端计时（区分客户端体验、排队、服务时间）；区分权重、常驻 KV、瞬态工作区、输出增长、模型上下文限制；比较单域、均分、容量感知切分与安全拒绝；交付真机容量边界图、成功与失败案例、准入预测误差，并寻找三类可复查样例。
- 现有证据缺口：
  1. **计时**：E2 报告 TTFT = coordinator 入队 → 首 token，入队前等待（如 ring r00001 trace `arrival_ms=1052`，入队约 37.1 s，等待约 36 s）不计入 TTFT；client wall 仅作旁证。缺一个统一复算把「客户端感知 TTFT、入队前等待、分组排队、prefill、decode、服务时间」分开。
  2. **容量五要素**：E3 容量扫描只按 Qwen2-0.5B 几何、两域 Mac+laptop 与 131072 模型墙；未把权重、常驻 KV、瞬态工作区、输出增长、模型上下文限制在一张表上拉开，也未覆盖 0.5B-1M / 3B / 7B 与 4 台可达设备（white 4090 / pearl 9060 XT / laptop 4060 / Mac MPS）。
  3. **画像**：设备与链路数据零散（E2 动态握手、E4 145 kB/s 链路、LAN 约 5 ms），未按 013 口径统一采集与分级。
  4. **三类样例**：仅有 E2/E3 的片段（E2 全部单域够用、ring 得不偿失；E3 单域 32k 可达），缺按「①单域不能→多域能（区分物理容量不足/配置限额/模型长度限制/暂时繁忙）②都能→比较时延/吞吐/占用（允许无收益）③合作得不偿失→独立/等待/回退/拒绝」整理的实测样例与失败原因分类。
- 这些缺口直接影响 014（通信收益交叉点）、015（可行性与代价判定）、016（在线决策）的输入是否可信。

## 2. 用户与场景

- **论文作者**：013 / E8 一节的真实材料——设备链路画像表、计时修正表、五要素容量账本、策略对比与准入误差、成功/失败探针样例与三类样例归类。
- **后续规格（014–017、021）**：复用量化口径（画像 schema、客户端感知 TTFT、五要素账本、乐观/悲观绑定约束）。015 可先用静态画像，014 完成后替换传输参数。
- **复现者**：`PHASE=timing|ledger|analyze` 离线可复算（零硬件/网络依赖，有本地 raw 即可）；`PHASE=profile` 需可达设备 ssh；`PHASE=probe` 可选，按真实可达性执行或如实记 blocked。

## 3. 功能需求（FR）

- **FR-1301 设备与链路画像（`experiments/bench/calibration.py`，纯 Python 3.9 stdlib）**
  - `MODEL_REGISTRY`：从实测 `config.json` 与权重文件得到几何（`layers / heads / kv_heads / head_dim / elem_bytes / max_position_embeddings / weights_bytes`），并派生 `bytes_per_token_per_layer = 2 × kv_heads × head_dim × elem_bytes` 与 `bytes_per_token_all_layers = layers × bptpl`：
    - `qwen2-0.5b`：24/14/2/64/2，`max_position_embeddings=131072`，weights 988,097,824 B（`layers×bptpl = 12,288 B/token`）；
    - `qwen2-0.5b-1m`：同几何，`max_position_embeddings=1048576`，weights 988,097,824 B；
    - `qwen2.5-3b-instruct`：36/16/2/128/2，`max_position_embeddings=32768`，weights 6,171,926,992 B（36,864 B/token）；
    - `qwen2.5-7b-instruct`：28/28/4/128/2，`max_position_embeddings=32768`，weights 15,231,271,888 B（57,344 B/token）。
  - 设备画像 schema `hcp-device-profile-v0`：每节点记录 host / backend（cuda/hip/mps）/ 设备名 / 总显存或统一内存（MiB）/ 采集时已用与可用显存（MiB）/ 系统 RAM / CPU / 模型目录与几何 / 权重字节 / 容量查询规则（CUDA/ROCm 用 `nvidia-smi`/`rocm-smi` 的 free VRAM，MPS = 总 RAM/2，见 `rust/src/capacity.rs`）/ 测量时间与命令；缺失字段标 `n/a`，不猜测。
  - 链路画像 schema `hcp-link-profile-v0`：节点对 × {RTT ms（min/avg/max，样本数）, 带宽（MB/s 或 kB/s，方向，方法 `iperf3` 或 `ssh-pipe`，字节数/时长/超时）}；不同方法不混比，超时/失败如实记录。
  - CLI `calibration-profile --device-entries <json> --link-pairs <json> --out-device <json> --out-link <json>`：把阶段采集并汇总的设备条目与链路对写成上述两份 schema（原始采集由脚本 `PHASE=profile` 执行，见 plan）。
- **FR-1302 端到端计时修正（`experiments/bench/calibration.py` + CLI `timing-correct`）**
  - `correct_timing(trace_requests, coord_trace, responses)`：按 `trace_request_id ↔ coord_request_id` 对齐，时钟偏移沿用 `runtime.py` 规则 `offset = min(trace arrival_ms) − min(matched enqueued_elapsed_ms)`；逐请求输出：
    - `trace_arrival_ms`、`enqueued_ms = enqueued_elapsed_ms + offset`、`formed_ms`、`prefill_accepted_ms`、`completed_ms`；
    - `pre_enqueue_wait_ms = enqueued_ms − trace_arrival_ms`（客户端发送/到达 → coordinator 入队，即 E2 原先漏计的等待）；
    - `queue_ms = formed_ms − enqueued_ms`（协调器内组队/调度等待）；
    - `prefill_ms = prefill_accepted_ms − formed_ms`；`decode_ms = completed_ms − prefill_accepted_ms`；
    - `coordinator_ttft_ms = prefill_accepted_ms − enqueued_ms`（E2 原口径）；
    - `client_perceived_ttft_ms = pre_enqueue_wait_ms + coordinator_ttft_ms`（非流式 driver 下的客户端感知 TTFT 估计 = trace 到达 → 首 token）；
    - `coordinator_service_ms = completed_ms − enqueued_ms`；`client_wall_ms`（driver `wall_ms`）；`residual_ms = client_wall_ms − (pre_enqueue_wait_ms + coordinator_service_ms)`（HTTP/时钟对齐残差，仅信息项）。
  - `summarize_timing(records)`：count / matched / excluded / 各字段 p50、p99、max。
  - 对 E2 三臂（`reports/005-e2-dispatch-comparison/raw/{ring,cp1,adaptive}_trace.jsonl` + `<arm>_drive/responses.jsonl` + `e2_trace.jsonl`）复算并输出 `raw/e2_timing_correction.{json,md}`；不改写 E2 报告原值，只新增客户端感知口径并明确两口径。
  - 单测 `experiments/bench/tests/test_calibration.py`：手算夹具、缺响应/不匹配 fail-closed、offset 规则、p50/p99。
- **FR-1303 容量五要素账本与策略/准入误差（`experiments/bench/calibration.py` + CLI `capacity-ledger`）**
  - 五要素拆解（每个 设备 × 模型 一行）：`weights_mib`（实测权重字节）、`raw_capacity_mib`（测量值或投影值，标 `raw_source`）、`workspace_mib`（固定 `--activation-reserve-mb`，默认 1536 MiB，注明是配置常量而非实测峰值、实测峰值来自探针）、`kv_budget_mib = max(0, raw − workspace)`、`bytes_per_token_all_layers`、`ledger_prompt_ceiling_tokens = floor(kv_budget × 1MiB / bytes_per_token_all_layers) − max_tokens`、`output_growth`（`max_tokens ∈ {1, 2, 16, 128}` 下的账本上限变化）、`model_context_limit = max_position_embeddings`、`binding_wall ∈ {ledger, model_context, tie}`、`effective_max_prompt_tokens = min(ledger_ceiling, context_limit)`、`weights_fit`（权重是否装得下）。
  - 策略对比（复用 `capacity.py` 同构模型 `capacity_scan` / `evaluate_standalone_demand` / `plan_chunk_sizes`）：对每个 设备组 × 模型 × 长度档 ∈ {512, 4096, 32768, 131072, 524288, 1048576} 输出 `cp1`（各域单域 CP=1 判定）、`ring_even`、`ring_capacity_aware`、`safe_reject` 判定及绑定域/绑定要素；超过 `context_limit` 的档位标 `beyond_model_context=true`，明确是模型级结论。
  - 准入预测误差：`summarize_admission_checks` 汇总既有 004/005/008 raw 日志的 `check_admission_log` 结果（`checked / mismatches / skipped`，几何与 raw 容量按各日志动态握手值）与新探针日志核对结果；预测误差 = mismatch 数 / checked 数；缺失记录标 skipped，不伪造。
  - CLI `capacity-ledger --device-profile <json> --out-json/--out-md [...]`；单测覆盖：四模型几何、MPS 规则（raw=RAM/2）、ledger 上限手算、输出增长单调性、context_limit 绑定、策略判定与 fail-closed。
- **FR-1304 真机容量边界探针与三类样例（E8 首批，`scripts/run_013_capacity_calibration.sh PHASE=probe`）**
  - 协议：对每个探针配置顺序 ladder（`max_tokens=1`，每档一次尝试，不重试不隐藏失败）；每档记录：HTTP code、`finish_reason`、`usage`、coord prefill/formed/completed 时间（`prefill_ms`/`service_ms`）、准入日志行、采样 GPU 内存（请求期间轮询样本数、峰值 MiB、基线/结束 MiB）、worker/coordinator 存活、服务释放后 `GET /metrics`（`active=0 queued=0`）与 `GET /workers` 容量是否恢复；任一档超时/连接断开/崩溃/错误 → 记 `failure` 并停止该配置后续档位，保留错误文本。
  - 正确性口径：HTTP 200、`finish_reason ∈ {length, stop}`、`usage.prompt_tokens == requested`、`usage.completion_tokens` 为正整数（当前 Rust 计数为首 token + decode_steps，`max_tokens=1` 实测为 2，与 E3 探针一致）、输出文本非空；至少一档做确定性复跑（同 prompt 两次输出字节一致）。不做语义质量评估（bench 套件另见报告 §材料需求）。
  - 必做配置（可达时）：
    - P1 white RTX 4090 单域（coordinator+worker 同机，`--num-domains 1 --dispatch-mode cp1`，`--activation-reserve-mb 1536`），模型 `Qwen2-0.5B-1M`，ladder 默认 `512 4096 32768`（可覆盖）；测量峰值显存、延迟、释放，与 FR-1303 预测值比对得到「准入/容量预测 vs 实测」；
    - P2 white 单域 `Qwen2.5-3B-Instruct`：`512` 成功 + `32769`（超过 32768）期望失败 → 记录「模型长度限制」失败样例（多域不能解决；要求安全拒绝，但首批实测客户端错误+KV 释放而 worker panic，非进程级安全拒绝，见 tasks S13-4）；
    - P3 两域对照（若可达且二进制同版本）：`Qwen2-0.5B-1M` 在 `512 / 4096` 等长度比较 `cp1` vs `ring`（同设备组、同 reserve），用于第 2/3 类样例；如设备/二进制不可达则如实记 blocked 并引用既有 E2/E3 证据。
  - 三类样例归类表（`samples`）：每行含 `class`（1/2/3）、`cause`（物理容量不足/配置限额/模型长度限制/暂时繁忙/无收益/负收益…）、`kind`（实测/既有证据/机制验证/模型级/blocked）、证据引用与结论；人为缩减预算（提高 reserve）若执行必须标 `mechanism_validation_only`。
  - 脚本 `PHASE=profile|timing|ledger|probe|analyze|all`、`SKIP_PROBE=1` 复用 probe raw；`bash -n` OK；端口段 30010–30012 / 18193（不复用 004/005/008/009）。
- **FR-1305 报告与口径（`reports/013-capacity-calibration/{summary.md,cmd.txt}`，raw 不入库）**
  - 报告必含章节：① 输入与拓扑（commit、日期、设备、可达性、数据来源分级）；② 设备与链路画像（含规则与采集命令）；③ 端到端计时修正（E2 三臂两口径对照、对原报告的解读修正）；④ 容量五要素账本（4 设备 × 4 模型 + 输出增长 + 绑定墙）+ 策略对比 + 准入预测误差；⑤ 真机探针与三类样例（成功/失败/释放/峰值内存/确定性）；⑥ 结论摘要与诚实边界。
  - `cmd.txt` 记录阶段命令与复跑方式；`raw/` 通过 `.gitignore` 忽略。

## 4. 非目标（明确不做）

- 不改 Rust 生产代码 / 协议 / worker（**零 Rust 改动**）；若发现模型与实跑不一致只记录。
- 不伪造不可达设备/模型实测：sd-1 / sd-2 / v100-1/2 / npu-910a / a100-4x 维持 blocked，不重试刷结果；不把历史归档当 013 实测。
- 不在超过最高探针档位的长度上做物理实测；环注意力 `O(T²)` 计算与 2048 chunk 的物理可达墙写进报告，长上下文结论标为模型级。
- 不做 014（紧凑 GQA 传输）、015（判定器）、016（动态组/在线调度）、017（vLLM PD）、018–022（RL/共享/校准/论文）。
- 不安装/运行 RULER、LongBench 等 bench 套件或下载数据集（仅在最终材料清单给需求与接入建议）。
- 人为缩减预算的样例单列「机制验证」；不把 `--activation-reserve-mb` 调大包装成容量扩展收益。
- 不引入非 stdlib Python 依赖；不改 `graph-memory/RULES.md`；不写密钥。

## 5. 验收与诚实边界

- 每个数字可回溯到 `reports/013-capacity-calibration/raw/` 或既有 raw 路径；模型级、实测、既有证据、blocked 四态在表里显式标注。
- 数据来源分级：`measured`（本次真机）/ `existing_measured`（E2/E3/E5 raw 复算）/ `model_level`（公式复算）/ `blocked`；跨方法带宽（iperf3 vs ssh-pipe）不混比。
- 失败、拒绝、超时、负收益必须保留在样例表；不允许只留成功。
- 设备容量规则必须与 `rust/src/capacity.rs` 一致（CUDA/ROCm = 采集时 free VRAM；MPS = 总 RAM / 2）。
- E2 计时修正只新增客户端感知口径，不覆盖原报告数字；两口径同时在表中。
- 正确性以协议 + 确定性复跑为准，不声称语义质量；峰值显存标采样间隔与样本数。
- 013 首批结束时若三类样例中某类只能由模型级/既有证据/机制验证支撑，`tasks.md` 记 `[~]` 并在报告「诚实边界」逐条列明缺口。
