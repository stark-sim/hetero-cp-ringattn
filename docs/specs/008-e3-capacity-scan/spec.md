# 008 e3-capacity-scan — E3 容量边界：准入模型扫描（1 域 vs 2 域 CP）、KV 账本对照与可达规模物理探针

状态：closed（2026-12-25 完成；S8-Z 汇总见 `tasks.md`，图记忆 evidence-e3-capacity-scan-s8-3x-20261225 / evidence-e3-capacity-scan-s8-z-20261225）
来源：`docs/specs/000-thesis-program/tasks.md` M2.3（E3 容量边界扫描）+ 000 plan 实验矩阵 E3 行（1 域 vs 2 域 CP；30k 及更长扫描；成功率、峰值显存 vs 模型）+ `docs/CAPACITY_MODEL.md`（003 FR-302 准入模型与参数来源）+ 004/005 实跑侦察（coordinator 准入日志 `p_kv/d_kv/workspace/active/total_kv/status`、`GET /workers` 动态握手容量；Qwen2-0.5B `max_position_embeddings=131072`）。

## 1. 问题

- 000 M2.3 / E3 要求「1 域 vs 2 域 CP；30k 及更长扫描；成功率、峰值显存 vs 模型」。003 的 KV 字节准入模型（`docs/CAPACITY_MODEL.md` / `rust/src/distributed/admission.rs`）已有实现与单测，但没有任何离线工具按 E3 口径扫描容量边界：1 域（CP=1 独占单域）vs 2 域（CP=2 ring 分片）各自能容纳多长 prompt、聚合 KV 字节/账本并发上限是多少、在 30k–1M tokens 各档位的准入判定如何。
- coordinator 只在运行时把准入明细写入日志（`p_kv=[...] d_kv=[...] workspace=[...] active=[...] total_kv=[...] bytes_per_token_per_layer=512 status=accepted` 与 rejected 行）；没有解析/复算工具，无法证明「Python 容量模型 == Rust 准入」。
- Qwen2-0.5B（24 层 / 2 KV heads / head_dim 64 / bf16 → `bptpl=512`，层总量 `12288 B/token`）在 M0.3 两域容量（Mac 8192 MiB + laptop 动态 ~6.1–6.6 GiB，reserve 1536 MiB）下，准入 KV 账本上限约 56 万（单域）/ 约 100 万（两域 ring）tokens——远超模型上下文墙（`max_position_embeddings=131072`），也远超物理可达规模（Tailscale 0.1–0.2 MB/s 下 ring 30k 需 100+ 小时；Mac MPS 16 GB 上 30k prefill 的 attention 工作区不可行——S8-3x 2026-12-25 实证修正：CP=1 单域 MPS 上 32,768 单请求 prefill 实测成功 ~359s，>32k / 批量并发 / CP=2 ring 仍未测且为模型口径）。E3 必须把三类墙分开写：**准入模型级容量墙**、**模型上下文墙（131072）**、**物理可达墙（可达长度的成功率/耗时/内存探针）**，不伪造 30k 物理实测。
- 历史 phase3 归档（`docs/PHASE3_KV_WALL_SCAN.md`，Qwen2.5-3B 远端 GPU、不同栈与后端）显示「KV 账本够但 prefill 激活工作区未入账 → worker OOM 先于账本墙」。本规格在 0.5B/本机条件下记录同类「可达墙」证据（服务是否存活、错误/SIGKILL/超时），并明确与历史证据的架构差异边界，不把历史数字当 E3 实测。

## 2. 用户与场景

- 论文作者：需要 E3 一节的可复现材料——模型扫描表（1 域 vs 2 域、30k 及以上）、准入日志逐行核对、可达规模物理探针成功率/耗时/内存、诚实边界。
- 后续 E7 仿真器（M2.5）：需要可复用的容量公式与参数（bptpl、workspace、raw capacity、reserve、tickets、SD decode 账本）。
- 复现者：`PHASE=model` 离线即可复算容量扫描与日志核对（零硬件依赖）；有硬件时 `PHASE=probe` 可复跑物理探针。

## 3. 功能需求（FR）

- **FR-801 容量模型与扫描（`experiments/bench/capacity.py`，纯 Python 3.9 stdlib）**
  - 几何与预算：几何复用 `wire.py` 的 Qwen2-0.5B 参数（`layers=24, heads=14, kv_heads=2, head_dim=64, elem_bytes=2` → `bytes_per_token_per_layer=512`）；`raw_capacity_bytes(raw_mb) = raw_mb × 1 MiB`（1 MiB = 1,048,576）；`workspace_bytes(reserve_mb) = reserve_mb × 1 MiB`；`kv_budgets_bytes(raw_mb, reserve_mb) = max(0, raw_bytes − workspace)`；`worker_tickets_mib(raw_mb, reserve_mb) = max(0, raw_mb − reserve_mb)`（容量感知分片与冻结 decode schedule 的 tickets）。
  - 分片：`plan_chunk_sizes(prompt_tokens, domains, capacity_aware=False, tickets=None)`：`capacity_aware` 走最大余数法（与 `rust/src/capacity.rs::allocate_by_capacity` 一致：`floor(prompt×c/total)`，每域至少 1，缺额补最大分数余数，超出从最大块减）；否则均分 `ceil(prompt/domains)` 且末域承接余数；任何域 0 token fail-closed。
  - 冻结 decode 账本：`frozen_assignee_sequence(tickets, request_id, total_units)`（平滑加权轮询 + `phase = request_id % total_units`，与 `rust/src/model/self_driving.rs::FrozenKvAssigneeSchedule` 同构）与 `service_layer_capacities_sd(tickets, request_id, chunk_sizes, max_tokens, layers, headroom=None)`；`standalone_layer_capacities(prompt_tokens, max_tokens, layers)` = 每层 `prompt_tokens + max_tokens`。
  - 准入：`evaluate_demand(raw_capacity_mb, active_kv_bytes, chunk_sizes, layer_capacities, geometry, reserve_mb)` → `{bytes_per_token_per_layer, p_kv_bytes_per_domain, d_kv_bytes_per_domain, workspace_bytes_per_domain, total_kv_bytes_per_domain}` 或抛 `CapacityExceeded(domain, active_kv_bytes, required_kv_bytes, workspace_bytes, capacity_bytes)`（逐域校验、任一域超限整体拒绝，与 Rust `evaluate_demand` 同构）；`evaluate_standalone_demand(...)` 走单域切片。
  - 扫描 `capacity_scan(raw_capacities_mib, reserve_mb, geometry, contexts, max_tokens, request_id=1)`：对每个 context 输出：单域 CP=1（最大容量域，即 `max(raw)`）p_kv/d_kv/total/verdict；两域 CP=2 ring 均分与 capacity-aware 的 per-domain p_kv/d_kv/total/verdict；`ceilings`：单域最大 prompt（解析式：`floor((raw_d×1MiB − workspace)/(layers×bptpl)) − max_tokens`）、两域 ring 最大 prompt（capacity-aware 与均分各一，二分求解 `evaluate_demand` 通过的最大 n）、聚合账本比（CP=2 聚合 / CP=1 单域）；`ledger_concurrency`（每个域可容纳的同长度并发请求数 `floor(budget_d / total_kv_req)`；标注账本并发 ≠ 当前实现并发上限：CP=1 域互斥每域 1 个、ring 单组占两域）；`context_limit=131072`（Qwen2-0.5B `max_position_embeddings`，超出仅标注 `beyond_model_context=true`，不改变准入 verdict）。
  - 默认扫描 contexts：`[1024, 2048, 4096, 8192, 16384, 30000, 32768, 65536, 131072, 200000, 262144, 524288, 600000, 1048576]`；输出 schema `e3-capacity-v0`，`meta` 含几何、raw capacities MiB、reserve MiB、`units_note`（MiB=1024²；kB=10³ B/s 不适用）、`source`。
  - 单测 `tests/test_capacity.py`：bptpl/预算/溢出；均分与 capacity-aware 分片；SD 账本手算（005 ring req1 tickets `[6656, 4969]` request_id=1 max_tokens=2 → `d_kv=[13824, 10752]`）；standalone 手算（004 例 64/128/200k）；`evaluate_demand` 接受与一字节边界拒绝；扫描/ceiling 单调性与非法参数 fail-closed。
  - CLI `capacity-scan --raw-capacity-mb A,B --reserve-mb N [--contexts ...] [--max-tokens 1] [--out-json ...] [--out-md ...]`。
- **FR-802 准入日志解析与模型核对（`experiments/bench/capacity.py` + CLI `capacity-check`）**
  - `parse_coordinator_capacity_log(text)` 解析：
    - `[coordinator] worker capacities after (\d+) MiB activation reserve: \[([^\]]*)\] MiB` → tickets MiB 列表；
    - `[coordinator] (standalone|service) request (\d+)(?: domain (\d+))? KV byte admission: p_kv=\[([^\]]*)\] d_kv=\[([^\]]*)\] workspace=\[([^\]]*)\] active=\[([^\]]*)\] total_kv=\[([^\]]*)\] bytes_per_token_per_layer=(\d+) status=(accepted|rejected)`；
    - `[coordinator] request (\d+) rejected: capacity: no single domain fits request: KV admission domain (\d+): active=(\d+) \+ required_kv=(\d+) \+ workspace=(\d+) > capacity=(\d+) bytes`（CP=1 静态拒绝）；
    - 其他行忽略并计数 `unparsed_admission_lines`（不崩）。
  - `check_admission_log(text, raw_capacities_mib, reserve_mb, geometry, max_tokens, prompts=None)`：对每条 accepted 行按 Rust 同构公式复算并核对 `bytes_per_token_per_layer`、`workspace`、`p_kv`（standalone 反推 prompt = p_kv/(layers×bptpl)；service 反推 chunk 并按 `plan_chunk_sizes` 核对）、`d_kv`（standalone：`layers×max_tokens×bptpl`，从 d_kv/(bptpl×layers) 取 max_tokens 核对；service：按 SD 账本 `counts×bptpl` 核对）、`total_kv = p_kv + d_kv`；对匹配的 rejected 行核对域号与 `required_kv / workspace / capacity` 数值（`capacity = raw_mb×1MiB`）；输出 `{checked, mismatches, skipped, details}`。
  - 零新实跑可核对的既有 raw（本地存在时；缺失则 `skipped` 并记录原因不伪造）：
    - `reports/004-cp1-smoke/raw/cp1_coordinator.log`（reserve=6000：standalone p_kv 786432/1572864、200k 拒绝 `2457612288 + 6291456000 > 8589934592`）；
    - `reports/005-e2-dispatch-comparison/raw/{cp1,adaptive,ring}_coordinator.log`（reserve=1536：standalone 4 行 + ring service 4 行，含 SD `d_kv=[13824,10752]`）。
  - CLI `capacity-check --coordinator-log <log> --raw-capacity-mb A,B --reserve-mb N [--max-tokens 2] [--out-json ...]`；`mismatches>0` 时非零退出（fail-closed）。
- **FR-803 可复现脚本与 E3 报告（`scripts/run_e3_capacity_scan.sh` + `reports/008-e3-capacity-scan/`）**
  - 脚本 `PHASE=model|probe|analyze|all`（默认 `all`）、`SKIP_PROBE=1` 复用已有 probe raw；`bash -n` OK；端口段 `29810–29812 / 18191`（不与 004/005 冲突）。
    - `model`：`capacity-scan`（raw capacities 默认 `8192,6505`，可用 `RAW_CAPACITIES` 覆盖）+ `capacity-check` 对 004/005 raw 日志（缺失记录 skipped）；产出 `raw/e3_capacity_scan.{json,md}` 与 `raw/e3_capacity_checks.json`。
    - `probe`（物理可达规模探针；两域 Mac MPS + laptop CUDA；`--dispatch-mode cp1 --scheduling-policy fcfs`，`RESERVE=${RESERVE:-1536}`）：启动服务（复用 004/005 启停方式：远端 `/tmp/hcp-m0.3-src` 快照 + 本地 worker0）→ `GET /workers` 记录动态 raw capacity/tickets → 顺序扫 `PROBE_LENGTHS`（默认 `512 1024 2048 4096`，可覆盖；上限 131072）的 prompt（`gen_prompt` 生成，`max_tokens=1`），每档记录：HTTP code、`finish_reason`、usage、`time_total`、trace 中 `prefill_ms = prefill_accepted − formed` 与 `decode_ms = completed − prefill_accepted`、coordinator 准入日志行（p_kv/d_kv/total/status）、内存采样（Mac worker0 `ps -o rss=`；laptop `nvidia-smi --query-gpu=memory.used`，不可得标 `n/a`）、服务存活；某档超时/崩溃/连接断开 → 记 `failure` 并停止后续档位（不重试不隐藏）；可选 `PROBE_CONCURRENCY=2` 在同一长度发两域并发一对 CP=1 请求（各域一个）记录 `wall≈max` 与两请求状态。
    - `analyze`：若 probe `raw/e3_probe_workers.json` 存在，用其动态 raw capacity 重跑 model 扫描并标注 `measured_handshake`；合并 model/check/probe 结果写 `reports/008-e3-capacity-scan/summary.md`（输入快照、容量扫描表、账本核对表、物理探针表、结论摘要、诚实边界）。
  - 报告 `reports/008-e3-capacity-scan/{cmd.txt,summary.md}` 必含：
    1. 输入与拓扑快照（commit、日期、动态握手 raw capacity/tickets、几何、reserve、MiB 单位）；
    2. 容量扫描表：context × {CP=1 单域 verdict/ledger bytes、CP=2 ring 均分 verdict、CP=2 capacity-aware verdict}；`ceilings` 与 1 域 vs 2 域聚合比；30k 及以上明确标「模型级」；`context_limit=131072` 模型墙标注；
    3. 账本核对表：004/005 raw 日志与 probe 日志逐行模型复算（checked/mismatches/skipped）；
    4. 物理探针表：length × {HTTP、finish_reason、prefill ms、decode ms、wall ms、worker RSS/GPU used、admission status}，失败/超时/崩溃诚实记录；
    5. 结论摘要（模型级 vs 实测分栏）与诚实边界（spec S4 逐条）。
- **FR-804 文档口径（`docs/METRICS.md` §10 + 000 M2.3 注记）**
  - METRICS §10「E3 容量边界口径（008）」：容量模型公式与参数来源（指向 `docs/CAPACITY_MODEL.md`）、单位（MiB=1048576，bptpl=512）、tickets/raw 语义、SD decode 账本、账本并发 ≠ 实现并发、三类墙（准入账本 / 模型上下文 131072 / 物理可达）、探针协议与诚实边界。
  - 000 `tasks.md` M2.3 注记 008（收尾勾选）。

## 4. 非目标（明确不做）

- 不改 Rust 生产代码 / 协议 / worker（零 Rust 改动；容量模型只用 Python 复算并与日志核对，发现不一致记录 bug 另开规格）。
- 不做 ≥ 65,536 tokens 及批量/并发/CP=2 ring 的 30k+ 物理实跑（Tailscale ring 带宽 0.1–0.2 MB/s 不可达）；S8-3x（2026-12-25）扩展 CP=1 单域单请求探针实测到 32,768 成功（prefill ~359s，报告 §4），故 30k+ 口径限定为「超过探针最高档、批量并发与 ring」为模型级；历史 phase3 归档仅作边界引用，不当 E3 实测。
- 不跑 Qwen2.5-7B / 3B 物理模型（几何参数可配，但物理探针只做 Qwen2-0.5B）。
- 不做 E5 同构基线、E7 仿真器、RL 调度（另开规格）。
- 不做统计显著性 / 多次重复；不做物理限速注入；不做抢占 / 驱逐 / 分页策略。
- 不写超过探针最高档的物理成功率，不把模型级写成实测（32,768 单点实测仅代表该档单次 CP=1 请求，不外推批量/ring）。

## 5. 验收总则

- Python：`python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py` OK；`python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` 全绿（不低于 006 基线 115 tests）。
- 脚本：`bash -n scripts/run_e3_capacity_scan.sh` OK；`PHASE=model` exit 0（离线可跑）；`PHASE=probe` 在有硬件时 exit 0 或诚实记录阻塞（超时/OOM/ssh 不可达按协议记录）；`SKIP_PROBE=1 PHASE=analyze` exit 0。
- 每个任务一个 commit + tasks 勾选 + graph-memory 记 evidence（source 含 commit 与命令）。
- 报告含 commit、命令、数值表、模型 vs 实测分栏、诚实边界；未实证不写成结论。
