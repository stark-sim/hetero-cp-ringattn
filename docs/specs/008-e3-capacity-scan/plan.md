# 008 e3-capacity-scan — 技术方案

## 0. 总体思路

在 `experiments/bench` 包内新增一个纯 Python 3.9 stdlib 模块 `capacity.py`，把 Rust 侧 KV 字节准入链路「同构复算」一遍：

- **容量模型**（FR-801）：`bptpl` / raw capacity / workspace / tickets → `plan_chunk_sizes`（均分 & capacity-aware 最大余数）→ `FrozenKvAssigneeSchedule`（平滑加权轮询 + phase）→ `service/standalone layer capacities` → `evaluate_demand`（逐域校验、任一域超限整体拒绝）→ `capacity_scan`（各 context 的 CP=1 vs CP=2 ring 判定 + 解析/二分解 ceilings + ledger concurrency + 模型上下文墙标注）。
- **日志核对**（FR-802）：解析 coordinator 真实日志（004/005 raw 已有、probe 新产）的 `worker capacities after ...`、`KV byte admission`、`rejected` 三类行，按上述公式逐字段复算比对，输出 `checked/mismatches/skipped`。
- **脚本 + 报告**（FR-803）：`scripts/run_e3_capacity_scan.sh`（`PHASE=model|probe|analyze|all`），model 离线可跑，probe 做可达长度的两域物理探针，analyze 汇总结论与诚实边界。
- **文档口径**（FR-804）：`docs/METRICS.md` §10 + 000 M2.3 注记。

**零 Rust 改动**（基线 = 006 收尾 `839a9ab` 之后不变）；发现模型与日志不一致只记录，不回改 Rust。

数据流：

```
                 几何 wire.py(Qwen2-0.5B)        raw_mb / reserve_mb
                          │                              │
                          ▼                              ▼
   capacity.py: bptpl/预算/tickets → plan_chunk_sizes → SD schedule → layer capacities → evaluate_demand
                          │                              │
              ┌───────────┴───────────┐                  ▼
              ▼                       ▼          capacity-scan (JSON/MD)
       capacity_scan(contexts)   check_admission_log ◄── 004/005 raw coordinator 日志
              │                  (parse 三类日志行)
              ▼                       │
   probe raw (可达长度 ladder) ──► analyze 合并 ──► reports/008-e3-capacity-scan/summary.md
```

---

## 1. FR-801 容量模型与扫描（`experiments/bench/capacity.py`）

### 1.1 单位与几何（与 Rust 同构）

- 1 MiB = 1,048,576 字节；`raw_capacity_bytes = raw_mb × 1MiB`；`workspace_bytes = reserve_mb × 1MiB`；`kv_budgets_bytes = max(0, raw_bytes − workspace)`；`worker_tickets_mib = max(0, raw_mb − reserve_mb)`。
- 几何默认复用 `wire.py` 的 Qwen2-0.5B（`layers=24, heads=14, kv_heads=2, head_dim=64, elem_bytes=2`），`bytes_per_token_per_layer = 2 × kv_heads × head_dim × elem_bytes = 512`；层总量 `layers × bptpl = 12288 B/token`。
- `docs/CAPACITY_MODEL.md` 与 `rust/src/distributed/admission.rs::KvGeometry` 是参数来源；Python 不得引入任何非 2 的幂 MiB 解释。

### 1.2 分片 `plan_chunk_sizes(prompt_tokens, domains, capacity_aware=False, tickets=None)`

- 入口对应 `coordinator.rs::plan_chunk_sizes` 的三层：
  1. 显式 `--chunk-sizes`（测试/调用方直接给，不经此函数）；
  2. `capacity_aware=True` 且 `prompt >= domains`、`tickets` 长度 == domains → `allocate_by_capacity(prompt, tickets)`；
  3. 否则均分：`chunk_size = ceil(prompt / domains)`，前 `domains−1` 域取 `min(chunk_size, 剩余)`，末域承接余数。
- `allocate_by_capacity(prompt_len, capacities)`（同构 `rust/src/capacity.rs`）：
  - `total = Σ c`；`total == 0` 退化均分 `base = prompt // n`，`rem = prompt % n`，前 `rem` 域 +1；
  - 每域 `floor(prompt × c / total)`；`< 1` 置 1；若占用 `> prompt`，循环从最大块（同大取首个）减 1（仅当 `> 1`）直到相等；
  - 缺额 `remainder = prompt − Σ floor` 按小数余数 `exact − floor = (prompt × c) % total` 降序（并列按域号升序）每域 +1；
  - 断言 `Σ == prompt_len`。
- 任何域 0 token（如 `prompt < domains` 或 ticket 为 0 且无兜底）→ `ValueError` fail-closed。

### 1.3 冻结 decode 账本（同构 `self_driving.rs::FrozenKvAssigneeSchedule` + `coordinator.rs::service_layer_capacities_sd`）

- `frozen_assignee_sequence(tickets, request_id, total_units)`：
  - `total_units = max_tokens × layers`；`total_tickets = Σ tickets`；
  - `counts[d] = floor(total_units × tickets[d] / total_tickets)`，余数 `(total_units × tickets[d]) % total_tickets` 降序（并列域号升序）补 `remaining = total_units − Σ counts` 个 +1；
  - 平滑加权轮询：初始 `scores[d]=0`；每步所有 `scores[d] += counts[d]`，选 `max`（同分取**较小**域号），选中者 `scores[d] -= total_units`；序列长度 `total_units`；
  - `phase = request_id % total_units`；`assignee_for(token_offset, layer_idx, layers)`：`ordinal = token_offset × layers + layer_idx`，`index = (phase + ordinal) % len(sequence)`。
- `service_layer_capacities_sd(tickets, request_id, chunk_sizes, max_tokens, layers, headroom=None)`：每域每层 `layer_capacity[d][l] = chunk_sizes[d] + owned[d] + headroom[d]`，`owned[d] = count_{t in 0..max_tokens}[assignee_for(t, l, layers) == d]`；`headroom` 默认全 0（普通请求）；continuation `headroom[d] = floor(budget × tickets[d] / total) + 1`（仅 keep_kv，本规格只做公式预留与单测，不跑续写）。
- 因每层 `Σ_d owned[d] = max_tokens` 且 `owned` 逐域计数 → `d_kv[d] = counts[d] × bptpl`（005 ring req1 验证：tickets `[6656, 4969]`、request_id=1、max_tokens=2、layers=24 → total 48 → 48×6656/11625=27 rem 5613、48×4969/11625=20 rem 24012 → 补 1 给 domain1 → counts `[27, 21]` → `d_kv = [13824, 10752]`，与 raw 日志逐字节一致）。
- `standalone_layer_capacities(prompt_tokens, max_tokens, layers)` = `[prompt_tokens + max_tokens] × layers`（单域）。

### 1.4 准入 `evaluate_demand`（同构 `admission.rs`）

- 参数：`raw_capacity_mb, active_kv_bytes, chunk_sizes, layer_capacities (per domain per layer), geometry, workspace_reserve_mb`。
- 每域 `d`：
  - `p_kv[d] = layers × chunk_sizes[d] × bptpl`；
  - `d_kv[d] = Σ_l (layer_capacities[d][l] − chunk_sizes[d]) × bptpl`；`layer_capacity < chunk` → `InvalidLayerPlan`（`ValueError`）；
  - `required = p_kv[d] + d_kv[d]`；`workspace = reserve_mb × 1MiB`；`capacity = raw_mb × 1MiB`；
  - 判定 `active_kv_bytes[d] + required + workspace <= capacity`；任一域超限抛 `CapacityExceeded(domain, active_kv_bytes=active[d], required_kv_bytes=required, workspace_bytes=workspace, capacity_bytes=capacity)`（消息文本 `KV admission domain {d}: active={active} + required_kv={required} + workspace={workspace} > capacity={capacity} bytes`）。
- 全部通过返回 `{bytes_per_token_per_layer, p_kv_bytes_per_domain, d_kv_bytes_per_domain, workspace_bytes_per_domain, total_kv_bytes_per_domain}`（`total_kv = p_kv + d_kv`）。
- `evaluate_standalone_demand(...)` 即单域切片；超限时外层封装为 `capacity: no single domain fits request: ...`（与 coordinator 拒绝行一致）。
- Rust 中 `active_kv_bytes` 是已驻留 KV 扣减（本规格离线扫描默认全 0；日志核对时从日志行取值核对）。

### 1.5 `capacity_scan(...)` 输出

- 入参：`raw_capacities_mib`（列表，默认 `[8192, 6505]`）、`reserve_mb`（默认 1536）、`geometry`、`contexts`（默认 `[1024, 2048, 4096, 8192, 16384, 30000, 32768, 65536, 131072, 200000, 262144, 524288, 600000, 1048576]`）、`max_tokens`（默认 1）、`request_id`（默认 1）。
- 每 context 一行：
  - **CP=1**（最大容量域 `argmax(raw)`，单域）：`p_kv = layers×n×bptpl`、`d_kv = layers×max_tokens×bptpl`、`total`、`verdict`（accept / reject + 超限域与数值）；
  - **CP=2 ring 均分**：`plan_chunk_sizes(n, domains, capacity_aware=False)` → SD layer capacities → 两域 `p_kv/d_kv/total/verdict`；
  - **CP=2 ring capacity-aware**：`tickets = [max(0, raw−reserve)]` → `plan_chunk_sizes(n, domains, capacity_aware=True, tickets)` → 同上；
  - `beyond_model_context = n > 131072`（仅标注，不影响 verdict）。
- `ceilings`：
  - 单域 CP=1 解析式 `floor((raw_d×1MiB − reserve×1MiB) / (layers×bptpl)) − max_tokens`（饱和 ≥ 0；`floor` 向下，`−1` 校验边界）；
  - CP=2 ring 最大 prompt：二分（单调）调用 `evaluate_demand` 求最大 `n`，capacity-aware 与均分各一（上界取单域 ceilings 之和 + 余数容差；先用 `Σ budgets / (layers×bptpl)` 给宽松上界再二分，校验 `lo` 通过、`lo+1` 拒绝或达上界说明）；
  - 聚合账本比 = `CP=2 聚合 ceiling / CP=1 单域 ceiling`（以及按预算字节比）。
- `ledger_concurrency`：对 representative context（如 1024 / 30000）给出每域同长度并发请求数 `floor(raw_d×1MiB / total_kv_req_d)`（无 workspace 扣减 vs 有 workspace 扣减两口径标注），并注明**账本并发 ≠ 实现并发上限**（CP=1 单域互斥每域 1 个请求；ring 单组占两域）。
- `context_limit = 131072`（Qwen2-0.5B `max_position_embeddings`，来自 `models/Qwen2-0.5B/config.json`），写入 `meta` 与各 context 行。
- JSON schema `e3-capacity-v0`：`meta`（几何、raw capacities MiB、reserve MiB、units note、context_limit、source）、`scan`（列表）、`ceilings`、`ledger_concurrency`、`verdict_summary`。

### 1.6 单测 `experiments/bench/tests/test_capacity.py`

- `bytes_per_token_per_layer`（512）、预算/tickets 饱和、非法几何（非正）fail-closed。
- `plan_chunk_sizes`：均分（ceil/末域余数、prompt<domains 报错）；capacity-aware 手算（与 Rust 单测同类用例）、tickets 含 0、`total==0` 退化、单测断言和=prompt。
- `frozen_assignee_sequence` / `service_layer_capacities_sd`：005 ring req1 `[6656, 4969]` request_id=1 max_tokens=2 layers=24 → `d_kv=[13824, 10752]`；同分取小域号；phase 循环；`owned` 每层和 = max_tokens。
- `standalone_layer_capacities`：`[prompt+max_tokens]×layers`。
- `evaluate_demand`：接受；一字节边界（恰好 `== capacity` 通过、+1 拒绝并核对异常字段）；layer_capacity < chunk 抛 `ValueError`；`evaluate_standalone_demand` 包装消息。
- `capacity_scan`：小 contexts 边界、verdict 单调、ceilings 与解析式一致、`beyond_model_context` 标注、context 超单域拒绝。
- 004 例（raw 常量夹具）：reserve=6000 raw `[8192, 6125]` → tickets `[2192, 125]`；standalone prompt=64/128（p_kv 786432/1572864，d_kv 36864 = 24×3×512 → max_tokens=3）；200k 拒绝 domain 0：required 2457612288（= 24×200000×512 + 24×1×512）、workspace 6291456000、capacity 8589934592（8192 MiB）。

---

## 2. FR-802 准入日志解析与模型核对（`experiments/bench/capacity.py` + CLI）

### 2.1 日志行（实跑侦察）

```
[coordinator] worker capacities after 6000 MiB activation reserve: [2192, 125] MiB
[coordinator] standalone request 1 domain 0 KV byte admission: p_kv=[786432] d_kv=[36864] workspace=[6291456000] active=[0, 0] total_kv=[823296] bytes_per_token_per_layer=512 status=accepted
[coordinator] request 1 rejected: capacity: no single domain fits request: KV admission domain 1: active=0 + required_kv=2457612288 + workspace=6291456000 > capacity=8589934592 bytes
[coordinator] service request 1 KV byte admission: p_kv=[651264, 638976] d_kv=[13824, 10752] workspace=[1610612736, 1610612736] active=[0, 0] total_kv=[665088, 649728] bytes_per_token_per_layer=512 status=accepted
```

- `parse_coordinator_capacity_log(text) -> dict`：返回 `{capacities_line: {reserve_mb, tickets_mib} | None, admissions: [...], rejections: [...], unparsed_admission_lines: int}`；正则：
  - `_RX_CAP = r"\[coordinator\] worker capacities after (\d+) MiB activation reserve: \[([^\]]*)\] MiB"`
  - `_RX_ADMIT = r"\[coordinator\] (standalone|service) request (\d+)(?: domain (\d+))? KV byte admission: p_kv=\[([^\]]*)\] d_kv=\[([^\]]*)\] workspace=\[([^\]]*)\] active=\[([^\]]*)\] total_kv=\[([^\]]*)\] bytes_per_token_per_layer=(\d+) status=(accepted|rejected)"`
  - `_RX_REJECT = r"\[coordinator\] request (\d+) rejected: capacity: no single domain fits request: KV admission domain (\d+): active=(\d+) \+ required_kv=(\d+) \+ workspace=(\d+) > capacity=(\d+) bytes"`
  - 含 `KV byte admission` 或 `capacity:` 但未匹配的行计入 `unparsed_admission_lines`（不崩）；其他行忽略。

### 2.2 `check_admission_log(text, raw_capacities_mib, reserve_mb, geometry, max_tokens, prompts=None)`

- 对每条 accepted 行：
  - `bytes_per_token_per_layer == geometry bptpl`；
  - 每个域 `workspace == reserve_mb×1MiB`、`capacity == raw_mb×1MiB`；
  - **standalone**：`p_kv[0]` 与 `prompt = p_kv/(layers×bptpl)` 整除；`d_kv[0]/(layers×bptpl)` 得日志 `max_tokens_log`，若 `prompts` 给定或从 `d_kv` 反推则核 `d_kv == layers×max_tokens_log×bptpl`；`total == p_kv + d_kv`；`prompts` 给定时再核 `p_kv == layers×prompts×bptpl`；
  - **service**：由 `p_kv[d]/(layers×bptpl)` 反推 `chunk_sizes[d]`（整除）；用 `max_tokens` + `raw_capacities_mib − reserve` tickets 跑 `service_layer_capacities_sd` 得 `counts`，核 `d_kv[d] == counts[d]×bptpl`；`total == p_kv + d_kv`；另核 `Σ p_kv / (layers×bptpl)`（若 prompts 给定时等于 prompt）；
  - 每条 admission 记 `{kind, request_id, domain, ok, mismatches: [...], computed: {...}}`。
- 对每条 rejected 行（若对应 capacity 域存在）：核 `capacity == raw_capacities_mib[domain]×1MiB`、`workspace == reserve_mb×1MiB`、`required_kv` 在仅给 `prompt` 时与 `layers×prompt×bptpl + layers×1×bptpl` 对应（prompt 未知时仅核域/workspace/capacity，`skipped` 记原因）；若有 accepted 行对应同一 request 则不算重复。
- 输出 `{checked, mismatches, skipped, details}`；`mismatches > 0` 时 CLI 退出非零。
- 既有 raw 核对（存在时；不存在 `skipped: missing raw ...`）：
  - `reports/004-cp1-smoke/raw/cp1_coordinator.log`（reserve 6000，raw `8192,6125`，tickets `[2192, 125]`）：standalone 64/128 tokens（p_kv 786432/1572864，d_kv 36864）与 200k 拒绝行（`domain 0`，required 2457612288 = 24×200000×512 + 24×1×512，workspace 6291456000，capacity 8589934592 = 8192 MiB）；
  - `reports/005-e2-dispatch-comparison/raw/cp1_coordinator.log`（reserve 1536，raw `8192,6485`，tickets `[6656, 4949]`）：standalone 4 行（p_kv 1290240/1253376/466944/479232，d_kv 24576 = 24×2×512）；
  - `reports/005-e2-dispatch-comparison/raw/ring_coordinator.log`（reserve 1536，raw `8192,6505`，tickets `[6656, 4969]`）：service 4 行（p_kv `[651264,638976]`/`[626688,626688]`/`[233472,233472]`/`[245760,233472]`，d_kv `[13824,10752]`，total_kv 对应相加）。
- CLI：`capacity-check --coordinator-log <log> --raw-capacity-mb A,B --reserve-mb N [--max-tokens 2] [--prompts 105,102,...] [--out-json ...]`；打印摘要行 `checked=.. mismatches=.. skipped=..`；`mismatches>0` 非零退出。

---

## 3. FR-803 脚本与报告（`scripts/run_e3_capacity_scan.sh` + `reports/008-e3-capacity-scan/`）

### 3.1 脚本

- `set -euo pipefail`；`PHASE=${PHASE:-all}`（`model|probe|analyze|all`）；`SKIP_PROBE=1` 跳过 probe 复用已有 raw；`RAW_DIR=reports/008-e3-capacity-scan/raw`。
- `model`：`python3 -m experiments.bench.cli capacity-scan --raw-capacity-mb ${RAW_CAPACITIES:-8192,6505} --reserve-mb ${RESERVE:-1536} --out-json $RAW_DIR/e3_capacity_scan.json --out-md $RAW_DIR/e3_capacity_scan.md`；对 004/005 raw 日志逐个 `capacity-check` 写 `raw/e3_capacity_checks.json`（缺失日志记 skipped）。
- `probe`（需两域硬件，Mac MPS + laptop CUDA，端口 29810–29812 / 18191，`--dispatch-mode cp1 --scheduling-policy fcfs`，RESERVE=1536）：
  - 启停复用 004/005 方式（远端 `/tmp/hcp-m0.3-src` 或仓库 rsync + 本地 worker0；`GPU_HOST=100.96.154.1`、`MAC_ADDR=100.121.35.138`、`MODEL_DIR=/Users/stark_sim/models/qwen2-0.5b`），`cleanup` trap 杀本地 worker/coordinator 与远端 worker。
  - 启服务后 `GET /workers` → 写 `raw/e3_probe_workers.json`（动态 raw capacity/effective/tickets）。
  - 对 `PROBE_LENGTHS`（默认 `512 1024 2048 4096`，可覆盖，上限 131072）：`gen_prompt`（tokenizer/tiny 或真实 tokenizer，按现有脚本约定）生成恰好 n tokens 的 prompt，`max_tokens=1`，`PROBE_TIMEOUT_S=${PROBE_TIMEOUT_S:-300}`；记录 HTTP code / `finish_reason` / `usage` / `time_total` / trace `prefill_ms`、`decode_ms` / coordinator 准入行 / Mac `ps -o rss=` 与 laptop `nvidia-smi --query-gpu=memory.used`（不可得 `n/a`）/ 服务存活；失败（超时/崩溃/连接失败/non-2xx）→ 记 `failure` 并停止后续档位（不重试、不隐藏）。
  - 可选 `PROBE_CONCURRENCY=2`：同一长度两域各发 1 个 CP=1 请求（互斥域），记录并行墙钟与各自状态。
- `analyze`：若 `raw/e3_probe_workers.json` 存在，用动态 raw capacity 重跑 `capacity-scan` 并标注 `measured_handshake`（另存 `raw/e3_capacity_scan_measured.json`）；合并 model / checks / probe 写 `reports/008-e3-capacity-scan/{cmd.txt,summary.md}`。

### 3.2 报告结构

`reports/008-e3-capacity-scan/summary.md` 必含 5 节：
1. 输入与拓扑快照（commit、日期、动态握手 raw capacity/tickets、几何、reserve、MiB 单位说明）；
2. 容量扫描表（context × CP=1 / CP=2 ring 均分 / CP=2 capacity-aware：逐域 p_kv/d_kv/total/verdict）+ ceilings + 聚合比 + 30k 及以上标「模型级」+ `context_limit=131072` 模型墙标注 + ledger_concurrency；
3. 账本核对表（004/005 raw + probe 日志：文件、checked、mismatches、skipped、细节）；
4. 物理探针表（length × HTTP / finish_reason / prefill ms / decode ms / wall ms / worker0 RSS / laptop GPU used / admission status），失败/超时/崩溃如实记录；
5. 结论摘要（模型级 vs 实测分栏）与诚实边界（spec S4 逐条）。
`raw/` 不入库；`cmd.txt` 记录基线与完整命令/环境。

---

## 4. FR-804 文档口径

- `docs/METRICS.md` 追加 `### 10. E3 容量边界口径（008）`（置于 §9 之后）：容量模型公式与参数来源（`docs/CAPACITY_MODEL.md`）、单位（MiB=1048576、bptpl=512）、tickets/raw 语义、SD decode 账本、账本并发 ≠ 实现并发、三类墙（准入账本 / 模型上下文 131072 / 物理可达）、探针协议与诚实边界。
- 000 `tasks.md` M2.3 注记 008（收尾勾选）。

---

## 5. 验证命令

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
bash -n scripts/run_e3_capacity_scan.sh
PHASE=model bash scripts/run_e3_capacity_scan.sh
PHASE=probe bash scripts/run_e3_capacity_scan.sh     # 需两域硬件/ssh
SKIP_PROBE=1 PHASE=analyze bash scripts/run_e3_capacity_scan.sh
```

---

## 6. 风险与回退

- **Rust 同构偏差**：公式/顺序（最大余数、同分取小域、phase、`ceil` 均分）若与 Rust 有偏差，单测和 raw 日志核对（`mismatches`）会暴露；以 raw 日志（004/005 真实运行）为 ground truth 校准，不改 Rust。
- **raw 日志被清**：004/005 raw 若本地缺失，check 记 `skipped` 不伪造；可用 `PHASE=probe` 新日志补核对。
- **探针硬件不可达**：laptop ssh 不通 / GPU 被占 / MPS 内存不足 → 探针按协议记录 `failure` 与阻塞原因（`summary.md` 诚实边界），不重试刷结果；`PHASE=model` 与 `analyze` 离线仍可交付。
- **长 prompt 生成**：`gen_prompt` 需按 tokenizer 精确产出 n tokens；若 token 数不符 fail-closed 记录实际值。
- **探针超时**：单档 300s 上限，超时记 `failure` 终止后续档位，避免长时间挂起。
- **零 Rust 改动**：发现 Rust 侧真 bug 只记录并另开规格。
- **回退**：删除 `capacity.py`/`test_capacity.py`/脚本/报告与文档段落即可；既有 115 tests 不受影响。
