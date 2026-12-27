# 第 6 章 实验评测（E1–E7）

本章逐一报告 E0–E7 的设置、结果表与边界（每节统一「设置 → 结果表 → 边界」结构）。全部数值取自对应报告 `reports/<id>/summary.md` 与 `docs/thesis/claims.md`（C-01..C-20），并标明四级来源：**measured**（实测）/ **simulator**（离散事件仿真）/ **model-level**（容量、带宽线性模型或单测级模型推导）/ **archive**（归档，仅作边界引用）。模型级与实测分表呈现，仿真与实测分表呈现；单次运行（n=1）只报观测值，不作显著性声明。

## 6.1 E1 正确性与 fail-closed

### 6.1.1 设置

- **E0 最小复现**（C-01，`reports/m0.3-two-domain-smoke/summary.md`，commit `9721aa9`，measured）：Coordinator + Worker0 位于 Mac（MPS，8192 MiB），Worker1 位于 laptop（RTX 4060 Laptop，CUDA，握手 6633 MiB），经 Tailscale 互连；模型 Qwen2-0.5B（24 层）；负载 1 条 prompt、`SEQ_LEN=256`、`MAX_NEW_TOKENS=3`；reserve 1536 MiB → tickets `[6656, 5097]` MiB。结果：exit 0，生成 `" the lazy dog"`，3 次 Decode 命令依次下发 token `279, 15678, 5562`。
- **G1 两域 ring vs 单机 golden**（C-02，`reports/003-scheduler-v1-smoke/summary.md`，commit `85873f2`，measured）：golden 为单机 Mac MPS（1 domain）；两域为 Mac MPS domain0（8192 MiB）+ laptop CUDA domain1（握手 6605 MiB），reserve 1536 → tickets `[6656, 5069]` MiB；prompt 为 10 tokens 短句，`temperature=0.0`、`max_tokens=3`。golden 生成 `" The lazy dog"`，两域生成 `" The dog is"`；两边 `logits_1.bin` 形状一致（vocab 151936 × 3 chunks）。
- **G3 CP=1 vs 单机 golden**（C-03，`reports/004-cp1-smoke/summary.md`，commit `3f2b5cd`，measured）：CP=1 把请求落到 domain 0（meta：`mode=cp1 domain=0 domains=1 layers=24 prompt_tokens=10 prefill_argmax=576`），导出 `prefill_last_logits.f32le`（607744 B）；golden 与 CP=1 在同 Mac MPS 后端上比较，仅 prefill step 0。
- **超容量 fail-closed 拒绝**（C-20，004）：CP=1 臂下 200000-token 请求入队探测即拒；adaptive 臂下 250000-token 请求双路径不可容亦拒。为在 axum 默认 2 MiB JSON body 上限内触发边界（200k body 0.90 MB、250k body 1.13 MB），004 冒烟把 `--activation-reserve-mb` 临时设为 6000（握手 domain1 各臂 6107–6605 MiB → tickets `[2192, 105]`～`[2192, 605]`），生产默认 1536 未改。
- **模型级准入单测（G2，003，model-level）**：M0.3 实测握手容量 raw `[8192, 6633]` MiB、reserve 1536 → tickets `[6656, 5097]`；`prompt_tokens=30000`、`max_tokens=20`、capacity-aware 拆分 `chunks=[16990, 13010]`；Qwen2-0.5B `total_kv=[208912384, 159973376]`、Qwen2.5-7B `total_kv=[974923776, 746543104]` 均 ≤ 各自容量 → 接受（不是 30k 物理 run）。

### 6.1.2 结果表

**表 6-1　G1 / G3 logits 对比（measured）**

| 对照 | step | max\|Δ\| | mean\|Δ\| | argmax（golden / 被测） | argmax 一致 | golden top1–top2 margin |
|---|---|---|---|---|---|---|
| G1 两域 ring | 0（prefill 末 token） | 0.25 | 0.0385896 | 576 / 576 | 是 | 1.625 |
| G1 两域 ring | 1 | 0.46875 | 0.0695305 | 15678 / 5562 | 否 | 0.125 |
| G1 两域 ring | 2 | 12.84375 | 2.0650777 | 5562 / 374 | 否 | 6.4375 |
| G3 CP=1 | 0（prefill 末 token） | 0.0 | 0.0 | 576 / 576 | 是 | 1.625 |

G1 汇总：`all_argmax_equal=false`，`worst_max|Δ|=12.84375`，`min_margin_a=0.125`，`mean_margin_a=2.72917`，`noise/margin=102.8`。G3 汇总：`all_argmax_equal=true`，`worst_max|Δ|=0.0`，`noise/margin=0`。

**表 6-2　超容量 fail-closed 拒绝（measured）**

| 场景（报告） | 请求（prompt/max_tokens） | 拒绝文案 | 账本 / 计数 |
|---|---|---|---|
| 003 HTTP 冒烟（capacity-greedy，reserve 5600） | 200000 / 1 | `[error: capacity: domain 1 required_kv_bytes=1228803072 workspace_bytes=5872025600 capacity_bytes=6820986880]` | `rejected_requests=1`、`groups_rejected=1`；trace id3 `rejected`（rejected at 1441） |
| 004 cp1 臂（reserve 6000） | 200000 / 1（0.183 s 返回） | `[error: capacity: no single domain fits request: KV admission domain 0: active=0 + required_kv=2457612288 + workspace=6291456000 > capacity=8589934592 bytes]` | `groups_rejected=1`；trace id3 `rejected` |
| 004 ring 臂（reserve 6000） | 200000 / 1（0.194 s 返回） | `[error: capacity: domain 1 required_kv_bytes=1228800512 workspace_bytes=6291456000 capacity_bytes=6403653632]` | 同上 |
| 004 adaptive 臂（`--capacity-aware`，reserve 6000） | 250000 / 1（0.221 s 返回） | `[error: capacity: domain 0 required_kv_bytes=2407523840 workspace_bytes=6291456000 capacity_bytes=8589934592]` | trace id3 `rejected`（rejected at 5862） |

003 冒烟的三请求结果：short_a（256/3）→ `" the lazy dog"`；short_b（64/3）→ `" jumps over the"`；overcap 拒绝。`GET /workers` 显示 domain0 `8192 → effective 2592 mps`、domain1 `6505 → effective 905 cuda`；`/metrics` 为 `total_requests=3, completed_requests=3, failed_requests=0, rejected_requests=1, groups_formed=2, groups_released=2, groups_rejected=1`。

**表 6-3　CP=1 并发与 ring 对照（004，measured）**

| 臂 | 请求 | client wall | 并发结构 | ring 命令 / `[ring_attention]` |
|---|---|---|---|---|
| cp1 | short_a 64/3 | 2.951 s | 两短请求并发（trace id1/id2 prefill_accepted 为 597/598 ms 配对，first_token 同 2726，completed 同 3547）；worker 各 `StandalonePrefill` 1、`StandaloneDecode` 2 | Prefill 0 / `[ring_attention]` 0 |
| cp1 | short_b 128/3 | 2.950 s | 同上；sum = 5.901 s，**wall = 2993.2 ms ≈ max 2.951 s** | 同上 |
| ring | short_a 64/3 | 74.036 s | 串行化（id1 formed 1745，completed 73464；id2 formed 47780，completed 75780）；cp_degree=2、hops 24/48 | Prefill 各 2 / `[ring_attention]` 各 96 |
| ring | short_b 128/3 | 71.721 s | 同上；sum = 145.756 s，**wall = 74092.6 ms ≈ 24.8× cp1** | 同上 |
| adaptive | short_a 64/3 | 3.684 s | 两短请求并发（id1/id2 formed 同 3518，completed 同 5589）；无 ring 回退 | Prefill 0 / `[ring_attention]` 0 |
| adaptive | short_b 128/3 | 3.685 s | 同上；sum = 7.369 s，wall = 3737.2 ms | 同上 |

补充（004，measured）：cp1 臂二短请求 `prefill_hops=0 / decode_hops=0 / cp_degree=1`，trace id1 账本 `reserved [823296, 0]`、id2 `[0, 1609728]`（单域）；ring 臂 id1 `[821760, 787968]`、id2 `[428544, 394752]`（双域冻结 decode 账本）；adaptive 模型级单测（raw `[8192, 6505]`，reserve 6000 → tickets `[2192, 505]`）：64-token → `(Admissible, Cp1{domain:0})`；200000 → capacity-aware 分片 `[162551, 37449]`、`total_kv=[1997446656, 460177920]` → `(Admissible, Ring)`；250000 → `(Reject, "capacity: domain ... required_kv_bytes=.../capacity_bytes=...")`；阈值推导：Mac ticket 2192 MiB 时整环可容纳需 laptop ≥ 6152 MiB。

### 6.1.3 边界

1. **G1 不是 bitwise gate**：单 prompt、greedy、3 步。step 0（prefill 末 token logits）在 MPS 单域与 MPS+CUDA 两域 ring 之间 max|Δ|=0.25 < margin 1.625，argmax 一致（576）；step 1 的 golden margin 仅 0.125，小于跨后端差 0.46875，属近并列翻转（15678 → 5562）；step 2 的 12.84375 差异来自自回归输入已不同（golden 走 `" lazy"` 分支、两域走 `" dog"` 分支），不再同输入比较。数值差异符合 MPS vs CUDA（bf16 算子顺序不同）的预期，但不作为严格 bitwise 等价证明。
2. **G3 范围更窄**：仅 prefill step 0、同 Mac MPS 后端、单 prompt（10 tokens），非全局 bitwise gate。
3. **容量动态与 reserve 调整**：laptop 握手容量在 6107–6605 MiB 间随空闲显存波动（003 为 6505 / 6605，M0.3 为 6633）；reserve 5600 / 6000 只为在 2 MiB body 上限内触发拒绝，生产默认 1536 未改。
4. **HTTP 拒绝协议**：HTTP 仍返回 200，`finish_reason="error"`、`choices[0].text="[error: <reason>]"`、usage 0；`completed_requests` 含被拒请求（既有语义），拒绝另计 `rejected_requests` 与 `groups_rejected`；被拒 trace 的 `cp_degree` 为默认值 2（单域臂实际为 1）；`max_tokens=1` 时服务端 `completion_tokens=2`、返回 `" The lazy"`（004）。
5. **trace 时间语义**：`group_formed_elapsed_ms` 取调度迭代开始时的 `now_ms`（在阻塞 prefill 之前捕获），`prefill_accepted_elapsed_ms` 在 prefill 完成后，故前者小于后者属预期。
6. **200k ring 回退未物理 run**：adaptive 对 200000 的 `(Admissible, Ring)` 仅是模型级单测结论，未在两域慢链路上物理执行；G2 30k 亦为模型级。
7. **raw 不入库**：`reports/**/raw/` 被 `.gitignore` 忽略，入库的是 `summary.md` 与 `cmd.txt`。

## 6.2 E2 调度策略对照

### 6.2.1 设置

`reports/005-e2-dispatch-comparison/summary.md`（commit `9e37128`，measured；commit `a456d6b`，`git diff 3f2b5cd..a456d6b -- rust/` 为空，`cargo test --lib` 261 passed；2026-12-25 15:54:59–15:57:49）。同一 trace（seed=7，4 请求）分别驱动三臂：**ring**（固定 2 域 CP=2）、**cp1**（全 CP=1）、**adaptive**（`--capacity-aware`，短请求 CP=1、长请求超单域时 ring 回退）。三臂握手 domain1 分别为 6505 / 6485 / 6325 MiB。

**表 6-4　E2 同步 trace（measured）**

| request_id | kind | prompt_tokens | max_output_tokens | arrival_ms | SLO（ttft_ms / tpot_ms） |
|---|---|---|---|---|---|
| r00000 | long | 105 | 2 | 0 | 5000 / 1000 |
| r00001 | long | 102 | 2 | 1052 | 5000 / 1000 |
| r00002 | short | 38 | 2 | 1927 | — |
| r00003 | short | 39 | 2 | 2017 | — |

每臂 planned 4 / dispatched 4 / not_sent 0 / driver_errors 0 / coord_ids 4；4 条 HTTP 200、`finish_reason=length`、`usage.completion_tokens=2`；三臂 `/metrics` 相同：`total=4, completed=4, failed=0, rejected=0, groups_formed=4, groups_released=4, groups_rejected=0`。

### 6.2.2 结果表

**表 6-5　三臂指标对照（bench-metrics-v0；measured）**

| 指标 | ring | cp1 | adaptive |
|---|---|---|---|
| goodput_per_s | 0.020 | 0.555 | 0.875 |
| slo_met / slo_violated | 2 / 2 | 3 / 1 | 4 / 0 |
| TTFT p50（ms） | 39460.000 | 1570.000 | 934.000 |
| TTFT p99（ms） | 60576.340 | 3176.490 | 1522.300 |
| TPOT p50（ms） | 2879.000 | 679.500 | 531.000 |
| TPOT p99（ms） | 3636.740 | 1450.210 | 1967.270 |
| window_ms | 100379 | 5406 | 4569 |
| bench-event-v1（matched / skipped） | 16（4 / 0） | 16（4 / 0） | 16（4 / 0） |

ring 的 window 约为 cp1 的 18.6×、约为 adaptive 的 22.0×（100379 / 5406 ≈ 18.6；100379 / 4569 ≈ 22.0）。

![图 6-1 E2 三臂 goodput 对照](../figures/fig-6-1-e2-goodput.svg)

**图 6-1　E2 三臂 goodput 对照（数据源：`reports/005-e2-dispatch-comparison/summary.md` §3，measured；单次 n=1，三臂多因素并列非因果）**

![图 6-2 E2 三臂 TTFT p50 / p99](../figures/fig-6-2-e2-ttft.svg)

**图 6-2　E2 三臂 TTFT p50 / p99（数据源：`reports/005-e2-dispatch-comparison/summary.md` §3，measured；对数纵轴；n=1）**

**表 6-6　逐请求 TTFT / TPOT（coordinator trace 推导，measured）**

| 臂 | r00000（TTFT / TPOT） | r00001 | r00002 | r00003 | SLO 违背 |
|---|---|---|---|---|---|
| ring | 33497 / 3647.0 | 31278 / 2453.0 | 45423 / 3305.0 | 61045 / 2188.0 | 2（r00000、r00001：ttft 与 tpot 均超） |
| cp1 | 1705 / 387.0 | 942 / 1465.0 | 1435 / 972.0 | 3222 / 92.0 | 1（r00001：tpot 1465 > 1000） |
| adaptive | 950 / 153.0 | 918 / 99.0 | 449 / 2000.0 | 1540 / 909.0 | 0（4/4 met） |

（单位 ms；short 请求无 SLO，按 metrics 语义 finished 即计 `slo_met`。）client 侧 wall（s）：ring 37161.5 / 69835.4 / 83958.1 / 98373.5；cp1 2101.4 / 3453.1 / 2578.0 / 3395.0；adaptive 1111.4 / 1070.9 / 2647.4 / 2557.5。

**结构对照（C-06，measured）**：adaptive 4/4 请求 `cp_degree=1`、hops 0/0、`[ring_attention]` 行 0、ring Prefill 0、无 ring 回退；placement d0 为 r00000 / r00001 / r00002，d1 为 r00003；worker 日志 `StandalonePrefill` 3/1、`StandaloneDecode` 3/1。cp1 臂同构（placement d0 为 r00000 / r00001 / r00003、d1 为 r00002；两短请求同批 formed 3880 并发）。ring 臂 4/4 `cp_degree=2`、hops 24/24、`[ring_attention]` 0/192/192、ring Prefill 4/4，全部串行化（r00001 formed 38675，r00003 formed 87404）。

**事件映射与复现（C-18）**：三臂各产出 16 条 `bench-event-v1` 事件（matched 4 / skipped 0），全部通过 `validate_event`；时钟对齐 offset 分别为 −1529 / −1788 / −1398 ms；映射 `arrival` ← enqueued、`admitted` ← group_formed、`first_token` ← prefill_accepted、`finished` ← completed、`output_tokens=2`；因 trace 无独立 prefill/decode 阶段坐标与线上字节，**不发** `prefill_start`/`prefill_end`/`decode_start`/`decode_end`，`bytes_in`/`bytes_out`/`peak_mem_mb`/`inject_count` 一律 `n/a`；notes：`ttft_excluded=0, tpot_excluded=0, unmatched_events=0`。

### 6.2.3 边界

1. 两域下 ring ≡ 固定 CP=2，并非「弹性」；adaptive 的 ring 回退仅由 004 的模型级单测支撑（本 trace 4 请求均在单域内可容，未触发回退）。
2. adaptive 与 cp1 结构性决策完全一致（4/4 CP=1、hops 0/0、`[ring_attention]` 0 行）；单次 goodput 差（0.875 vs 0.555）来自运行顺序 / 预热、并发配对（cp1 中 r00001 与 r00002 同批、adaptive 中 r00002 与 r00003 同批）与容量抖动（握手 6485 vs 6325），**不能据此宣称 adaptive 更快**，也不能归因于调度策略。
3. ring 臂受 Tailscale 中继 0.1–0.2 MB/s 拖累（大量时间在 Phase 2 recv 等待），其 18.6× / 22.0× 延迟差是链路产物而非 ring 算法的固有开销——开销分解见 6.4。
4. 单 trace、单次运行（n=1），无重复、无置信区间、无统计显著性；TTFT 的 arrival 取 coordinator 入队时刻（入队前等待不计入 TTFT）；short 请求无 SLO 按 metrics 语义计 met，故 goodput 分子含 2 条 short。
5. 范围：Qwen2-0.5B、两域、4 请求；结论只覆盖「同一被测对象、同一口径下的可对照」。

## 6.3 E3 容量边界

### 6.3.1 设置

`reports/008-e3-capacity-scan/summary.md`（commit `58896cc`，model-level + measured；基线 `fd9cd8c`，零 Rust）。拓扑：Mac MPS worker0 + laptop RTX 4060 CUDA worker1；Qwen2-0.5B 几何（24 层、14 heads、2 kv_heads、head_dim 64、bf16）→ bptpl 512 B/token/层、12288 B/token；默认握手 raw `[8192, 6505]` MiB、reserve 1536 → tickets `[6,656, 4,969]` MiB；`context_limit` 131072；动态握手样本 raw `[8,192, 6,587]` → effective `[6,656, 5,051]` MiB。三项工作：① 准入扫描 14 档 prompt tokens（1,024 … 1,048,576），对 CP=1 / ring 均分 / ring capacity-aware 分别判定（30,000 以上标「模型级」，200,000 以上标「超模型上下文墙」）；② 账本核对：用 Python 容量模型逐行复算 5 份真实 coordinator 日志（004-cp1 4 条 + 005-cp1 5 条 + 005-ring 5 条 + 005-adaptive 5 条 + probe 8 条 = 27 条，`mismatches=0, skipped=0, unparsed=0`）；③ 物理探针：两域 CP=1、`max_tokens=1`、timeout 420 s、reserve 1536、端口 18191、握手 raw `[8,192, 6,587]`，7 档 512–32768 tokens 顺序扫描。

### 6.3.2 结果表

**表 6-7　准入 ceilings（model-level）**

| 变体 | domain0 ceiling（tokens） | 相对 CP=1 | 备注 |
|---|---|---|---|
| CP=1（domain 0 预算 6,979,321,856 B） | 567,977 | 1.0000× | domain1 单独天花板 424,020（预算 5,210,374,144 B） |
| ring 均分 | 848,041 | 1.4931× | decode counts `[14, 10]` |
| ring capacity-aware | 991,998 | 1.7465× | aggregate_budget 12,189,696,000 B；14 档中 600,000 accepted、1,048,576 rejected（domain 0） |
| 动态握手重算（effective `[6,656, 5,051]`） | CP=1 567,977 / 均分 862,037 / aware 998,996 | 1.7589× | 仅账本重算，非重新物理探针 |

14 档扫描摘要：1,024 / 2,048 / … / 300,000 / 524,288 在 CP=1 下均 accepted（524,288 时 `total=6,442,463,232 B`）；600,000 时 CP=1 rejected（domain 0），ring 均分（分片 `[300,000, 300,000]`）与 ring aware（分片 `[343,535, 256,465]`）accepted；1,048,576 时三者全 rejected（CP=1 domain 0；均分 domain 1；aware domain 0，分片 `[600,372, 448,204]`）。CP=1 的 1,024 档明细：`p_kv 12,582,912 + d_kv 12,288 = total 12,595,200 B`。

![图 6-3 E3 准入 ceilings：静态模型 vs 动态握手](../figures/fig-6-3-e3-ceilings.svg)

**图 6-3　E3 准入 ceilings：静态模型 vs 动态握手（数据源：`reports/008-e3-capacity-scan/summary.md` §2.5/§2.6，model-level；虚线为模型上下文墙 context_limit=131072；20 万 tokens 以上无物理实测）**

**表 6-8　账本核对与物理探针（measured）**

| prompt tokens | prefill（ms） | decode（ms） | wall（ms） | 结果 |
|---|---|---|---|---|
| 512 | 5183.0 | 196.0 | 5393.4 | ok（admission accepted d0） |
| 1024 | 8745.0 | 131.0 | 8879.8 | ok |
| 2048 | 17444.0 | 204.0 | 17652.2 | ok |
| 4096 | 34898.0 | 352.0 | 35267.9 | ok |
| 8192 | 71465.0 | 1990.0 | 73498.8 | ok |
| 16384 | 160591.0 | 479.0 | 161144.5 | ok |
| 32768 | 358898.0 | 873.0 | 359831.3 | ok |

账本核对：27 条复算 `mismatches=0`。**三类墙**：准入账本墙（~567,977 / ~991,998 tokens）≫ 模型上下文墙 131072 ≫ 物理可达墙 32,768。对 Qwen2-0.5B，真实绑定约束是模型上下文 131072，而非准入账本；`beyond_model_context=true` 只表示账本可容，不代表模型可处理。

### 6.3.3 边界

1. 表 6-7 为**模型级准入账本**结论，不是 30k+ 物理 run；探针最高止于 32,768（单次顺序扫描、两域 CP=1、`max_tokens=1`），以上均为模型口径。
2. 账本核对是 Python 容量模型对真实 coordinator 日志的逐行复算（27/27 一致），证明实现与模型同构，而非产生新的性能证据。
3. 动态握手释放的容量在 6325–6505 MiB 间波动（008 样例 6505、6587）；表 6-7 已给出动态握手重算列，但未重跑物理探针。
4. 「账本并发」是冻结 decode 账本下的最大可并发数推导，不是实现层并发；无统计显著性、无限速注入、无抢占。
5. 探针失败即停、不重试、不隐藏；零 Rust 改动；raw 不入库。

## 6.4 E4 开销分解与带宽敏感

### 6.4.1 设置

`reports/006-e4-overhead-bandwidth/summary.md`（commit `7dd8ee0`，measured + model-level；commit `16505edb`）。输入为 005 ring 臂 raw（coordinator trace、worker 日志、cp1_trace）；Qwen2-0.5B 几何：bptpl 512 B/token/层（2 elem × 2 kv_heads × 64 head_dim），GQA group 14/2 = 7，24 层 → 展开 wire 3584 B/token/层。分析项：逐请求 phase breakdown、worker recv/compute 分解、GQA wire check（8/8 worker-request 逐 block 核对）、带宽标定（`(bytes×micro_blocks, recv_ms×micro_blocks)` 点集做过原点最小二乘，单位 kB/s = 10³ B/s）、crossover 与带宽扫描（线性模型口径）。cp1 prefill 对照来自 E2 cp1 臂。

### 6.4.2 结果表

**表 6-9　逐请求 phase breakdown（measured，ms）**

| request | prompt | admit | prefill | decode | total |
|---|---|---|---|---|---|
| r00000 | 105 | 2 | 33495 | 3647 | 37144 |
| r00001 | 102 | 1 | 31277 | 2453 | 33731 |
| r00002 | 38 | 33731 | 11692 | 3305 | 48728 |
| r00003 | 39 | 48729 | 12316 | 2188 | 63233 |

（r00002 / r00003 的 admit 含前序请求的 ring 排队。）

**表 6-10　worker comm vs compute（measured）**

| worker / request | bytes_recv_total | recv_ms_total | compute_ms_total | recv−compute（ms） | compute share |
|---|---|---|---|---|---|
| w0 r1 | 4472832 | 29187.97 | 37.02 | 788.438 | 0.001267 |
| w0 r2 | 4386816 | 28457.56 | 42.29 | 672.915 | 0.001484 |
| w0 r3 | 1634304 | 8865.97 | 58.83 | 150.705 | 0.006592 |
| w0 r4 | 1634304 | 10072.51 | 46.62 | 216.056 | 0.004607 |
| w1 r1 | 4558848 | 31610.98 | 69.89 | 452.296 | 0.002206 |
| w1 r2 | 4386816 | 29644.42 | 56.2 | 527.481 | 0.001892 |
| w1 r3 | 1634304 | 10627.92 | 64.32 | 165.235 | 0.006016 |
| w1 r4 | 1720320 | 11095.64 | 65.16 | 170.283 | 0.005838 |

逐层分布：单层 recv 中位数从 1224.95 ms（w0 r1）到 416.325 ms（w0 r4），compute 中位数 1.205–2.705 ms；阶段合计 recv/compute 为 150.705–788.438 ms、compute share 仅 0.001267–0.006592（0.13%–0.66%）。**GQA wire（measured）**：8/8 `expanded_matches=True`，`observed_expansion=7.0`；inferred peer tokens w0 为 52/51/19/19、w1 为 53/51/19/20，`peer_tokens_sum` 105/102/38/39 全部 matches；observed bytes 即表 6-10 `bytes_recv_total`，对应紧凑模型 bytes 638976 / 626688 / 233472 / 233472 / 651264 / 626688 / 233472 / 245760（412B/token/层 × 7 组 × 24 层）。即：**512 B/token/层 的 KV 在展开 wire 上是 3584 B/token/层（7× 膨胀）**。

**带宽标定与 crossover（标定点为 measured，外推为 model-level）**

| 项 | 值 |
|---|---|
| 标定点数 n | 186 |
| 有效带宽 kbytes_per_s | 145.438 |
| aggregate / median_point | 147.661 / 148.6 |
| points_min / points_max | 67.513 / 18636800.0 |
| mean_abs_rel_err / max_abs_rel_err | 690.179182 / 128141.16426 |
| excluded_non_positive_samples | 6 |

**表 6-11　crossover（模型口径，kB/s；低于该带宽 CP=1 更快）**

| request | prompt | 瓶颈 worker | bytes_total | compact bytes | compute_ms | cp1_prefill_ms | crossover 展开 | crossover 紧凑 |
|---|---|---|---|---|---|---|---|---|
| r00000 | 105 | w1 | 4558848 | 651264 | 69.89 | 1704 | 2789.805 | 398.544 |
| r00001 | 102 | w0 | 4386816 | 626688 | 42.29 | 942 | 4875.811 | 696.544 |
| r00002 | 38 | w0 | 1634304 | 233472 | 58.83 | 1435 | 1187.574 | 169.653 |
| r00003 | 39 | w1 | 1720320 | 245760 | 65.16 | 815 | 2294.249 | 327.75 |

范围：展开 wire **1187.574–4875.811 kB/s**，紧凑 wire **169.653–696.544 kB/s**。实测有效带宽 145.438 kB/s 低于全部 crossover 下界——当前跨机 Tailscale 链路上 ring 必然慢于同机 CP=1。带宽扫描（4 请求 × 8 档 50–100000 kB/s，模型口径）示例：r00000 在 50 kB/s 时展开/紧凑 prefill 预测 91246.85 / 13095.17 ms，在 100000 kB/s 时 115.478 / 76.403 ms。

![图 6-4 E4 逐请求 crossover 带宽](../figures/fig-6-4-e4-crossover.svg)

**图 6-4　E4 逐请求 crossover 带宽（数据源：`reports/006-e4-overhead-bandwidth/summary.md`，model-level；展开与紧凑两种 wire 口径；实测有效带宽 145.438 kB/s 低于全部 crossover 下界）**

### 6.4.3 边界

1. **crossover 与带宽扫描是模型口径**：对实测 (bytes, recv_ms) 点做过原点最小二乘标定后线性外推，不是物理限速注入实验；标定样本仅 1 次 ring run。
2. **紧凑 wire 未在协议实施（零 Rust）**：compact bytes 为 512 = 3584 / 7 的模型推导；decode 字节模型同属推导。
3. 过原点最小二乘把 `avg recv=0.00 ms` 的舍入层剔除并计数（`excluded_non_positive_samples=6`）；表 6-9 后序请求的 admit 含 ring 排队并非纯准入耗时。
4. 表 6-10 的 compute 为 worker 侧前向计算，不含网络栈；recv 主导（share ≤ 0.66%）是「慢在链路、不在算力」的直接量化依据。
5. 只有 1 次 ring run、4 请求、2 域、Qwen2-0.5B；不外推到其他模型深度或带宽未被测量的链路。

## 6.5 E5 同构基线

### 6.5.1 设置

`reports/009-e5-homogeneous-baseline/summary.md`（commit `6ed481b`，measured；基线 `797a108`，零 Rust）。三项工作：① 后端可达性审计（`captured_at=2026-12-25T10:05:17Z`，`repo_commit=cd1decb`），对 4 类后端逐主机 smoke；② 最强单域同构基线：white RTX 4090（`white-cuda:0`，CP=1，domains=1，bf16，Qwen2-0.5B），与 E2 完全相同的 trace（seed=7，`matches_005_default_trace=True`），容量 22406 MiB、effective 20870 MiB；③ 同构多卡 TP（FR-903）：sd-1 / sd-2 与 a100-4x 探测（`checked_at=2026-12-25T10:31:10Z`，不重试）。同负载并列：将 E5 单域 4090 与 E2 三臂（cp1 / ring / adaptive）并列，仅作描述性对照。

### 6.5.2 结果表

**表 6-12　后端可达性审计（measured）**

| 主机 | 后端 | 设备 | 状态 | 证据 |
|---|---|---|---|---|
| local-mac | mps | Apple arm64 | restored | macOS 27.4 |
| white | cuda | RTX 4090（24564 MiB） | restored | smoke ok **4439 ms**（git_head 0918477） |
| laptop | cuda | RTX 4060 Laptop（8188 MiB） | restored | smoke ok **3908 ms**（git_head 717a8e0） |
| pearl | hip | RX 9060 XT（gfx1200） | restored | smoke ok **6963 ms**（git_head 0918477） |
| sd-1 / sd-2 | cuda | 4×4080 SUPER | blocked:ssh_timeout | 100.64.0.93 / 100.64.0.94 |
| a100-4x | cuda | 4×A100-SXM4（仅 7B） | blocked:ssh_auth | model_0_5b=false |
| npu | npu | 无主机 | archived | — |

`restored_backends=['cuda','hip','mps']`、`three_of_four=True`（3/4 后端 restored）；`archived_evidence` 36 条。归档边界：`docs/A100_VALIDATION_REPORT.md`（2026-06-13，4×A100 7B 单节点与 4-domain ring）仅为历史归档，不进入实测表格。

**表 6-13　E5 单域同构基线（white RTX 4090，measured）**

| 指标 | 值 |
|---|---|
| completed / failed / rejected | 4 / 0 / 0（long_accepted 2/2，long_finished 2） |
| goodput_per_s | **1.9259** |
| TTFT p50 / p99（ms） | **24.50** / **186.14**（mean 64.75，p90 142.40） |
| TPOT p50 / p99（ms） | **13.00** / **20.76**（mean 15.00，p90 18.60） |
| slo_met | 4/4 |
| window_ms | **2077** |
| 容量 | capacity **22406** MiB / effective **20870** MiB（reserve 1536） |
| `/metrics` | total 4, completed 4, failed 0, rejected 0, groups_formed 4, groups_released 4, groups_rejected 0 |

**表 6-14　同负载描述性并列（measured，n=1；硬件与拓扑不同，非因果）**

| 臂（来源） | goodput/s | TTFT p50 | TTFT p99 | TPOT p50 | slo_met | window_ms |
|---|---|---|---|---|---|---|
| E5 single（white 4090，009） | 1.9259 | 24.50 | 186.14 | 13.00 | 4/4 | 2077 |
| E2 cp1（005） | 0.5549 | 1570.00 | 3176.49 | 679.50 | 3/4 | 5406 |
| E2 ring（005） | 0.0199 | 39460.00 | 60576.34 | 2879.00 | 2/4 | 100379 |
| E2 adaptive（005） | 0.8755 | 934.00 | 1522.30 | 531.00 | 4/4 | 4569 |

### 6.5.3 边界

1. 表 6-14 的各臂同负载、同模型、同精度（bf16），但**硬件与拓扑不同**（单张 4090 vs 跨机 MPS+CUDA vs 跨机两域），仅为描述性并列，不能推出「同构一定优于异构」或任何因果结论；单次 n=1，无显著性。
2. 同构多卡 TP 被环境阻塞（sd-1 / sd-2 ssh_timeout，a100-4x ssh_auth），未重试；A100 报告仅作 archive 级边界引用；NPU 无主机仅归档。
3. 仅 3/4 后端 restored，且仅 Qwen2-0.5B 物理模型；white 运行前同步到 c144473 重建 release；laptop 回退路径在开发期验证可用（raw 仅保留 white）。
4. 容量口径差异：white 为 22406 / 20870 MiB，与 005 两域各臂（6485 / 6325 等）不可比；`single_4090` 在 E7 中作为同源自洽校准对象（`self_consistency=true`），不是样本外精度。
5. E5 的可复跑入口为 `scripts/run_e5_homogeneous_baseline.sh`（`PHASE=audit|smoke|single|homog|analyze|all`），raw 不入库。

## 6.6 E6 RL 调度

### 6.6.1 设置

`reports/007-rl-scheduling/summary.md`（commit `04837ce`，measured；`data_source=measured:e6-rl`；raw audit commit `fd14cae`、三臂 raw commit `2db7fc86…`）。任务：两位内加法 `small_add` [0,20]（prompt 模板 ``Compute {a} + {b}. Reply with the integer only.``，reward 规则「最后一个整数 == a + b」）。**环境审计**（`rl-audit-v0`，2026-12-25T11:56:04Z）：4/4 主机 restored——white（RTX 4090 24564 MiB，`learner_ready=true`）、laptop（4060 8188 MiB，仅 rollout，`peft=ERR`）、local-mac（`mlx_lm 0.32.2`）、pearl（HIP 候选未用）；smoke 各 `3 + 5 = 8` ok；**可学习性探针**：`two_digit_add` [10,99] 0/32、`small_add` 7/32 = 0.21875（chosen）、`single_digit_add` [0,9] 14/32 = 0.4375，`signal=true`；train_n=64、eval_n=32、seed=7；`model_1_5b=not_available`。统一超参：steps=16、prompts_per_step=16、group_size=4、samples_per_step=64、max_new_tokens=8、temperature=0.8、top_p=0.95、eval_every=4；LoRA `rl-lora-v0`（手写 torch，无 peft）：r=8、alpha=16、targets=q/k/v/o、lr=0.0001；GRPO-lite；模型 Qwen2-0.5B。

**三臂**：
- **A** `A_co_located_homo`：white 同机同卡 co-located 串行（rollout 与 learner 顺序执行），`max_staleness=0`、`prompts_per_lease=16`；
- **B** `B_decoupled_homo`：white learner + laptop CUDA rollout 单 lane（ssh），`max_staleness=2`、`prompts_per_lease=4`；laptop 无 peft，用手写 LoRA 注入；
- **C** `C_decoupled_hetero`：learner 同 B；rollout 池 = laptop CUDA + local-mac MPS（MLX），`rollout_lanes=2`、`max_staleness=2`、`backlog_limit_samples=128`。

### 6.6.2 结果表

**表 6-15　三臂主指标（measured）**

| 指标 | A 同机同构串行 | B 解耦同构单 lane | C 解耦异构两 lane |
|---|---|---|---|
| finished | 1024 | 1024 | 1024 |
| accepted / discarded | 1024 / 0 | 1024 / 0 | 976 / 48 |
| samples_per_s | **13.7894** | **0.7603** | **1.773** |
| learner busy_ms | 1010 | 584309 | 538905 |
| learner utilization | **0.0136** | **0.4338** | **0.979** |
| window_ms | **74260** | **1346904** | **550465** |
| staleness mean / p50 / p90 / max | 0 / 0 / 0 / 0 | 0.4688 / 0 / 1 / 1 | 1.6721 / 2 / 2 / 2 |
| staleness 直方图 lag0 / lag1 / lag2 | 1024 / 0 / 0 | **544 / 480 / 0** | **64 / 192 / 720** |
| eval initial → final | 0.21875 → 0.8125 | 0.21875 → 0.8125 | 0.21875 → 0.8125 |

派生对比：samples_per_s 排序 A 13.7894 > C 1.773 > B 0.7603（A/B = 18.14×、A/C = 7.78×、B/C = 0.43×、C/B = 2.33×）；learner 利用率排序 C 0.979 > B 0.4338 > A 0.0136；window 排序 A 74260 < C 550465 < B 1346904 ms。

![图 6-5 E6 三臂 samples_per_s](../figures/fig-6-5-e6-throughput.svg)

**图 6-5　E6 三臂 samples_per_s（数据源：`reports/007-rl-scheduling/summary.md` §3.1，measured；learner_utilization A 0.0136 / B 0.4338 / C 0.979 见表 6-15；单 seed n=1）**

![图 6-6 E6 staleness 直方图](../figures/fig-6-6-e6-staleness.svg)

**图 6-6　E6 staleness 直方图（数据源：`reports/007-rl-scheduling/summary.md` §3.2，measured；按 lag 统计 consumed 样本；C 另丢弃 lag 3 × 48 条，未计入）**

**表 6-16　事件流与重放（rl-event-v0，measured）**

| 臂 | 行数 | lease_grant / release | rollout_start / finish | sample_discard_stale | learner_step_start / finish | version_publish |
|---|---|---|---|---|---|---|
| A | 2128 | 16 / 16 | 1024 / 1024 | 0 | 16 / 16 | 16 |
| B | 2224 | 64 / 64 | 1024 / 1024 | 0 | 16 / 16 | 16 |
| C | 2272 | 64 / 64 | 1024 / 1024 | 48 | 16 / 16 | 16 |

三臂合计 6624 行，逐 kind 计数与 run json 一致；样本守恒：A 1024 + 0 == 1024，B 1024 + 0 == 1024，C **976 + 48 == 1024**。C 的 48 条丢弃全部 lag=3（旧版本租约 FIFO 样本滞后），占 finished 的 4.69%；C 的 short step 为 step 16（`n_samples=16`，`backlog_limit_samples=128 = 2 × samples_per_step`），其余 step 64。

**远程调用与学习曲线（measured）**：B rollout-laptop 64 calls / 1024 samples（mean 2975.95 ms）；C rollout-mac-mlx 47 calls / 752 samples（mean 2563.19 ms）+ rollout-laptop 17 calls / 272 samples（mean 2864.18 ms）；learner 均 16 次，B train_ms_mean 523.19 / elapsed 1592.06，C 522.06 / 1601.62。逐步 eval（step 4 / 8 / 12 / 16）：A 0.21875 / 0.53125 / 0.75 / 0.8125；B 0.21875 / 0.8125 / 0.8125 / 0.8125；C 0.21875 / 0.21875 / 0.8125 / 0.8125。最终 0.8125 = **26/32**，初始 0.21875 = 7/32，Δ = **+0.59375**（19/32）；eval 粒度 ±1 题 = 0.03125。train mean reward（first → last）：A 0.15625 → 0.453125；B 0.140625 → 0.703125；C 0.109375 → 0.3125。

### 6.6.3 边界

1. **单 seed（seed=7）n=1、单模型 Qwen2-0.5B、16 步、一个 learner**：三臂只作描述性并列，不作因果归因，无置信区间与统计显著性；`Qwen2.5-1.5B-Instruct` 全主机 `not_available`。
2. **不宣称 RL 算法创新**：手写 torch LoRA（无 peft）+ GRPO-lite，无 PPO / DPO 对照；验证的是「版本—租约—staleness 过滤—角色配额」调度原语与事件流，而非学习算法优劣。
3. **三臂多因素并列**：A/B/C 同时改变了共置与否、rollout 设备、lane 数与 lease 粒度，不是单变量对照；`busy_ms` 口径 A 仅 learner update，B/C 含 ssh 往返与 base64 adapter 传输。
4. **rollout 走 ssh，非 HCP 数据面**：E6 零 Rust 改动；pearl 仅审计未参跑。
5. **C 的 48 条丢弃**：来自慢 lane（MPS）旧版本租约在 FIFO 样本队列中过期（lag 3 > max_staleness 2），未放宽阈值；C 首跑无背压约半数丢弃（raw 未保留），引入 `backlog_limit_samples=128` 后重跑；B 在背压补丁前完成。
6. raw 不入库；RL 结论与 E1–E5 的 HCP 数据面相对独立（不改变推理协议）。

## 6.7 E7 离散事件仿真

### 6.7.1 设置

`reports/010-e7-simulator/summary.md`（commit `966288e`，simulator；基线 `0ed7fd8c`，零 Rust；`data_source=simulator:e7-discrete-event`）。三段（raw sha256：calibration `8927a585…`、validation `ac8d8940…`、sweep `91245773…`）：

- **校准**：3 个 CP=1 profile（laptop-4060 / mac-mps / white-4090）拟合 `latency = intercept + slope × tokens`；ring 参数 layers 24、wire **3584** B、bw **145.438** kB/s、prefill_compute **57.515** ms（bandwidth_sample_n 186，compute_samples 8）；capacity 参数 layers 24、bptpl **512**、bytes_per_token **12288**、reserve_mb **1536**，demand = (prompt + max_output_tokens) × bytes_per_token。
- **验证**：E2 同 trace（seed=7）在 4 臂（adaptive / cp1 / ring / single_4090）上的 sim vs measured 误差；`single_4090`（white-4090:22406）为 `self_consistency=true`。
- **五维 sweep 与策略表**：合成 trace `gen-trace`（seed=**101**、num_requests=**64**、short_prompt 32–64、long_prompt 2048–8192、short_output 2–4、long_output 4–8、arrival 0.500/s）；基准点 4×white-4090（cap 22406、reserve 1536）、bandwidth 1500、long_ratio 0.25、policy adaptive、fcfs、slots 1；五维分别为 workers、hetero speed因子、bandwidth、long_ratio、quota。

### 6.7.2 结果表

**表 6-17　E7 校准（simulator）**

| profile | 方法 | n | intercept | slope（ms/token） | decode（ms/step） | capacity / effective（MiB） | 残差（abs / rel%） |
|---|---|---|---|---|---|---|---|
| laptop-4060 | origin_single_point | 1 | 0.0000 | 37.763158 | 972.0 | 6485 / 4949 | 0.00 / 0.00 |
| mac-mps | least_squares | 3 | 475.1447 | 8.274658 | 387.0 | 8192 / 6656 | 251.44 / 377.16 |
| white-4090 | least_squares | 4 | -38.8612 | 1.455792 | 13.0 | 22406 / 20870 | 40.31 / 80.63 |

（`skipped=0, warnings=0`；残差最大项 mac-mps r00001 obs 942.0 / pred 1319.160，err 377.160。）

**表 6-18　E7 2 节点验证误差（simulator vs measured，seed=7 同 trace）**

| 臂 | worst 字段 | worst rel err | TTFT abs err max / mean（ms） | TPOT abs err max / mean（ms） |
|---|---|---|---|---|
| adaptive（mac-mps:8192 + laptop-4060:6485） | latency.ttft_ms.p99 | **149.16%** | 2934.00 / 1003.25 | 1613.00 / 810.50 |
| cp1（同 2 节点） | latency.tpot_ms.p50 | **43.05%** | 2910.00 / 1313.50 | 585.00 / 343.25 |
| ring（同 2 节点） | latency.ttft_ms.p50 | **92.56%** | 38461.00 / 27942.50 | 3351.00 / 2602.50 |
| single_4090（self_consistency=true） | latency.ttft_ms.p50 | **161.22%** | 81.00 / 40.75 | 8.00 / 2.00 |

字段误差摘录（sim / measured，rel%）：adaptive —— ttft p50 1614.00 / 934.00（72.81%）、ttft p99 3792.96 / 1522.30（149.16%）、tpot p50 387.00 / 531.00（27.12%）、goodput 0.6807 / 0.8755（22.24%）、window 5876 / 4569（28.61%）；cp1 —— ttft p50 1614.00 / 1570.00（2.80%）、ttft p99 3792.96 / 3176.49（19.41%）、tpot p50 387.00 / 679.50（43.05%）、goodput 0.6807 / 0.5549（22.67%）、slo_met 4 / 3（33.33%）、window 5876 / 5406（8.69%）；ring —— ttft p50 75983.50 / 39460.00（92.56%）、ttft p99 95104.75 / 60576.34（57.00%）、tpot p50 296.00 / 2879.00（89.72%）、goodput 0.0204 / 0.0199（2.62%）、window 97816 / 100379（2.55%）；single_4090 —— ttft p50 64.00 / 24.50（161.22%）、ttft p99 113.88 / 186.14（38.82%）、tpot p50 13.00 / 13.00（0.00%）、goodput 1.9531 / 1.9259（1.42%）、window 2048 / 2077（1.40%）。

**表 6-19　五维 sweep 摘选（simulator；基准点 workers=4、hetero=1.0、bw=1500、long_ratio=0.25、quota=1）**

**（a）workers ∈ {1, 2, 4, 8}**

| workers | cp1/adaptive goodput | cp1/adaptive TTFT p50 | cp1/adaptive TTFT p99 | cp1/adaptive slo_met | ring goodput | ring TTFT p50 | ring slo_met |
|---|---|---|---|---|---|---|---|
| 1 | 0.3108 | 18740.5 | 36288.3 | 48 | 0.4897 | 58.0 | 64 |
| 2 | 0.3584 | 485.0 | 13668.2 | 49 | 0.0174 | 1522959.5 | 47 |
| 4（基准） | **0.3657** | **38.0** | **10619.2** | **50** | 0.0116 | 2314304.0 | 47 |
| 8 | 0.3657 | 38.0 | 10619.2 | 50 | 0.0100 | 2710719.5 | 47 |

cp1/adaptive window 154430 / 136729 / 136729 / 136729。派生：cp1 的 TTFT p50 由 1 worker 的 18740.5 降至 4 worker 的 38.0 ms（493.17×），goodput 由 0.3108 升至 0.3657（1.18×），4→8 两档完全相同（饱和）；ring 在 k=1 退化（TTFT p50 58.0、tpot_p50=0.0）。

**（b）hetero speed 因子 ∈ {1.0, 2.0, 4.0, 8.0}**

| hetero | cp1/adaptive TTFT p50 | cp1/adaptive TTFT p99 | ring（各档相同） |
|---|---|---|---|
| 1.0 | 38.0 | 10619.2 | goodput 0.0116、TTFT p50 2314304.0、window 4042913 |
| 2.0 | 40.5 | 12537.5 | 同上 |
| 4.0 | 48.0 | 17736.7 | 同上 |
| 8.0 | 48.0 | 28135.6 | 同上 |

cp1/adaptive 的 goodput（0.3657）、slo_met（50）、window（136729）不随 hetero 变化；TTFT p99 最高档 / 基准 = **2.65×**（28135.6 / 10619.2）。

![图 6-7 E7 workers 扩展：TTFT p50](../figures/fig-6-7-e7-workers.svg)

**图 6-7　E7 workers 扩展：TTFT p50（数据源：`reports/010-e7-simulator/summary.md` §3.1，simulator，对数纵轴；非实测）**

![图 6-8 E7 hetero 慢 worker：cp1/adaptive TTFT p99](../figures/fig-6-8-e7-hetero.svg)

**图 6-8　E7 hetero 慢 worker：cp1/adaptive TTFT p99（数据源：`reports/010-e7-simulator/summary.md` §3.2，simulator；非实测）**

**（c）bandwidth ∈ {50, 145.438, 500, 1500, 5000, 50000} kB/s**

| bw | ring goodput | ring TTFT p50 | ring/cp1 TTFT p50 比值 | ring TTFT p99 | ring TPOT p50 | ring window |
|---|---|---|---|---|---|---|
| 50 | 0.0004 | 71292685.0 | 1876123.3× | 120919189.8 | 1290.2 | 121088404 |
| 145.438 | 0.0011 | 24465509.5 | 643829.2× | 41487594.2 | 443.6 | 41631290 |
| 500 | 0.0039 | 7068731.0 | 186019.2× | 11977938.3 | 129.0 | 12112153 |
| 1500 | 0.0116 | 2314304.0 | 60902.7× | 3911289.8 | 43.0 | 4042913 |
| 5000 | 0.0385 | 653162.5 | 17188.5× | 1091382.5 | 13.0 | 1222098 |
| 50000 | 0.3319 | 14168.0 | **372.8×** | 29421.7 | 1.3 | 144619 |

cp1/adaptive 在全部带宽档恒定（goodput 0.3657、slo_met 50、TTFT p50 38.0、TTFT p99 10619.2、TPOT p50 13.0、window 136729）；ring 的 slo_met 各档为 47（@50000 为 48）。外推 ring 与 cp1 parity 所需带宽 ≈ **18642105 kB/s**（模型外推）；@50000 kB/s 时 ring/cp1 goodput 比 0.9076。

![图 6-9 E7 ring 带宽扫描：TTFT p50](../figures/fig-6-9-e7-bandwidth.svg)

**图 6-9　E7 ring 带宽扫描：TTFT p50（数据源：`reports/010-e7-simulator/summary.md` §3.3，simulator，双对数；非实测）**

**（d）long_ratio ∈ {0.0, 0.25, 0.5, 0.75, 1.0}**

| long_ratio | cp1/adaptive goodput | cp1/adaptive slo_met | cp1/adaptive TTFT p50 | cp1/adaptive TTFT p99 | ring goodput | ring slo_met | ring TTFT p50 |
|---|---|---|---|---|---|---|---|
| 0.0 | **0.4918** | 64 | 30.0 | 54.0 | 0.4421 | 64 | 12551.5 |
| 0.25 | 0.3657 | 50 | 38.0 | 10619.2 | 0.0116 | 47 | 2314304.0 |
| 0.5 | 0.2158 | 30 | 6522.5 | 15092.5 | 0.0030 | 27 | 5178832.5 |
| 0.75 | 0.1315 | 19 | 8300.0 | 18637.0 | 0.0012 | 13 | 6183965.5 |
| 1.0 | **0.0318** | 5 | 10397.5 | 21049.4 | 0.0000 | 0 | 6851316.0 |

cp1/adaptive window 130121 / 136729 / 139011 / 144518 / 157152；long_acceptance n/a / 1.00 / 1.00 / 1.00 / 1.00；最高 / 最低 goodput 比 = **0.0647**（0.0318 / 0.4918）；ring window 144759 / 4042913 / 8991728 / 11150036 / 14192020。

![图 6-10 E7 long_ratio：goodput 对照](../figures/fig-6-10-e7-longratio.svg)

**图 6-10　E7 long_ratio：goodput 对照（数据源：`reports/010-e7-simulator/summary.md` §3.4，simulator；非实测）**

**（e）quota ∈ {1, 2, 4}**（ring 角色配额；cp1/adaptive 各档恒定）：ring goodput 0.0116 / 0.0231 / 0.0423；ring TTFT p50 2314304.0 / 1107722.0 / 506681.0；ring TTFT p99 3911289.8 / 1904267.6 / 989464.7；ring window 4042913 / 2034544 / 1112389。

**派生阈值与策略表**：adaptive 与 cp1 在全部 **22** 对 `(axis, value)` 的 9 个字段上逐项相等（容量余量：demand `(8192 + 8) × 12288 B = 96.09 MiB`，单域预算 20870 MiB ≈ 1,780,906 tokens，余量 217.2×，`fits=true`）。策略表 6 行（policy fcfs / capacity-greedy / slo-aware × dispatch cp1 / adaptive）在本基准负载下全部相同：goodput 0.3657、slo_met 50、TTFT p50 38.0、TTFT p99 10619.2、TPOT p50 13.0、window 136729。

### 6.7.3 边界

1. **simulator 非实测**：所有 E7 数值标 `data_source=simulator:e7-discrete-event`；模型输出未做调参硬拟合；`single_4090` 的 `self_consistency=true` 指同源自洽（用同一份 profile 校准再验证），非样本外精度。
2. **未建模项**：coordinator 串行与冷启动、容量抖动、`slots_per_worker > 1` 的纯并发配额（基准 slots=1）、ring decode compute 为 0、ring 不乘 speed_scale、ring k=1 退化、无物理限速注入；验证误差（43.05%–161.22%）在未调参条件下如实报告。
3. **单确定性 trace**：sweep 用 seed=101、64 请求单次运行，无重复与置信区间；策略表 6/6 相同是因为基准负载轻（pending 几乎不超过 1），不能据此宣称「策略在压力下不可区分」——策略排序由 `sim/tests/test_engine.py` 单测覆盖。
4. **容量墙不生效的含义**：adaptive ≡ cp1（22/22）且 `fits=true`，说明在 0.5B 单域 20870 MiB 预算下，模型上下文 131072 才是绑定约束；这**不是**「CP 必须」或「ring 永远不必要」的证据——ring 的价值需在更长上下文或更小单域容量下体现（外推见 bandwidth 维度）。
5. 非目标 RL；零 Rust 改动；raw 缺失时对应节写 `skipped`（fail-closed，不伪造数值）；E7 离线复跑依赖本地 gitignored raw（005/006/009）。

## 6.8 结果综合与验收对照

### 6.8.1 验收对照（000 spec §5 原文五条）

| 验收项（000 spec §5） | 要求（原文要点） | 证据主张 | 章节 | 结论 |
|---|---|---|---|---|
| 正确性 | 当前 commit 下，单域 golden vs 2/3/4 域精确 CP 的 logits/argmax 落在跨后端噪声地板；有负对照与注入计数；错误注入时 fail-closed | C-01、C-02、C-03、C-20 | 第 3 章 / 6.1 | 两域 ring prefill step0 max\|Δ\|=0.25 < margin 1.625 且 argmax 576 一致；CP=1 逐元素一致（0.0）；G1 近并列翻转如实报告、不作 bitwise 门；超容量两路径 fail-closed（200000 / 250000） |
| 调度 | 混合负载下（短+长）goodput、TTFT P50/P99、长请求接纳率、资源利用率优于至少一个静态基线；策略间可对照 | C-04、C-05、C-06 | 4.3–4.4 / 6.2 | 同一 trace 三臂可对照：goodput 0.020 / 0.555 / 0.875，TTFT p50 39460.000 / 1570.000 / 934.000；adaptive 与 cp1 结构一致，差异不归因调度；CP=1 并发 wall=2993.2 ms 显著低于 ring 的 74092.6 ms |
| 边界 | 给出容量模型（实测校准）、开销分解、带宽敏感性曲线，回答「何时 CP 必须 / 何时更慢」 | C-07、C-08、C-09、C-10、C-11、C-12、C-16、C-17 | 4.2 / 6.3–6.5、6.7 | 三层墙（账本 567,977 / 991,998；模型上下文 131072；物理可达 32,768）；crossover 1187.574–4875.811 kB/s vs 实测 145.438 kB/s；E5 同构 4090 基线 1.9259/s；E7 仿真外推 parity 18642105 kB/s |
| RL（若做） | 解耦 rollout/learner 调度在 samples/s、learner 利用率或 staleness-收敛上有可测差异 | C-13、C-14、C-15 | 4.6 / 6.6 | 三臂 samples/s 13.7894 / 0.7603 / 1.773，利用率 0.0136 / 0.4338 / 0.979；三臂 eval 均 0.21875→0.8125；单 seed 描述性并列，不宣称算法创新 |
| 可复现 | 关键实验一条命令可复跑；reports 与文档记录 commit、命令、SHA-256 | C-18、C-19 | 5.3 / 附录 A | 9 份规范报告入库（summary + cmd.txt）；E2 三臂各 16 条事件 matched 4；E7 离线整链 seed 101 / 64 请求；`scripts/reproduce_thesis.sh` + `reports/REPRO_MANIFEST.md` |

### 6.8.2 三条主结论与边界

1. **精确 CP 在异构两域「跑得通、prefill 落进噪声地板」**：M0.3 最小复现（1 请求 / 256 tokens / 3 decode / 24 层）exit 0；G1 prefill step0 误差 0.25 < margin 1.625、argmax 576 一致；G3 CP=1 与同后端 golden 逐元素一致（0.0）。边界：G1 非 bitwise gate（step1 近并列翻转 0.125 < 0.46875）、G3 仅同后端单步；30k+ 未做物理 run。
2. **请求级调度在同 trace 下可测，但「更快」必须靠链路而非调度宣称**：E2 三臂差异存在（goodput 0.020 / 0.555 / 0.875、window 100379 / 5406 / 4569）；但 adaptive ≡ cp1 结构一致（4/4 CP=1、0 行 `[ring_attention]`），单次差异来自运行顺序 / 并发配对 / 容量抖动；ring 的 18.6× / 22.0× 由 Tailscale 0.1–0.2 MB/s 主导（E4 证明 comm share ≥ 99.34%）。
3. **「何时 CP 值得」有定量回答，且当前异构协作不是默认最优**：E4 crossover（展开 1187.574–4875.811 kB/s、紧凑 169.653–696.544 kB/s）远高于实测 145.438 kB/s；E3 给出准入墙（模型级 567,977 / 848,041（1.4931×）/ 991,998（1.7465×）；动态握手 1.7589×）但 0.5B 的真实绑定是上下文 131072；E5 最强同构单域 4090 基线（goodput 1.9259/s、TTFT p50 24.50 ms）表明单张强卡可压倒跨机两域协作；E7 仿真外推显示只有带宽到 18642105 kB/s 量级 ring 才与 cp1 parity，且 @50000 kB/s 仍 372.8×。
4. **RL 调度原语可得可测差异**：解耦 + 异构 rollout 池（C）把 learner 利用率从 A 的 0.0136 提到 0.979，samples/s 1.773 高于 B 的 0.7603、低于同卡串行 A 的 13.7894（A 无 ssh 开销、无 staleness）；staleness 直方图 B {0:544, 1:480}、C {0:64, 1:192, 2:720}，C 丢弃 48（lag 3）；三臂 eval 均 0.21875→0.8125（26/32，Δ +0.59375）。边界：单 seed n=1、三臂多因素、无算法创新。
5. **「不能宣称」清单**（同 5.5 第 4 条）：不宣称替代同构集群；不宣称 200k / 1M 超长上下文已物理交付；不宣称 adaptive 在 E2 中更快；不宣称 RL 算法创新；不把 `single_4090` 的 `self_consistency=true` 当样本外精度；不把「容量墙不生效」写成「CP 必须」。
