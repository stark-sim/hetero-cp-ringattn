# 008 e3-capacity-scan — E3 容量边界：1 域 vs 2 域 CP 准入扫描、账本核对与可达规模探针

- 生成时间（UTC）：2026-12-25T09:56:06Z（本地 2026-12-25 17:56:06 CST）
- 代码基线：`fd9cd8c`（零 Rust 改动：容量模型为 Python 同构复算并与真实 coordinator 日志核对）
- 脚本：`scripts/run_e3_capacity_scan.sh`（本次 PHASE=analyze）；复跑命令与完整环境见同目录 `cmd.txt`
- 原始产物（`raw/`，已由 `.gitignore` 的 `reports/**/raw/` 忽略）：`e3_capacity_scan.{json,md}`、`e3_capacity_checks.json`、`e3_probe_workers.json`、`e3_probe_results.json`、`e3_capacity_scan_measured.{json,md}`（存在时）

## 1. 输入与拓扑快照

- 拓扑：Mac（coordinator + worker0，MPS）↔ laptop RTX 4060 Laptop 8GB（worker1，CUDA），经 Tailscale；模型 Qwen2-0.5B。
- 几何：layers=24 / heads=14 / kv_heads=2 / head_dim=64 / elem_bytes=2 → `bytes_per_token_per_layer = 512` B，层总量 `12288` B/token。
- 模型参数（默认口径）：raw capacities = `[8192,6505] MiB`，reserve = `1536 MiB` → tickets = `[6,656, 4,969]` MiB；budget bytes = max(0, raw − reserve)×1MiB。
- 单位：capacity unit = MiB (1024*1024 bytes); bytes_per_token_per_layer = 2*kv_heads*head_dim*elem_bytes
- 模型上下文墙：`context_limit = 131072`（Qwen2-0.5B `max_position_embeddings`；超出仅标注 `beyond_model_context=true`，不改变准入 verdict）。
- 动态握手（probe `GET /workers` → `raw/e3_probe_workers.json`）：raw capacities = `[8,192, 6,587]` MiB，effective = `[6,656, 5,051]` MiB，reserve = `1536` MiB → tickets = `[6,656, 5,051]` MiB；worker 后端：domain0 8192 MiB mps, domain1 6587 MiB cuda。
  - 已用该动态握手 raw 重算扫描（`--source measured_handshake`）→ `raw/e3_capacity_scan_measured.{json,md}`；对照见 §2.6。

## 2. 容量扫描表（模型级，Qwen2-0.5B 几何，max_tokens=1，request_id=1）

### 2.1 准入判定总表（context × 模式）

| context | 标注 | CP=1 单域 | CP=2 ring 均分 | CP=2 ring capacity-aware |
|---|---|---|---|---|
| 1,024 | — | accepted | accepted | accepted |
| 2,048 | — | accepted | accepted | accepted |
| 4,096 | — | accepted | accepted | accepted |
| 8,192 | — | accepted | accepted | accepted |
| 16,384 | — | accepted | accepted | accepted |
| 30,000 | 模型级 | accepted | accepted | accepted |
| 32,768 | 模型级 | accepted | accepted | accepted |
| 65,536 | 模型级 | accepted | accepted | accepted |
| 131,072 | 模型级 | accepted | accepted | accepted |
| 200,000 | 模型级 + 超模型上下文墙 | accepted | accepted | accepted |
| 262,144 | 模型级 + 超模型上下文墙 | accepted | accepted | accepted |
| 524,288 | 模型级 + 超模型上下文墙 | accepted | accepted | accepted |
| 600,000 | 模型级 + 超模型上下文墙 | rejected (domain 0) | accepted | accepted |
| 1,048,576 | 模型级 + 超模型上下文墙 | rejected (domain 0) | rejected (domain 1) | rejected (domain 0) |

（`模型级`：30,000 及以上除 §4 探针最高档 32,768（单次 CP=1 实测）外无物理实测，仅为离线准入模型结论；`超模型上下文墙`：context > 131072，`beyond_model_context=true`，仅为准入账本判定，不代表模型可处理。）

### 2.2 CP=1（单域，最佳域 domain 0）逐域字节明细

| context | domain | p_kv (bytes) | d_kv (bytes) | total_kv (bytes) | verdict |
|---|---|---|---|---|---|
| 1,024 | 0 | 12,582,912 | 12,288 | 12,595,200 | accepted |
| 2,048 | 0 | 25,165,824 | 12,288 | 25,178,112 | accepted |
| 4,096 | 0 | 50,331,648 | 12,288 | 50,343,936 | accepted |
| 8,192 | 0 | 100,663,296 | 12,288 | 100,675,584 | accepted |
| 16,384 | 0 | 201,326,592 | 12,288 | 201,338,880 | accepted |
| 30,000 | 0 | 368,640,000 | 12,288 | 368,652,288 | accepted |
| 32,768 | 0 | 402,653,184 | 12,288 | 402,665,472 | accepted |
| 65,536 | 0 | 805,306,368 | 12,288 | 805,318,656 | accepted |
| 131,072 | 0 | 1,610,612,736 | 12,288 | 1,610,625,024 | accepted |
| 200,000 | 0 | 2,457,600,000 | 12,288 | 2,457,612,288 | accepted |
| 262,144 | 0 | 3,221,225,472 | 12,288 | 3,221,237,760 | accepted |
| 524,288 | 0 | 6,442,450,944 | 12,288 | 6,442,463,232 | accepted |
| 600,000 | 0 | 7,372,800,000 | 12,288 | 7,372,812,288 | rejected (domain 0) |
| 1,048,576 | 0 | 12,884,901,888 | 12,288 | 12,884,914,176 | rejected (domain 0) |

### 2.3 CP=2 ring 均分（chunks 均分，SD decode 账本）逐域字节明细

| context | chunks [d0, d1] | p_kv [d0, d1] (bytes) | d_kv [d0, d1] (bytes) | total_kv [d0, d1] (bytes) | verdict |
|---|---|---|---|---|---|
| 1,024 | [512, 512] | [6,291,456, 6,291,456] | [7,168, 5,120] | [6,298,624, 6,296,576] | accepted |
| 2,048 | [1,024, 1,024] | [12,582,912, 12,582,912] | [7,168, 5,120] | [12,590,080, 12,588,032] | accepted |
| 4,096 | [2,048, 2,048] | [25,165,824, 25,165,824] | [7,168, 5,120] | [25,172,992, 25,170,944] | accepted |
| 8,192 | [4,096, 4,096] | [50,331,648, 50,331,648] | [7,168, 5,120] | [50,338,816, 50,336,768] | accepted |
| 16,384 | [8,192, 8,192] | [100,663,296, 100,663,296] | [7,168, 5,120] | [100,670,464, 100,668,416] | accepted |
| 30,000 | [15,000, 15,000] | [184,320,000, 184,320,000] | [7,168, 5,120] | [184,327,168, 184,325,120] | accepted |
| 32,768 | [16,384, 16,384] | [201,326,592, 201,326,592] | [7,168, 5,120] | [201,333,760, 201,331,712] | accepted |
| 65,536 | [32,768, 32,768] | [402,653,184, 402,653,184] | [7,168, 5,120] | [402,660,352, 402,658,304] | accepted |
| 131,072 | [65,536, 65,536] | [805,306,368, 805,306,368] | [7,168, 5,120] | [805,313,536, 805,311,488] | accepted |
| 200,000 | [100,000, 100,000] | [1,228,800,000, 1,228,800,000] | [7,168, 5,120] | [1,228,807,168, 1,228,805,120] | accepted |
| 262,144 | [131,072, 131,072] | [1,610,612,736, 1,610,612,736] | [7,168, 5,120] | [1,610,619,904, 1,610,617,856] | accepted |
| 524,288 | [262,144, 262,144] | [3,221,225,472, 3,221,225,472] | [7,168, 5,120] | [3,221,232,640, 3,221,230,592] | accepted |
| 600,000 | [300,000, 300,000] | [3,686,400,000, 3,686,400,000] | [7,168, 5,120] | [3,686,407,168, 3,686,405,120] | accepted |
| 1,048,576 | [524,288, 524,288] | [6,442,450,944, 6,442,450,944] | [7,168, 5,120] | [6,442,458,112, 6,442,456,064] | rejected (domain 1) |

### 2.4 CP=2 ring capacity-aware（最大余数分片，tickets 驱动）逐域字节明细

| context | chunks [d0, d1] | p_kv [d0, d1] (bytes) | d_kv [d0, d1] (bytes) | total_kv [d0, d1] (bytes) | verdict |
|---|---|---|---|---|---|
| 1,024 | [586, 438] | [7,200,768, 5,382,144] | [7,168, 5,120] | [7,207,936, 5,387,264] | accepted |
| 2,048 | [1,173, 875] | [14,413,824, 10,752,000] | [7,168, 5,120] | [14,420,992, 10,757,120] | accepted |
| 4,096 | [2,345, 1,751] | [28,815,360, 21,516,288] | [7,168, 5,120] | [28,822,528, 21,521,408] | accepted |
| 8,192 | [4,690, 3,502] | [57,630,720, 43,032,576] | [7,168, 5,120] | [57,637,888, 43,037,696] | accepted |
| 16,384 | [9,381, 7,003] | [115,273,728, 86,052,864] | [7,168, 5,120] | [115,280,896, 86,057,984] | accepted |
| 30,000 | [17,177, 12,823] | [211,070,976, 157,569,024] | [7,168, 5,120] | [211,078,144, 157,574,144] | accepted |
| 32,768 | [18,762, 14,006] | [230,547,456, 172,105,728] | [7,168, 5,120] | [230,554,624, 172,110,848] | accepted |
| 65,536 | [37,523, 28,013] | [461,082,624, 344,223,744] | [7,168, 5,120] | [461,089,792, 344,228,864] | accepted |
| 131,072 | [75,046, 56,026] | [922,165,248, 688,447,488] | [7,168, 5,120] | [922,172,416, 688,452,608] | accepted |
| 200,000 | [114,512, 85,488] | [1,407,123,456, 1,050,476,544] | [7,168, 5,120] | [1,407,130,624, 1,050,481,664] | accepted |
| 262,144 | [150,093, 112,051] | [1,844,342,784, 1,376,882,688] | [7,168, 5,120] | [1,844,349,952, 1,376,887,808] | accepted |
| 524,288 | [300,186, 224,102] | [3,688,685,568, 2,753,765,376] | [7,168, 5,120] | [3,688,692,736, 2,753,770,496] | accepted |
| 600,000 | [343,535, 256,465] | [4,221,358,080, 3,151,441,920] | [7,168, 5,120] | [4,221,365,248, 3,151,447,040] | accepted |
| 1,048,576 | [600,372, 448,204] | [7,377,371,136, 5,507,530,752] | [7,168, 5,120] | [7,377,378,304, 5,507,535,872] | rejected (domain 0) |

### 2.5 Ceilings 与聚合比（模型级）

| 口径 | 最大 prompt tokens | 相对 CP=1 比 |
|---|---|---|
| CP=1 单域（domain 0） | 567,977 | 1.0000× |
| CP=2 ring 均分 | 848,041 | 1.4931× |
| CP=2 ring capacity-aware | 991,998 | 1.7465× |

- 单域 ceilings（解析式 `floor((raw_d×1MiB − reserve×1MiB)/(layers×bptpl)) − max_tokens`）：
  - domain 0: raw=8192 MiB, budget=6,979,321,856 bytes, max_prompt=567,977 tokens
  - domain 1: raw=6505 MiB, budget=5,210,374,144 bytes, max_prompt=424,020 tokens
- 聚合预算 `aggregate_budget_bytes = 12,189,696,000`，相对 CP=1 预算比 = `1.7465×`；decode 账本 counts = `[14, 10]`（max_tokens=1 → d_kv[d] = counts[d]×512 B）。
- **模型上下文墙**：`context_limit = 131072`；准入 ceilings（567,977 / 848,041 / 991,998）远高于上下文墙 → 对 Qwen2-0.5B，绑定约束是模型上下文长度而非准入账本；30,000 及以上除 §4 探针最高档 32,768 外无物理实测。

### 2.6 动态握手容量重算（measured_handshake）对照

| 口径 | raw capacities (MiB) | tickets (MiB) | CP=1 ceiling | ring 均分 ceiling | ring aware ceiling | aware/CP=1 |
|---|---|---|---|---|---|---|
| model（默认） | [8192,6505] | [6,656, 4,969] | 567,977 | 848,041 | 991,998 | 1.7465× |
| measured_handshake | [8192, 6587] | [6,656, 5,051] | 567,977 | 862,037 | 998,996 | 1.7589× |

### 2.7 账本并发（byte-ledger bound，非实现并发上限）

- note：byte-ledger bound only, not an implemented concurrency limit: CP=1 holds its domain exclusively (1 request per domain); a CP=2 ring group occupies both domains (1 request group)

| context | mode | domain | total_kv_request (bytes) | concurrency (budget) | concurrency (raw) |
|---|---|---|---|---|---|
| 1,024 | cp1 | 0 | 12,595,200 | 554 | 682 |
| 1,024 | ring_even | 0 | 6,298,624 | 1108 | 1363 |
| 1,024 | ring_even | 1 | 6,296,576 | 827 | 1083 |
| 1,024 | ring_capacity_aware | 0 | 7,207,936 | 968 | 1191 |
| 1,024 | ring_capacity_aware | 1 | 5,387,264 | 967 | 1266 |
| 30,000 | cp1 | 0 | 368,652,288 | 18 | 23 |
| 30,000 | ring_even | 0 | 184,327,168 | 37 | 46 |
| 30,000 | ring_even | 1 | 184,325,120 | 28 | 37 |
| 30,000 | ring_capacity_aware | 0 | 211,078,144 | 33 | 40 |
| 30,000 | ring_capacity_aware | 1 | 157,574,144 | 33 | 43 |

## 3. 账本核对表（Python 容量模型逐行复算 Rust coordinator 准入日志）

| 日志 | 文件 | 状态 | checked | mismatches | skipped | unparsed | 说明 |
|---|---|---|---|---|---|---|---|
| 004-cp1 | `reports/004-cp1-smoke/raw/cp1_coordinator.log` | ok | 4 | 0 | 0 | 0 | 004 smoke cp1 (reserve 6000 boundary-construction; standalone 64/128 + 200k reject) |
| 005-cp1 | `reports/005-e2-dispatch-comparison/raw/cp1_coordinator.log` | ok | 5 | 0 | 0 | 0 | 005 cp1 arm (reserve 1536; standalone 4 requests) |
| 005-ring | `reports/005-e2-dispatch-comparison/raw/ring_coordinator.log` | ok | 5 | 0 | 0 | 0 | 005 ring arm (reserve 1536; service 4 requests, SD decode ledger) |
| 005-adaptive | `reports/005-e2-dispatch-comparison/raw/adaptive_coordinator.log` | ok | 5 | 0 | 0 | 0 | 005 adaptive arm (reserve 1536; standalone 4 requests) |
| probe | `reports/008-e3-capacity-scan/raw/probe_coordinator.log` | ok | 8 | 0 | 0 | 0 | probe coordinator log (raw from dynamic handshake, prompts from accepted probe rows) |
| **合计** | | | **27** | **0** | **0** | **0** | logs_checked=5, skipped_missing=0 |

- `004-cp1`：details 4/4 ok；checked=4 mismatches=0 skipped=0
- `005-cp1`：details 5/5 ok；checked=5 mismatches=0 skipped=0
- `005-ring`：details 5/5 ok；checked=5 mismatches=0 skipped=0
- `005-adaptive`：details 5/5 ok；checked=5 mismatches=0 skipped=0
- `probe`：details 8/8 ok；checked=8 mismatches=0 skipped=0

- **结论**：全部 5 份日志 27 条记录逐字段复算一致（mismatches=0）→ Python 容量模型（bptpl/workspace/tickets/分片/SD decode 账本/拒绝判定）与 Rust coordinator 真实准入日志一致。

## 4. 物理探针表（两域 CP=1，max_tokens=1，单次扫描，失败即停）

| # | length | 并发 | HTTP | finish_reason | prefill ms | decode ms | wall ms | worker0 RSS (MiB) | laptop GPU used (MiB) | admission | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 512 | 1 | 200 | length | 5183.0 | 196.0 | 5393.4 | 349→156 | 1200→1200 | accepted d0 | ok |
| 2 | 1,024 | 1 | 200 | length | 8745.0 | 131.0 | 8879.8 | 156→168 | 1200→1200 | accepted d0 | ok |
| 3 | 2,048 | 1 | 200 | length | 17444.0 | 204.0 | 17652.2 | 151→155 | 1200→1200 | accepted d0 | ok |
| 4 | 4,096 | 1 | 200 | length | 34898.0 | 352.0 | 35267.9 | 155→86 | 1200→1200 | accepted d0 | ok |
| 5 | 8,192 | 1 | 200 | length | 71465.0 | 1990.0 | 73498.8 | 82→38 | 1200→1200 | accepted d0 | ok |
| 6 | 16,384 | 1 | 200 | length | 160591.0 | 479.0 | 161144.5 | 31→57 | 1200→1200 | accepted d0 | ok |
| 7 | 32,768 | 1 | 200 | length | 358898.0 | 873.0 | 359831.3 | 57→60 | 1200→1200 | accepted d0 | ok |

- 配置：lengths=`512, 1024, 2048, 4096, 8192, 16384, 32768`，PROBE_CONCURRENCY=1，max_tokens=1，timeout=420s，reserve=1536 MiB，HTTP `http://127.0.0.1:18191`；动态握手 raw=[8,192, 6,587] MiB。
- 全部档位完成（无失败）。

## 5. 结论摘要

### 5.1 模型级（离线容量模型 + 账本核对）

- CP=1 单域：accepted contexts = 1,024, 2,048, 4,096, 8,192, 16,384, 30,000, 32,768, 65,536, 131,072, 200,000, 262,144, 524,288；rejected contexts = 600,000, 1,048,576。
- CP=2 ring 均分：accepted contexts = 1,024, 2,048, 4,096, 8,192, 16,384, 30,000, 32,768, 65,536, 131,072, 200,000, 262,144, 524,288, 600,000；rejected contexts = 1,048,576。
- CP=2 ring capacity-aware：accepted contexts = 1,024, 2,048, 4,096, 8,192, 16,384, 30,000, 32,768, 65,536, 131,072, 200,000, 262,144, 524,288, 600,000；rejected contexts = 1,048,576。
- 几何与参数：bptpl=512 B/token/层（12288 B/token 全层），raw=[8192,6505] MiB，reserve=1536 MiB → tickets=[6,656, 4,969] MiB。
- 准入 ceilings：CP=1 单域 567,977 tokens；CP=2 ring 均分 848,041（1.4931×）；CP=2 ring capacity-aware 991,998（1.7465×）。
- 账本核对：5 份日志（004/005/probe）共 checked=27 条，mismatches=0，skipped=0，unparsed=0 → Python 容量模型与 Rust 准入日志逐字段一致。
- 三类墙：准入账本墙（CP=1 ~567,977 / ring ~991,998 tokens） ≫ 模型上下文墙（131072） ≫ 物理可达墙（§4 实测：最高 32,768 tokens 成功，单次 CP=1 / max_tokens=1）；超过 32,768 的档位无物理实测，§2 表中结论均为模型级。

### 5.2 实测（物理探针，仅两域 CP=1 / Qwen2-0.5B）

- 顺序单请求（concurrency=1）成功档位：512, 1,024, 2,048, 4,096, 8,192, 16,384, 32,768（首个档位 prefill 5183.0 ms / wall 5393.4 ms；详见 §4 表）。
- 全部探针档位成功（无失败/超时/崩溃）；服务在每档后均存活（`/health`）。
- 探针仅覆盖 `PROBE_LENGTHS=512 1024 2048 4096 8192 16384 32768` 的两域 CP=1 单次扫描；最高成功档 32,768；超过 32,768 未做物理实测，不写成功率。

### 5.3 诚实边界（spec S4 逐条）

- **零 Rust 改动**：容量模型仅 Python 复算并与 004/005/probe 真实 coordinator 日志核对；发现不一致只记录、不改 Rust 生产代码。
- **探针覆盖边界与模型口径**：物理探针最高档 32,768（单次 CP=1、max_tokens=1 单请求），超过该档不做物理实跑、其结论为模型口径；单档成功不代表更高档/批量并发/CP=2 ring 可行（CP=2 ring 的 Tailscale 0.1–0.2 MB/s 带宽约束仍适用；历史 phase3 归档（Qwen2.5-3B 远端 GPU、不同栈与后端）仅作边界引用，不当 E3 实测）。
- **探针范围**：仅 Qwen2-0.5B 两域 CP=1（`--dispatch-mode cp1`），不跑 Qwen2.5-7B/3B；不做 CP=2 ring 物理扫描（ring 结论为模型级）。
- **无统计显著性**：不做多次重复/显著性检验；不做物理限速注入；不做抢占/驱逐/分页策略。
- **探针协议**：单次顺序扫描（可选 `PROBE_CONCURRENCY=2` 并发对），`max_tokens=1`、单档超时 420s；任一档超时/崩溃/连接断开/非 200/`finish_reason=error`/prompt token 数不符 → 记 `failure` 并停止后续档位（不重试不隐藏）；失败档位不写成成功。
- **动态握手波动**：domain1 raw capacity 随 GPU 空闲显存波动（005 观察 6325–6505 MiB 量级）；`measured_handshake` 重算反映本次握手值，不替代默认口径。
- **账本并发 ≠ 实现并发**：`ledger_concurrency` 为字节账本上界（含 budget 与 raw 两口径），CP=1 每域互斥 1 请求、ring 单组占两域，不是当前实现允许的并发数。
- **模型级 vs 实测**：模型级结论不含物理可达性；物理探针结论仅覆盖 §4 所列档位（最高 32,768）；`beyond_model_context=true` 仅为准入账本结果，不代表模型可处理（> 131072 超出 Qwen2-0.5B `max_position_embeddings`）。
