# Capacity Model — KV 字节准入与 workspace 预留（003 FR-302）

**状态**：实现于 `rust/src/distributed/admission.rs`，接入 HTTP 服务路径
`prefill_single_request`（`prefill_single_request_inner`）。本文件写明公式、参数来源、
校准步骤与未实证声明；实现与本文不一致时以代码和测试为准，并同步修文。

## 1. 范围

- **覆盖**：HTTP 服务路径（`/v1/completions` 等）的 prefill 准入与 active KV 账本。
- **不覆盖**：CLI batch 路径（`process_single_request`）、continuation E2E 实验路径
  （仍用 `capacity::admit_reserved_kv_bytes`，数值等价但 workspace 由 caller 自行折算）、
  worker 数据面（KV 分配/attention 实现不在 003 范围）。
- **性质**：纯函数准入 + 正确性记账；不做分页、抢占、优先级驱逐或修复规划。

## 2. 公式

对每个域 \(d\)（按 `domain_id` 升序，与握手注册表一致）：

```
bytes_per_token_per_layer = 2 * num_kv_heads * head_dim * element_size_bytes
P_d        = layers * chunk_tokens_d * bytes_per_token_per_layer          # prompt 前缀 KV
D_d        = sum_l (layer_capacity[d][l] - chunk_tokens_d) * bptpl      # decode 增长 KV
total_kv_d = P_d + D_d = sum_l layer_capacity[d][l] * bptpl
workspace  = workspace_reserve_mb * 1 MiB                                # 每域固定激活预留
```

其中 `layer_kv_capacities` 来自 `service_layer_capacities_sd`：每域每层容量 =
prompt chunk + 冻结 decode schedule 在该域拥有的 `(token, layer)` 数
+ keep_kv 每域 continuation headroom（`floor(budget * tickets_d / sum_tickets) + 1`）。
同域各层 decode owned 数可以不同（冻结 schedule 按 `(token, layer)` 指派）。

判定（逐域校验，任一域越界整体拒绝，按最先越界 domain 报 `CapacityExceeded`）：

```
active_kv_d + total_kv_d + workspace <= raw_capacity_mb_d * 1 MiB
```

- 容量格式：worker 握手 `capacity_mb` 按 1 MiB = 1,048,576 字节解释；`u64::MAX`
  是旧查询失败哨兵，硬准入拒绝（`UnknownCapacity`）；单位乘法溢出 → `ArithmeticOverflow`。
- 校验失败一律 fail-closed：`NoDomains`、`CountMismatch`、`NoLayers`、
  `LayerCountMismatch`、`InvalidLayerPlan`（某层 `layer_capacity < chunk_tokens`）、
  `ZeroKvGeometry`、`ArithmeticOverflow`、`UnknownCapacity`、`CapacityExceeded`。
- 显式拆分 P 与 D 的目的：日志可分别核对（`p_kv= d_kv= workspace= active= total_kv=`），
  且 `total_kv` 与旧账 `required_bytes_per_domain` 数值恒等（单测
  `evaluate_demand_decomposes_p_d_workspace_for_24_layers_three_domains` 交叉验证）。

账本预算（`kv_budgets_bytes`）：

```
budget_d = raw_capacity_mb_d * 1 MiB - workspace   （saturating 到 0，不环绕）
```

`ActiveKvReservation` 语义不变：`try_reserve` 原子（全过才记）、`release` 恰好一次、
重复释放安全、未知 id 忽略；`ReservationGuard` 在 prefill 失败路径自动释放，成功路径
`committed = true` 保留。note：`worker_capacities` 仍是扣减 reserve 后的 tickets
（供 `allocate_by_capacity` 分片与冻结 schedule），与 `raw_capacity_mb`（准入与账本预算）
是两套语义，不要混用。

## 3. 参数与实测来源

| 参数 | 值 / 来源 | 依据 |
|---|---|---|
| `--activation-reserve-mb`（同时作为 `workspace_reserve_mb`） | 默认 **1536 MiB/域** | `docs/PHASE3_KV_WALL_SCAN.md`：30k Qwen2.5-3B 扫描中 admission 只记 KV 未留激活余量，mc=16 时 pearl 16GB 卡仅剩 36 MB 空闲，172 MB 激活分配 OOM；修复改为握手后源头扣减（commit `ec59df8`）。30k 重跑 1.5 GB 余量仍 OOM（根因：ring attention 每跳物化全量分数矩阵 ≈ 7.5 GB/跳），但 **8k 变体 mc≤64 全完成、零 OOM、账本健康** |
| raw `capacity_mb` | worker 握手声明（v2 `capabilities.capacity_mb`；legacy v1 同字段） | M0.3 实测（`reports/m0.3-two-domain-smoke/summary.md`）：Mac MPS `8192 MB`、laptop RTX 4060 Laptop `6633 MB`；扣 1536 MiB 后 tickets `[6656, 5097]` MiB；账本预算字节 `[6,979,321,856, 5,344,591,872]` |
| `num_kv_heads` / `head_dim` / element bytes | 模型 `config.json`：`num_kv_heads`（缺省回退 `num_heads`）、`hidden_size / num_heads`；dtype `float16`/`bfloat16` → 2 字节，否则 4 | Qwen2-0.5B：24 层 / 14 heads / 2 KV heads / head_dim 64 / bf16 → **512 B/token/layer**（12 KiB/token）；Qwen2.5-7B：28 层 / 28 heads / 4 KV heads / head_dim 128 / bf16 → **2048 B/token/layer**（56 KiB/token） |
| 账本预算 | `kv_budgets_bytes(raw_capacity_mb, activation_reserve_mb)` | 单测 `kv_budgets_bytes_subtracts_workspace_and_floors_at_zero` |

## 4. 示例（模型级算术，非物理实测）

- **M0.3 两域 Qwen2-0.5B，256-token prompt（拆分 `[128,128]`，示意每层 decode owned
  2/1）**：`bytes_per_token_per_layer=512`；P=`[1,572,864, 1,572,864]` B；
  D=`[24,576, 12,288]` B；total≈`[1.52, 1.51]` MiB/域；workspace=1536 MiB；
  远小于 raw `[8192, 6633]` MiB → 模型级接受。
- **Phase3 30k Qwen2.5-3B（36 层，KV/token = 36 KiB）**：每域约 15.4k tokens →
  P ≈ 543 MB/域，与 `docs/PHASE3_KV_WALL_SCAN.md` 记录的「每域每请求 543MB」一致。
- **Qwen2.5-7B 30k prompt 在 M0.3 两域容量上的模型级估计**：capacity-aware 按
  tickets `[6656, 5097]` 拆分为 `[16990, 13010]` tokens（Qwen2-0.5B 同拆分）→
  Qwen2.5-7B P = `929.14` / `711.48` MiB，D = `0.62` / `0.47` MiB，total ≈
  `929.76` / `711.96` MiB，workspace 1536 MiB，raw 容量 `[8192, 6633]` MiB →
  模型级接受（远未触顶）；Qwen2-0.5B 同拆分 total ≈ `199.23` / `152.56` MiB。
  精确字节断言见单测 `model_level_30k_qwen_prompts_fit_m03_two_domain_capacities`
  （`rust/src/distributed/coordinator.rs`）。**这不是 30k 物理 run 的通过证明**，
  见 §6。

## 5. 重新校准步骤

1. 用新硬件/模型/拓扑重跑容量墙扫描：`bash scripts/phase3_10_kv_wall_scan.sh`
   （脚本按 `grep "KV byte admission"` 收集准入行并统计 `status=accepted|rejected`，
   日志保留该关键字；新行含 `p_kv/d_kv/workspace/active/total_kv/status`）。
2. 观察三处：coordinator 准入日志、worker 进程 OOM/panic 前最后日志、GPU 空闲显存
   （`nvidia-smi` / `rocm-smi`）。
3. 若 accepted 请求仍触发 worker OOM：增大 `--activation-reserve-mb`（或调整默认值）
   直到 accepted 请求零 OOM，且放不下的请求在 prefill 前干净返回 `status=rejected`
   （容量原因），无 worker panic。
4. 若 rejected 过早（大量可容纳请求被拒）：确认 `raw_capacity_mb` 来自真实握手而非
   陈旧/哨兵值；确认 `layer_kv_capacities` 的 P+D 分解符合当前 decode schedule。
5. 每次校准把数据（run id、commit、模型、prompt 长度、mc、reserve、结果）写入
   `reports/` 并在本文件 §3 表格更新依据。

## 6. 未实证声明与边界

- **未验证 30k 物理 run**：phase3-10 已证 30k 下真实约束是激活工作区（ring attention
  每跳物化全量分数矩阵，Qwen2.5-3B shard=15k 时 bf16 约 7.5 GB/跳），固定 1536 MiB
  reserve 覆盖不了；修复路径（online/chunked attention）不在 003 范围。
- **未验证 M0.3 拓扑 30k 物理 run**：Tailscale 中继实测 ~0.1–0.2 MB/s（4096 首跑已中止，
  归档 `aborted-seq4096`），G2 仅作为 admission 模型级证据（S1-5 记录），不冒充物理通过。
- workspace 模型是每域固定预留，不随 prompt 长度、in-flight prefill 并发数或模型
  几何动态估算；更细的在线估算、P/D 分离调度、多组并发 CP 属后续规格。
- 准入只核算持久 KV 字节与固定 workspace，不含 allocator 取整、host 位置元数据、
  激活总量建模；`D` 侧在 keep_kv 时包含 continuation headroom 保守预留。
