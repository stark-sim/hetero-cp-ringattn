# 附录 B 术语表

| 术语 | 含义 | 备注 / 出处 |
|---|---|---|
| HCP（Heterogeneous Context Parallelism） | 异构上下文并行：按位置索引的逻辑 KV context 分布到多个 worker，由按容量加权所有权把每个 token 的 KV 落到某个域，跨域通过 ring 传递 | 第 3 章；`docs/BLOCK_RING_FUSION.md` |
| CP（Context Parallelism） | 上下文并行度；本文的三种取值：`CP=1`（单域，无 ring 传输）、`CP=2`（两域 ring）、`ring`（广义的环上多域 CP） | 第 3–4 章 |
| 弹性 CP 组（elastic CP group） | 由调度器临时建立、完成后释放的 CP 组；组内 worker 数即 `cp_degree` | 4.3；003/005 trace |
| capacity-weighted | 按各域有效容量比例分配任务 / KV 所有权与 capacity-aware 分片（最大余数法） | 3.1、4.2；`rust/src/capacity.rs::allocate_by_capacity` |
| adaptive | 调度模式：短请求走 CP=1；请求超单域容量时回退 ring；双路径均不可容则拒绝 | 4.3；004 adaptive、005 |
| CP=1 数据面 | 单域执行 `StandalonePrefill` / `StandaloneDecode`，无需 layer 间 ring 传输；多域可并发 | 004；`python/hcp_worker_sdk/` |
| P/D（Prefill / Decode） | 推理的两个阶段：prefill 处理 prompt 并产出首个 token，decode 逐 token 自回归 | 5.2；E4 phase breakdown |
| TTFT（Time To First Token） | 首个 token 时延；实测口径为 coordinator 入队（`enqueued_elapsed_ms`）→ `prefill_accepted_elapsed_ms` | `docs/METRICS.md` §4、§11 |
| TPOT（Time Per Output Token） | 平均每输出 token 时延：`(finished − first_token) / (output_tokens − 1)` | `docs/METRICS.md` §4 |
| SLO / slo_met / slo_violated | 服务级目标；trace 提供 `slo_ttft_ms` / `slo_tpot_ms` 时按阈值判定；已提供阈值但指标为 `null` 或超阈值记 `slo_violated`（fail-closed）；未提供阈值的维度不约束，故 short 请求 finished 即计 `slo_met` | 5.2.1；`bench-metrics-v0` |
| goodput | `slo_met / (window_ms / 1000)`，单位 /s；分子是满足 SLO 的请求数而非全部完成数 | `docs/METRICS.md` §4 |
| window_ms | 观测窗口：`max(1, max(ts_pool) − min(ts_pool))`，`ts_pool` 为 trace arrival 与全部事件 `ts_ms` 的并集 | `docs/METRICS.md` §4 |
| staleness / lag | 样本被 learner 消费时的版本差 `lag = consume_version − policy_version`；`lag ≤ max_staleness` 接受否则丢弃并记 `sample_discard_stale` | 4.6、5.2.3；007 |
| lease（租约） | E6 中 scheduler 向 rollout worker 发放的取数/版本凭证（`lease_grant` / `lease_release`）；版本切换只在新的 lease 生效 | 4.6；`rl-event-v0` |
| adapter 版本 | LoRA adapter 的单调版本 `v{n}` + manifest sha256；learner 发布新版本，rollout 侧按租约版本加载 | 4.6；007 |
| LoRA | 低秩适配权重（本文 `rl-lora-v0`：r=8、alpha=16、targets=q/k/v/o、lr=0.0001，手写 torch 实现，无 peft） | 6.6.1 |
| GRPO-lite | 本文简化版分组相对策略优化：每个 prompt 采样 `group_size=4`，按组内相对奖励更新，无 PPO / DPO 对照 | 6.6；不宣称算法创新 |
| `bench-event-v1` | 推理侧事件 JSONL schema：必填 `v` / `ts_ms` / `request_id` / `event`（10 枚举：arrival、admitted、rejected、prefill_start、prefill_end、first_token、decode_start、decode_end、finished、error），校验 fail-closed | `docs/METRICS.md` §3、5.2.1 |
| `bench-metrics-v0` | 指标聚合 schema：trace + events 按 `request_id` 关联，输出 window_ms、TTFT / TPOT 分位、SLO、goodput 等 | `docs/METRICS.md` §4 |
| `rl-event-v0` | RL 侧事件 JSONL schema：8 类事件（lease_grant / lease_release / rollout_start / rollout_finish / sample_discard_stale / learner_step_start / learner_step_finish / version_publish），`seq` 严格递增、`ts_ms` 非降 | 4.6、5.2.3；007 |
| data_source 分级 | 四级来源：`measured` 实测 / `simulator` 仿真（`simulator:e7-discrete-event`）/ `model-level` 容量·带宽线性模型或单测级推导 / `archive` 历史归档（仅边界引用） | 5.5；第 6 章每表标注 |
| reserve / tickets | `reserve_mb` 为激活 workspace 预留（生产默认 1536 MiB）；`worker_tickets_mib = max(0, raw_capacity − reserve)` 为可分配给 KV 的额度（tickets） | 4.2、5.4；008 |
| ceilings | 在冻结 decode 账本下、单域 / 环上可容的最大 prompt tokens 模型值：CP=1 567,977；ring 均分 848,041；ring capacity-aware 991,998（动态握手 998,996） | 6.3；008 |
| bptpl / bytes_per_token | 每 token 每层的 KV 字节数（Qwen2-0.5B：512 B/token/层）与每 token 总 KV 字节数（24 层 × 512 = 12288 B/token） | 4.2、6.3；008 |
| crossover | 使 ring prefill 预测时延等于 CP=1 prefill 的临界链路带宽（模型口径）：展开 1187.574–4875.811 kB/s、紧凑 169.653–696.544 kB/s | 6.4；006 |
| GQA wire 膨胀 | 展开传输时 KV 按 GQA group（14/2 = 7）复制，wire 为 7 × 512 = 3584 B/token/层；8/8 worker-request `expanded_matches=True` | 6.4；006 |
| fail-closed | 出错 / 不可判定 / 不可容纳时默认拒绝而非放行：事件校验抛 `EventValidationError`、准入拒绝带字节数、缺 raw 写 `blocked` / `skipped` | 4.5、5.2、5.3 |
| 三层墙 | 准入账本墙（模型级 ~567,977 / ~991,998 tokens）≫ 模型上下文墙（Qwen2-0.5B `max_position_embeddings` = 131072）≫ 物理可达墙（探针最高 32,768） | 6.3；008 |
| baseline / 对照臂 | E2 三臂：ring（固定 CP=2）、cp1（全 CP=1）、adaptive（capacity-aware）；E6 三臂：A 同机同构串行、B 解耦同构单 lane、C 解耦异构两 lane | 6.2、6.6；005、007 |
