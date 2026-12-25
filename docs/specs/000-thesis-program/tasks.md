# 000 thesis-program — 任务清单（WBS）

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每项完成后在此勾选并在图记忆写 evidence。

## P0 立项与规格

- [x] **P0.1 方向与动机落图**（2026-12-24）：根图 `task-thesis-hetero-ecosystem-scheduling-20261224`、`decision-thesis-hetero-scheduling-direction-20261224`（PART_OF + GOVERNS 边）。
- [x] **P0.2 SDD 规格体系**：`docs/specs/README.md` + `000-thesis-program/{spec,plan,tasks}.md`。
- [x] **P0.3 实验矩阵与指标字典**：把 E1–E7 开展成字段级 metrics（goodput、TTFT/TPOT 分位、注入计数、峰值显存、传输字节、staleness 等）与报告模板。→ 并入 `002-bench-harness-v0`（`docs/METRICS.md`，2026-12-24 完成）。

## M0 可信基座

- [x] **M0.1 001-g0-fail-closed**（子规格 `docs/specs/001-g0-fail-closed/`）：五项 P1 修复 + 负对照。
- [x] **M0.2 bench harness v0**：混合负载生成器（短/长请求 trace）、统一 JSONL 日志、延迟/显存/字节统计脚本，落 `experiments/bench/`。→ `002-bench-harness-v0`（2026-12-24 完成；31 tests OK）。
- [x] **M0.3 本地两域最小复现**：Mac MPS worker + laptop 4060 worker 跑通现有 coordinator 路径，并记录命令与原始日志（产出 002 规格前的冒烟记录）。（2026-12-24 完成：`reports/m0.3-two-domain-smoke/summary.md`）

## M1 调度器 v1（对应 003-scheduler-v1）

- [x] **M1.1 资源注册与能力模型**：worker 握手扩展（容量、后端、链路提示）+ 注册表。（2026-12-25 完成：003 S1-1 `8a1cd1e`）
- [x] **M1.2 准入模型**：P 侧 KV/workspace + D 侧完整 KV 估算，以实测校准；接 `ActiveKvReservation`。（2026-12-25 完成：003 S1-2 `a3c4d94`；`docs/CAPACITY_MODEL.md`）
- [x] **M1.3 请求池 CP=1 + 弹性 CP 组生命周期**：组建立/释放可观测；G1/G2 实验（当前 commit 正确性 gate + 30k 准入）。注：003 交付控制面（请求池、组状态机、拒绝/策略/可观测），多域 ring 上每请求 CP=1 单域数据面需 worker 数据面改造，拆到 004 规格承接（见 003 spec §4 非目标）。（2026-12-25 完成 003 S1-4 `308980f` / S1-5 `85873f2`：控制面 + 两域冒烟与 G1/G2 记录 `reports/003-scheduler-v1-smoke/`；G2 为模型级证据，30k 物理 run 受限于 Tailscale 实测带宽 0.1–0.2 MB/s；CP=1 单域数据面归 004）；2026-12-25 004 完成：每请求 CP=1 单域数据面 + 域互斥 + 多域并发，两域冒烟与 G3 logits 记录 `reports/004-cp1-smoke/`（S4-1 `ed26a04` / S4-2 `8bd97fa` / S4-3 `f89785a` / S4-4 `d2b63fc` / S4-5 `3f2b5cd`）
- [x] **M1.4 策略接口与 FCFS/容量贪心策略**：（2026-12-25 完成：003 S1-3 `c9a325d`；三策略 fcfs/capacity-greedy/slo-aware）

## M2 对照与边界

- [x] **M2.1 调度策略对照（E2）**：静态 ring / 仅 CP=1 / 池+固定 CP=2 / 池+自适应。→ 005-e2-dispatch-comparison（2026-12-25 开 spec；同日完成：`reports/005-e2-dispatch-comparison/summary.md`，S5-1 `7b12dc2` / S5-2 `7b7616d` / S5-3 `d3f3a99` / S5-4 `9e37128`。两域三臂 ring/cp1/adaptive 同 trace（seed=7 n=4）单次实跑：adaptive goodput 0.875 / slo_met 4 / TTFT p50 934 ms，cp1 0.555 / 3 / 1570 ms，ring 0.020 / 2 / 39460 ms（窗口 100.4 s）。诚实边界：2 域下固定 CP=2 ≡ ring（无独立臂，以 ring 代表）；adaptive 结构上 ≡ cp1（全 `cp_degree=1`、无 ring 回退），单次 wall-clock 差异归因预热/并发配对/容量抖动，n=1 无显著性；ring 受 Tailscale 0.1–0.2 MB/s 拖累；adaptive ring 回退仍为 004 S4-5 模型级证据）
- [x] **M2.2 开销分解与带宽敏感（E4）**：传输字节、阶段耗时、限速注入曲线；GQA wire 修正影响评估。→ 006-e4-overhead-bandwidth（2026-12-25 开 spec；同日完成：`reports/006-e4-overhead-bandwidth/summary.md`，S6-1 `e1c4397` / S6-2 `2b513eb` / S6-3 `7dd8ee0`。零 Rust 改动；复用 005 S5-4 ring raw 的 4 请求 × 2 worker × 24 层：GQA wire 核对 `expanded_matches=True`、`two_worker_chunk_sum_matches=True`、膨胀 7×（每层 186368/182784/68096/71680 B = peer_tokens 52/51/19/20 × 512 × 7）；带宽标定 145.438 kB/s（n=186，剔除 `avg recv=0.00ms` 舍入层 6 条）；crossover 对 cp1 prefill baseline 1704/942/1435/815 ms：展开 1187.6–4875.8 kB/s、紧凑 169.7–696.5 kB/s（模型口径）；decode 单步字节模型推导 43008/6144 B/域。诚实边界：带宽曲线为实测标定 + 线性扫描模型，非物理限速注入（dnctl/pfctl/tc 需 root）；单次 run 无显著性；仅 Qwen2-0.5B 几何；admit_ms 含 ring 串行排队等待）
- [x] **M2.3 容量边界扫描（E3）**。→ 008-e3-capacity-scan（2026-12-25 开 spec；同日完成：`reports/008-e3-capacity-scan/summary.md`，S8-open `c6c7877` / S8-1 `f384e37` / S8-2 `7b3bfa0` / S8-3 `36ab1b5` / S8-3x `58896cc` / S8-4 `6f00eea`。零 Rust 改动；离线容量扫描（Qwen2-0.5B bptpl=512，raw=[8192,6505]，reserve 1536）：ceilings CP=1 567,977 / ring 均分 848,041（1.4931×）/ ring capacity-aware 991,998（1.7465×），动态握手重算（raw=[8192,6587]）567,977 / 862,037 / 998,996（1.7589×）；5 份真实准入日志（004-cp1 4 + 005 各 5 + probe 8）checked=27 mismatches=0；物理探针（两域 CP=1，max_tokens=1，timeout 420s）扩展 ladder 512..32,768 7/7 成功，prefill 5.2→8.7→17.4→34.9→71.5→160.6→358.9 s，最高档 32,768 wall 359.8s / p_kv=402,653,184 B。诚实边界：三类墙分开（准入账本墙 ≫ 模型上下文墙 131072 ≫ 物理可达墙）；>32,768、批量/并发、CP=2 ring 与 7B/3B 均未物理实测（模型级），单次扫描无统计显著性；MPS 30k「不可行」原假设被 32,768 单请求实证修正）
- [x] **M2.4 同构基线与外部效度（E5）**：尽力恢复 3/4 后端；否则标注归档证据边界。→ 009-e5-homogeneous-baseline（2026-12-25 开 spec；同日完成：`reports/009-e5-homogeneous-baseline/summary.md`，S9-1 `31c0786` / S9-2 `2d068d6` / S9-3 `16621ba` / S9-4 `6ed481b`。零 Rust 改动；FR-901 审计 4 后端/8 主机：3/4 restored（mps local-mac + cuda white 4090/laptop 4060 + hip pearl gfx1200，smoke 4439/3908/6963 ms ok），npu archived（36 条归档引用），sd-1/sd-2 blocked:ssh_timeout、a100-4x blocked:ssh_auth（仅 7B）；FR-902 最强单域 white 4090 同负载（005 trace sha 61c6a6cc 一致，Qwen2-0.5B bf16）：goodput 1.9259/s、TTFT p50 24.50/p99 186.14 ms、TPOT p50 13.00/p99 20.76 ms、4/4 finished slo_met 4、window 2077 ms、capacity 22406/20870 MiB（同脚本改前另一次 goodput 1.9831，run-to-run 波动）；laptop 4060 回退路径修 2 bug 后开发期实测 0.4798/s（正式 raw 仅 white）；FR-903 homog blocked 不重试（sd-1/sd-2 ssh_timeout、a100-4x ssh_auth+7B），归档 docs/A100_VALIDATION_REPORT.md 仅作同构多卡可行边界。诚实边界：同负载/同模型/同精度三约束；E5 single（单卡 4090）vs E2 两域（MPS+4060）仅描述性并列非因果；n=1 无显著性；不跑 7B/3B、不改 infra.yaml）
- [x] **M2.5 离散事件仿真器（E7）**：用实测参数校准，扫 worker 数/异构度/带宽/混合比/配额。→ 010-e7-simulator（2026-12-25 开启；同日完成：`reports/010-e7-simulator/summary.md`，S10-open `2fdf2e4` / S10-1 `4de8dae` / S10-2 `5dd6cec` / S10-3 `7349854` / S10-4 `1f33873` / S10-5 `966288e`。零 Rust 改动（纯 Python 3.9 stdlib `sim/`）；FR-1001 校准 3 profiles（laptop-4060 / mac-mps / white-4090 拟合 + 残差 + 6 来源 sha256）+ ring（145.438 kB/s、wire 3584 B/token/layer、layers 24、prefill_compute 57.515 ms、decode_compute null→0）+ capacity（12288 B/token、reserve 1536）；FR-1002 离散事件引擎（heapq；cp1/ring/adaptive × fcfs/capacity-greedy/slo-aware，`bench-event-v1` + `data_source=simulator:e7-discrete-event`）；FR-1003 2 节点验证误差（4 臂 sim vs 005/009 如实未调参；`self_consistency` 仅 single_4090）；FR-1004 五维 sweep 66 点 + policy 表 6 行（adaptive ≡ cp1 22/22——容量墙不生效；workers 4→8 饱和；ring k=1 退化；hetero 2.65×；bandwidth ring/cp1 TTFT 372.8×@50000、外推 parity ≈18.6M kB/s；long_ratio goodput 0.0647；quota cp1 全同；policy 6/6 相同因基准负载轻）；FR-1005 报告 6 节 summary.md + cmd.txt + `docs/METRICS.md` §12。诚实边界：模型级非实测、单 seed 无显著性；未建模 coordinator 串行/冷启动/抖动、slots 纯配额；ring decode compute 0 且不乘 speed_scale；容量墙不生效 ≠「CP 必须」（Qwen2-0.5B 绑定约束是上下文 131072）；不做 RL（归 M3））

## M3 RL 扩展（007-rl-scheduling，2026-12-25 开 spec；006 编号用于 006-e4-overhead-bandwidth，008 编号用于 008-e3-capacity-scan，009 编号用于 009-e5-homogeneous-baseline，原 005 编号用于 005-e2-dispatch-comparison）

- [ ] **M3.1 解耦 rollout/learner 调度原型**：adapter 版本/租约、staleness 上限。→ 007-rl-scheduling（2026-12-25 开 spec；同日 S7-1 `1552a89` / S7-2 `cbc6b97` / S7-3 `163f292` / S7-4 报告。零 Rust 改动；FR-701 审计 4 主机（white cuda / laptop cuda / local-mac mps·mlx / pearl hip）4/4 restored，base task `small_add` pass_rate 0.21875（signal=true）；FR-702 `rl-event-v0` 8 类事件 + lease/版本/`lag=consume_version−policy_version ≤ max_staleness` 过滤（否则 `sample_discard_stale`）+ 重放/selftest 确定性；FR-703 三臂实测基线（Qwen2-0.5B，16 步，samples_per_step 64，单 seed）：A co-located 同构 samples_per_s 13.7894 / util 0.0136 / staleness 恒 0；B 解耦同构（white learner + laptop cuda rollout）0.7603 / 0.4338 / staleness {0:544,1:480}；C 解耦异构（white + CUDA/MPS·MLX 池，2 lanes 动态 pull，backpressure backlog 128）1.773 / 0.979 / staleness {0:64,1:192,2:720} + 48 discard lag3 + short step 16；三臂 eval 0.21875→0.8125；FR-704 `reports/007-rl-scheduling/{summary.md,cmd.txt}` 6 节 + `docs/METRICS.md` §13；诚实边界：小规模单 seed n=1、0.5B、手写 torch LoRA + GRPO-lite 非算法创新、三臂多因素并列非因果、1.5B 未就位、rollout 走 ssh base64 非 HCP 数据面）
- [ ] **M3.2 小规模 RL 三组对照（E6）**：0.5B/1.5B LoRA。→ 007-rl-scheduling（2026-12-25 开 spec；同日 S7-3 `163f292` / S7-4 报告。真实三设备实测（`data_source=measured:e6-rl`，raw `reports/007-rl-scheduling/raw/` 被 gitignore）：0.5B 完成 A/B/C 三组对照（同构 co-located / 解耦同构 / 解耦+异构 rollout 池 CUDA+MPS/MLX），eval reward 0.21875→0.8125（三臂 final 全等 26/32，Δ +0.59375）；**1.5B 未覆盖**：Qwen2.5-1.5B-Instruct 在 4 主机均 not_available（audit `model_1_5b`，如实记 blocked 不降级冒充）；LoRA 为手写 torch `rl-lora-v0`（r8/alpha16/q,k,v,o，无 peft；MLX 侧经 `rl/adapter_convert.py` 转 safetensors 供 `mlx_lm` 加载）；单 seed n=1 无显著性）

## M4 论文

- [ ] **M4.1 写作大纲→章节**（对应 spec 的验收项逐条勾选）。
- [ ] **M4.2 复现包**：一条命令跑关键实验；reports/ commit/SHA-256 清单。
