# 主张台账（011-thesis-repro / FR-1102）

状态：初稿（2026-12-26）；配套 `docs/thesis/outline.md`（大纲）、`docs/thesis/chapters/`（章节初稿）。

约定：
- 每条主张一行：`claim_id`（C-01…C-20）、主张陈述、证据报告（`reports/<id>/summary.md`）、commit（该报告入库 commit，须在 git 历史可解析）、关键数字（`;` 分隔；检查器只提取其中数字 token（含小数点 / 千分位逗号），逐个断言逐字出现在对应 summary.md 中）、`data_source`（四分级：`measured` 实测 / `simulator` 仿真 / `model-level` 模型级 / `archive` 归档）、诚实边界（一句，取自报告 §诚实边界）。
- 台账只引用已入库报告（tracked）；raw 不入库，只写路径；不新造数字。
- `python3 -m thesis.cli check`（S11-4）自动核对本表（报告存在且 tracked、commit 可解析、数字逐字命中、验收映射 5/5）。

## 1. 主张

| claim_id | 主张 | 报告 | commit | 关键数字 | data_source | 诚实边界 |
|---|---|---|---|---|---|---|
| C-01 | 两域最小可运行性：Mac MPS + laptop RTX 4060 CUDA 经 coordinator 跑通两域 ring 推理（1 请求，256 prompt tokens / 3 decode / 24 层，exit 0） | reports/m0.3-two-domain-smoke/summary.md | 9721aa9 | 256; 3; 24 | measured | 仅最小可运行性（1 请求 / 256 tokens / 3 decode），非性能结果；未产出 bench-event-v1；无 raw |
| C-02 | G1 两域 ring vs 单机 golden：prefill step0 最大绝对差 0.25 < margin 1.625、argmax 一致（576）；step1 margin 0.125 < 跨后端差 0.46875 出现近并列翻转，all_argmax_equal=false | reports/003-scheduler-v1-smoke/summary.md | 85873f2 | 0.25; 576; 1.625; 0.125; 0.46875 | measured | 单 prompt、greedy、3 步；非 bitwise gate；跨后端（MPS vs CUDA bf16）数值噪声预期 |
| C-03 | G3 CP=1 单域 prefill 与单机 golden 逐元素一致（最大绝对差 0.0、argmax=576、margin 1.625、noise/margin=0） | reports/004-cp1-smoke/summary.md | 3f2b5cd | 0.0; 576; 1.625 | measured | 单 prompt（10 tokens）、greedy、仅 prefill step 0、同 Mac MPS 后端；非全局 bitwise gate |
| C-04 | CP=1 两短请求并发无 ring 传输（wall=2993.2 ms ≈ max 2.951 s 而非 sum 5.901 s；ring 命令与 [ring_attention] 行为 0）；同负载 ring 对照 wall=74092.6 ms ≈24.8× | reports/004-cp1-smoke/summary.md | 3f2b5cd | 2993.2; 2.951; 5.901; 74092.6; 24.8 | measured | 单次 n=1；reserve=6000 仅为在 axum 2 MiB body 上限内触发 200k 拒绝；跨 Tailscale 慢链路 |
| C-05 | E2 两域三臂同 trace（seed=7）：ring/cp1/adaptive goodput 0.020/0.555/0.875、TTFT p50 39460.000/1570.000/934.000 ms、window 100379/5406/4569 ms（ring ≈18.6×/22.0×） | reports/005-e2-dispatch-comparison/summary.md | 9e37128 | 0.020; 0.555; 0.875; 39460.000; 1570.000; 934.000; 100379; 5406; 4569; 18.6; 22.0 | measured | 单 trace 4 请求单次 n=1 无显著性；2 域下 ring ≡ 固定 CP=2；short 无 SLO 按 metrics 语义计 met |
| C-06 | adaptive 与 cp1 结构性决策一致（4/4 请求 cp_degree=1、hops=0、[ring_attention] 行 0、无 ring Prefill）；单次 goodput 差（0.875 vs 0.555）来自运行顺序/并发配对/容量抖动，不归因调度 | reports/005-e2-dispatch-comparison/summary.md | 9e37128 | 0.875; 0.555 | measured | 不能据此宣称 adaptive 更快；ring 回退仅 004 模型级单测支撑（本 trace 未触发） |
| C-07 | E3 准入 ceilings（模型级）：CP=1 567,977 / ring 均分 848,041（1.4931×）/ ring capacity-aware 991,998（1.7465×）tokens；动态握手重算 862,037 / 998,996（1.7589×） | reports/008-e3-capacity-scan/summary.md | 58896cc | 567,977; 848,041; 1.4931; 991,998; 1.7465; 862,037; 998,996; 1.7589 | model-level | 模型级准入账本（非物理 30k+）；对 Qwen2-0.5B 绑定约束是模型上下文 131072 而非准入 |
| C-08 | E3 账本核对与物理探针：5 份日志 27 条复算 mismatches=0；两域 CP=1 探针 7 档 512..32,768 全成功（prefill 5183.0→358898.0 ms） | reports/008-e3-capacity-scan/summary.md | 58896cc | 27; 512; 32,768; 5183.0; 358898.0 | measured | 账本核对为 Python 容量模型逐行复算真实 coordinator 日志；探针仅两域 CP=1 / max_tokens=1 单次顺序扫描，最高 32,768，以上为模型口径 |
| C-09 | E4 GQA wire 膨胀 7×：KV 512 B/token/层，展开 wire 3584 B/token/层，8/8 worker-request 逐 block 命中 expanded_matches=True | reports/006-e4-overhead-bandwidth/summary.md | 7dd8ee0 | 512; 3584; 7 | measured | 紧凑 wire 未在协议实施（零 Rust）；decode 字节为模型推导 |
| C-10 | E4 开销分解与带宽敏感（模型口径）：有效带宽 145.438 kB/s（n=186；aggregate 147.661、median 148.6）；crossover 展开 1187.574–4875.811、紧凑 169.653–696.544 kB/s；recv/compute 150.705–788.438、compute_share 0.001267–0.006592 | reports/006-e4-overhead-bandwidth/summary.md | 7dd8ee0 | 145.438; 186; 147.661; 148.6; 1187.574; 4875.811; 169.653; 696.544; 150.705; 788.438; 0.001267; 0.006592 | model-level | 实测 (bytes, recv_ms) 点标定 + 线性模型扫描，非物理限速注入；样本仅 1 次 ring run |
| C-11 | E5 后端可达性审计：MPS + CUDA（white/laptop）+ HIP（pearl）3/4 后端 restored（最小推理 smoke 4439/3908/6963 ms）；NPU archived、sd-1/sd-2 ssh_timeout、a100-4x ssh_auth | reports/009-e5-homogeneous-baseline/summary.md | 6ed481b | 4439; 3908; 6963 | measured | NPU 无主机仅归档；同构多卡 TP blocked 不重试；A100 7B 归档仅作边界引用 |
| C-12 | E5 最强单域同构基线（white RTX 4090，Qwen2-0.5B 同 trace）：goodput 1.9259/s、TTFT p50 24.50 / p99 186.14 ms、TPOT p50 13.00 / p99 20.76 ms、window 2077 ms、容量 22406/20870 MiB | reports/009-e5-homogeneous-baseline/summary.md | 6ed481b | 1.9259; 24.50; 186.14; 13.00; 20.76; 2077; 22406; 20870 | measured | 与 E2 各臂仅同负载描述性并列（硬件/拓扑不同，非因果）；n=1 无显著性 |
| C-13 | E6 环境与后端审计：4/4 主机 restored（white/laptop/local-mac/pearl）；small_add 可学习性探针 pass_rate 0.21875（7/32）signal=true；1.5B not_available | reports/007-rl-scheduling/summary.md | 04837ce | 0.21875; 7; 32 | measured | 单模型 Qwen2-0.5B；Qwen2.5-1.5B-Instruct 全主机 not_available |
| C-14 | E6 三臂对照：samples_per_s A 13.7894 / B 0.7603 / C 1.773，learner 利用率 0.0136 / 0.4338 / 0.979，window 74260 / 1346904 / 550465 ms；staleness 直方图 B {0:544,1:480}、C {0:64,1:192,2:720}，C 丢弃 48（lag 3）；三臂 eval 0.21875→0.8125（Δ +0.59375，26/32） | reports/007-rl-scheduling/summary.md | 04837ce | 13.7894; 0.7603; 1.773; 0.0136; 0.4338; 0.979; 74260; 1346904; 550465; 544; 480; 64; 192; 720; 48; 0.21875; 0.8125; 0.59375; 26; 32 | measured | 单 seed n=1；三臂多因素并列非因果；busy_ms 口径 A 仅 learner update、B/C 含 ssh 往返与 adapter 传输 |
| C-15 | E6 样本守恒与事件流重放：C accepted 976 + discarded 48 == finished 1024；事件流行数 A 2128 / B 2224 / C 2272 与 run json counts 逐 kind 一致；C short step 16（n_samples 16，backlog 128） | reports/007-rl-scheduling/summary.md | 04837ce | 976; 48; 1024; 2128; 2224; 2272; 16; 128 | measured | A 事件流由重放构造（staleness 恒 0）；C 丢弃归因 FIFO 中旧版本租约样本滞后，未放宽阈值 |
| C-16 | E7 仿真器校准与验证误差：3 个 CP=1 profile + ring（145.438 kB/s、wire 3584、layers 24、prefill_compute 57.515 ms、12288 B/token、reserve 1536）；2 节点验证 worst rel err adaptive 149.16% / cp1 43.05% / ring 92.56% / single_4090 161.22%（self_consistency=true） | reports/010-e7-simulator/summary.md | 966288e | 145.438; 3584; 24; 57.515; 12288; 1536; 149.16; 43.05; 92.56; 161.22 | simulator | 模型级输出未调参硬拟合；single_4090 同源 self_consistency 非样本外精度；未建模 coordinator 串行/容量抖动 |
| C-17 | E7 五维 sweep 与策略表：adaptive ≡ cp1 22/22；workers 4→8 饱和（cp1 TTFT p50 38.0 ms）；hetero 衰减 2.65×；bandwidth 最小比值 372.8× @50000（外推 parity ≈18642105 kB/s）；cp1 goodput long_ratio 0.0→0.4918、1.0→0.0318（比 0.0647）；policy 6/6 相同（goodput 0.3657 / slo_met 50 / window 136729） | reports/010-e7-simulator/summary.md | 966288e | 22; 38.0; 2.65; 372.8; 18642105; 0.4918; 0.0318; 0.0647; 0.3657; 50; 136729 | simulator | 模型级单确定性 trace（seed 101，64 请求）；容量墙不生效（adaptive≡cp1 ≠ CP 必须）；ring 模型不乘 speed_scale |
| C-18 | E2 可复现：一键脚本 PHASE=all 复跑三臂；每臂产出 16 条 bench-event-v1 事件（matched 4 / skipped 0），均通过 validate_event；request_map 4/4 对齐 | reports/005-e2-dispatch-comparison/summary.md | 9e37128 | 16; 4; 0 | measured | raw 不入库；跨臂同 trace（seed=7）；arrival 取 coordinator 入队时刻（入队前等待不计 TTFT） |
| C-19 | E7 仿真可复现：PHASE=all 离线整链（calibrate→validate→sweep→analyze）；sweep 合成 trace seed=101、num_requests=64；raw 缺失时对应节写 skipped（fail-closed，不伪造数值） | reports/010-e7-simulator/summary.md | 966288e | 101; 64 | simulator | 仿真非实测；E7 复跑依赖本地 gitignored raw（005/006/009） |
| C-20 | 超容量请求 fail-closed 拒绝：CP=1 下 200000-token 请求入队探测即拒（无 worker 命令、groups_rejected=1）；adaptive 下 250000 双路径不可容亦拒（HTTP 200 + error 文案） | reports/004-cp1-smoke/summary.md | 3f2b5cd | 200000; 250000 | measured | reserve=6000 仅为在 axum 2 MiB body 上限内触发边界；生产默认 1536 未改 |

## 2. 验收映射（000 spec §5）

| 验收项（000 spec §5） | claim_id | 章节 |
|---|---|---|
| 正确性 | C-01, C-02, C-03, C-20 | 第 3 章 / 第 6.1 节 |
| 调度 | C-04, C-05, C-06 | 第 4.3–4.4 节 / 第 6.2 节 |
| 边界 | C-07, C-08, C-09, C-10, C-11, C-12, C-16, C-17 | 第 4.2 节 / 第 6.3–6.5、6.7 节 |
| RL（若做） | C-13, C-14, C-15 | 第 4.6 节 / 第 6.6 节 |
| 可复现 | C-18, C-19 | 第 5.3 节 / 附录 A |

## 3. 覆盖检查（对照 000 plan 实验矩阵 E0–E7）

- E0（最小复现）：C-01；E1（正确性 + fail-closed）：C-02、C-03、C-04、C-20；E2（调度对照）：C-05、C-06、C-18；E3（容量边界）：C-07、C-08；E4（开销与带宽）：C-09、C-10；E5（同构基线）：C-11、C-12；E6（RL 调度）：C-13、C-14、C-15；E7（仿真）：C-16、C-17、C-19。
- `archive` 级证据（`docs/A100_VALIDATION_REPORT.md` 等）只作边界引用，不单列主张。
