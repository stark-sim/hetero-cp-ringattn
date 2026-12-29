# StandalonePolicy 冻结参数真机联调

## 协议与隔离

- 原始记录：`raw/policy_online_v1.json`；`verdict=local-pass`，`validation_errors=[]`。
- 冻结输入：`../015-policy/raw/policy_freeze_v1.json`；冻结画像与 90 ms TTFT 目标：`raw/online_v2.json`。本轮没有重新画像或调参。
- 五臂均通过 `sim.joint.policy_api.StandalonePolicy`：FCFS、EFT、原 L1(count, λ=1, μ=.5)、联合 count(λ=0, μ=.5)、联合 opportunity(λ=0, μ=.5)。联合两臂风险参数相同，仅 externality 模式不同。
- 先在原 calibration 上完成 5 臂 × 2 次真机执行闸；通过后才构造新的 `policy-holdout`，再运行同一冻结五臂 × 2 次。原 `online_v2` holdout 没有重跑，新留出结果没有用于回改参数。
- B 在性能运行前取得 `RLQualityC` 的明确 Mac 独占许可，全部结束后已明确释放。共 20 个正常运行，未与其他性能运行并发。
- Raw 顶层 `mac_coordination` 记录持有者 `OnlineB`、同伴 `RLQualityC`、授权原文“C 当前没有性能进程，可交由 B 独占”及运行后的释放通知原文。消息没有可用时间戳，故未虚构；该块在 A 复核时从实际协调消息补录，未改动任何性能测量。

## 执行完整性

- 20 个运行全部完成：calibration 每臂 6/6，policy-holdout 每臂 7/7；0 拒绝、0 失败、0 未完成，终态占用均为空。
- 所有已完成输出逐 token 等于独立 CPU 单域参考；无提前准入，每请求仅一个终态，设备只在释放后复用。
- calibration 每运行 42 条事件，新留出每运行 49 条事件。每请求均有 `arrival_ms/arrived_ms/admission_ms/start_ms/first_token_ms/finish_ms/released_ms`、唯一 `decision_id`、完整 candidates、`decision_basis`、绝对 `predicted`、`actual` 和逐字段 `prediction_error_ms`。
- `decision_basis.visible_task_ids` 只含当时已到达且 pending 的请求。新轨迹的到达、输入和输出预算不同于原 calibration/holdout，完整任务与输入 token 在 raw 中。

## 重复结果与负结果

统一窗口 10 秒；交互合格吞吐只计窗口内完成且满足 90 ms TTFT 的带时限请求，无时限交互完成均单列（每运行 1 个）。每格为两次重复的 **均值（最小–最大）**；TTFT 列为各次最近秩统计量的最小–最大值。所有组拒绝/失败/未完成均为 0。

| 轨迹 / arm | 提交/完成 | 交互达标 | 合格吞吐/s | 交互 TTFT p50 / p99 ms | 批 TTFT p50 / p99 ms | 批最长等待 ms | 设备秒 | 决策总耗时 ms | wall ms |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| calibration / FCFS | 6/6 | 0.5 (0–1) | 0.05 (0–0.1) | 92.88–613.61 / 136.66–763.68 | 140.09–514.30 / 151.06–545.43 | 198.10 (5.54–390.67) | 2.536 (1.950–3.122) | 0.895 (0.598–1.191) | 1596.86 (1387.84–1805.88) |
| calibration / EFT | 6/6 | 0 (0–0) | 0 | 128.86–142.01 / 139.76–160.15 | 94.57–129.60 / 177.58–252.45 | 116.61 (113.57–119.66) | 1.868 (1.739–1.996) | 0.733 (0.732–0.733) | 1250.75 (1228.46–1273.05) |
| calibration / L1 ref count λ1 | 6/6 | 1.5 (1–2) | 0.15 (0.1–0.2) | 77.30–120.73 / 135.15–153.00 | 92.30–119.79 / 153.01–153.27 | 11.68 (9.51–13.86) | 1.832 (1.767–1.896) | 0.755 (0.729–0.781) | 1223.12 (1215.20–1231.04) |
| calibration / joint count λ0 | 6/6 | 2 (2–2) | 0.2 (0.2–0.2) | 80.99–89.62 / 129.38–137.86 | 84.72–89.64 / 148.12–149.21 | 6.68 (5.17–8.19) | 1.746 (1.730–1.763) | 0.641 (0.636–0.647) | 1214.11 (1211.90–1216.31) |
| calibration / joint opportunity λ0 | 6/6 | 1.5 (1–2) | 0.15 (0.1–0.2) | 78.72–92.67 / 134.47–172.95 | 78.85–101.03 / 148.10–151.10 | 7.49 (5.23–9.75) | 1.807 (1.752–1.863) | 1.299 (1.240–1.359) | 1219.26 (1209.48–1229.04) |
| policy-holdout / FCFS | 7/7 | 0.5 (0–1) | 0.05 (0–0.1) | 134.97–146.50 / 142.17–237.33 | 143.36–148.01 / 153.51–224.81 | 116.51 (75.53–157.50) | 2.167 (2.064–2.270) | 0.963 (0.891–1.035) | 1266.64 (1258.48–1274.79) |
| policy-holdout / EFT | 7/7 | 0 (0–0) | 0 | 95.99–125.74 / 123.18–156.20 | 126.21–134.10 / 300.26–356.31 | 176.89 (170.80–182.97) | 2.139 (2.137–2.141) | 0.869 (0.838–0.899) | 1311.01 (1275.29–1346.73) |
| policy-holdout / L1 ref count λ1 | 7/7 | 1 (1–1) | 0.1 (0.1–0.1) | 117.42–138.17 / 142.47–154.09 | 133.89–142.91 / 155.34–159.10 | 69.95 (67.67–72.24) | 2.053 (2.012–2.093) | 0.898 (0.853–0.943) | 1266.28 (1260.13–1272.43) |
| policy-holdout / joint count λ0 | 7/7 | 1 (1–1) | 0.1 (0.1–0.1) | 137.12–144.78 / 143.56–177.94 | 130.48–150.39 / 152.68–173.01 | 69.49 (56.72–82.26) | 2.104 (2.043–2.165) | 0.844 (0.839–0.849) | 1262.76 (1261.64–1263.88) |
| policy-holdout / joint opportunity λ0 | 7/7 | 1 (1–1) | 0.1 (0.1–0.1) | 138.03–142.27 / 147.71–175.80 | 136.32–154.98 / 153.08–155.24 | 70.36 (67.01–73.72) | 2.086 (2.055–2.117) | 1.496 (1.461–1.532) | 1267.78 (1265.80–1269.76) |

**负结果与机制边界：** λ=0 时 count 与 opportunity 在每条轨迹、每次重复中的任务—设备决策序列完全相同；新留出的合格吞吐也相同。Opportunity 仍执行第二次候选刷新，决策总耗时约为 count 的 1.77 倍，未观察到服务收益。Calibration 上两者达标数差异发生在相同决策序列下，属于运行波动，不能归因于 externality 模式。两次重复不足以证明其他 arm 间的稳定排序。

## 绝对预测与实际

新留出逐请求 MAE（两次合并，n=14/arm；ms）：

| arm | service MAE | first-token MAE | finish MAE |
|---|---:|---:|---:|
| FCFS | 34.56 | 20.17 | 35.11 |
| EFT | 30.92 | 15.23 | 31.35 |
| L1 ref count λ1 | 20.61 | 12.52 | 20.95 |
| joint count λ0 | 25.52 | 15.83 | 26.07 |
| joint opportunity λ0 | 23.01 | 14.79 | 23.73 |

例：`policy-holdout-r1-joint-opportunity-frozen-lam0` 的 `interactive-0` 选择 MPS，绝对预测 start/first/finish = 0 / 65.66 / 214.14 ms，实际 = 0.68 / 80.56 / 246.55 ms；预测 service=214.14 ms，实际=245.87 ms。Raw 同时保留未选 CPU 候选、`score_ms=214.13983`、`externality_ms=172.207904` 与 λ=0，因此可直接复核“外部性存在但被冻结权重置零”。

### 误差方向口径（A0 对齐，2026-12-30）

METRICS §15.8 规定预测 signed error 为 `predicted − actual`。A 的 `joint-policy-online-audit` 与本报告一律采用该方向；执行器 `experiments/bench/resident.py` 写入 raw 的 `prediction_error_ms` 字段此前为 `actual − predicted`，方向相反，由 B 修正。对同一批新留出 70 条已完成请求逐条复算（`raw/policy_online_v1.json` 的 `predicted_service_ms − service_ms`）：

| 口径 | 符号 | service 偏差均值 (ms) | service MAE (ms) |
|---|---|---:|---:|
| 审计 `predicted − actual`（本文，§15.8） | + | **−25.3846** | 26.9252 |
| 旧 raw `prediction_error_ms` `actual − predicted` | 反 | +25.3846 | 26.9252 |

两口径绝对值与 MAE 完全一致，仅符号相反；`predicted_service_ms` 与绝对 `predicted.service_ms` 零偏差。负值表示引擎**低估**了实际服务时间。旧 raw 的 `prediction_error_ms` 按此说明换算，不重跑真机。

**首 token 预测时点（A0 复核补正）。** service_ms 是与排队无关的计划项，`predicted_service_ms` 天然就是决策前估计。但 TTFT/首 token 涉及准入时刻，存在两个不同口径，此前审计误将二者混用：

| 首 token 口径 | 预测来源 | bias (ms) | MAE (ms) |
|---|---|---:|---:|
| 决策前（正确，本文采用） | `policy_api.decision_detail` 写入 `predicted.first_token_ms`（决策时点 `now_ms`+预测 queue），`− actual` | **−14.9017** | 15.7081 |
| 准入后重构（仅供与旧数对账） | `(admission_ms − arrival_ms) + candidate.per_device.first_token_ms`，用了**实际**准入延迟 | −14.3462 | 15.2495 |

70 条记录全部存在差异，均值仅差 0.5555 ms，但决策前口径才是调度器在选序/放置时可依据的因果信息；准入后重构把决策时不可知的实际排队当作预测，不能用于校准。`policy_online_analysis._prediction_rows` 现以 `predicted` 块为主口径（`first_token_signed_ms`、`ttft_signed_ms`，二者因到达偏移相消而相等），并把准入后重构单列为 `ttft_reconstruct_signed_ms` 保留衔接。无 `predicted` 块的归档记录自动回退到重构并以 `first_token_signed_ms=None` 标记。`joint-policy-online-audit` 复跑（`raw/policy_online_audit_v3.json`）`recomputed-pass`、0 errors。服务时间、决策前首 token、从到达起算 TTFT 三者分开报告，预测时点均为决策前。

### 决策前预测的缺失边界（A0.2 补正，2026-12-30）

复核发现：在内存中删去一条请求的 `predicted` 块后，`first_token_signed_ms.n=69` 而 `ttft_signed_ms.n=70`——旧 legacy 回退把准入后重构值填进了决策前 TTFT 总体，造成两口径样本数不一致、决策前统计被重构值污染。修正后决策前两项（`first_token_signed_ms`、`ttft_signed_ms`）在缺 `predicted` 块时**同时**为 `None`，重构值只留在 `ttft_reconstruct_signed_ms`；审计对两个决策前项输出 `coverage{population, with_decision_prediction, missing_reason}`。本记录 70 条全部带 `predicted` 块，故 `first_token`/`ttft` 决策前 `n=70`、bias 均 −14.9017，与 v3 一致；差异仅在未来遇到 legacy 归档时不再泄漏。

### 配对归因的顺序无关性（A0.1 补正，2026-12-30）

复核发现：`count_vs_opportunity_attribution` 的配对键此前只用 `externality_mode`，使参考臂 count λ=1 与匹配臂 count λ=0 落入同一 `"count"` 桶、后到者覆盖先到者。正序记录里 λ=0 恰好在 λ=1 之后，结果侥幸正确；把 `runs` 反转后 λ=1 覆盖 λ=0，14/14 条归因全部改变，而 verdict 仍 `recomputed-pass`（配对错误不进 validation_errors）。修正后配对身份为完整策略签名 `(externality_mode, lam, mu)`，opportunity 臂只与**冻结参数匹配的 count λ=0 臂**配对，λ=1 参考臂永不参与；缺臂/重复臂/任务缺失记入 `attribution_notes` 而非静默跳过。证明：对同一 `policy_online_v1.json` 正序与反转序 `audit()`，14 条归因逐条相同、count 身份恒为 `('count', 0.0, 0.5)`。因正序记录本就配对 λ=0，修复对既有数值结论**无影响**，只消除潜在顺序依赖。`joint-policy-online-audit` 复跑（`raw/policy_online_audit_v4.json`）`recomputed-pass`、0 errors、14 归因、0 notes。

## 边界

本轮证明 StandalonePolicy 的 decision→execution→outcome→release 闭环及新独立轨迹上的实测结果，不证明 opportunity 的收益。CPU/MPS 共享物理内存，样本量小；跨机、协作执行、故障恢复的新臂复测均未做。旧 `online_v1/v2` 与其结论保持不变。
