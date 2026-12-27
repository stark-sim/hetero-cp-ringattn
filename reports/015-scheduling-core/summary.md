# 015 异构调度理论与方法 — 第一轮实现与三层验证报告

- commit: `45f5310`
- generated_at: 2026-12-27T17:05:02Z
- 数据来源分级：simulated（scn-contention-01 具名场景）/ measured（013 E2 回放）/ profile_pending（Thor、4080S 外部节点、真机执行面）
- 复现命令见 cmd.txt；raw 全部位于 `reports/015-scheduling-core/raw/`（gitignored）

## 结论（限定适用范围）

1. 决策差异闸全部 PASS：策略间分歧可复现（canonical_json 逐字节稳定），因此允许报告策略间相对排序；绝对数值不外推。
2. 最优策略随负载形态（到达顺序、批量混比）反转，任何「最佳策略」结论必须绑定 cell。
3. L1 消融显示占用外部性项 λ 在 reverse 场景为负收益（抑制了协同计划），该现象如实保留，λ 语义留待第二轮修正。
4. 代价模型对 E2 真机样本仍有显著 prefill 偏差（与 E7 已知 43–149% 误差同级），故所有排序结论限定为相对排序。
5. V3 真机闭环本轮 blocked：节点连通性满足，但 decision→executor 适配器不在 015 第一轮范围。

## V1 仿真网格

### 决策差异闸（V1 gate）

| cell | 策略数 | 不同决策序列数 | 闸 |
|---|---|---|---|
| forward/batch0 | 10 | 4 | PASS |
| forward/batch1 | 10 | 3 | PASS |
| forward/batch2 | 10 | 5 | PASS |
| reverse/batch0 | 10 | 5 | PASS |
| reverse/batch1 | 10 | 5 | PASS |
| reverse/batch2 | 10 | 5 | PASS |

### 各 cell 最优（按 sum-of-completion，越小越好）与排名反转

| cell | best | fcfs sum_finish | 离线最优† | l1 sum_finish | l1 ring准入 |
|---|---|---|---|---|---|
| forward/batch0 | cost-aware-eft | 20495 | 19355 | 14212 | 5 |
| forward/batch1 | capacity-greedy | 28845 | n/a | 28845 | 0 |
| forward/batch2 | edd | 64075 | n/a | 40115 | 0 |
| reverse/batch0 | cost-aware-eft | 11925 | 11915 | 3771 | 5 |
| reverse/batch1 | cost-aware-eft | 20415 | n/a | 12261 | 5 |
| reverse/batch2 | cost-aware-eft | 33995 | n/a | 25841 | 5 |

† 离线最优在「单设备独占、standalone-only」抽象上精确；引擎经 ring 协同执行时实际完成可低于该值——这是模型口径差（S15-3 已记录），不是界被违反；仅 l1 ring准入=0 的 cell 可用离线目标作下界。

排名随负载形态反转（结论必须限定 cell，不得外推为全局最优）：
- forward/0(cost-aware-eft) -> forward/batch1(capacity-greedy)
- forward/1(capacity-greedy) -> forward/batch2(edd)
- forward/2(edd) -> reverse/batch0(cost-aware-eft)

### L1 消融（逐项移除机制：谁受益 / 谁延迟）

cell `forward/batch1`：

| arm | 覆写 | SLO met/viol | max wait (ms) | 设备秒 | interactive p99 TTFT | ring 准入 | defers |
|---|---|---|---|---|---|---|---|
| l1-base | {} | 4/1 | 1780 | 12.945 | 2780 | 0 | 6 |
| l1-no-coop | {"max_group": 1} | 4/1 | 1780 | 12.945 | 2780 | 0 | 6 |
| l1-no-externality | {"lam": 0.0} | 4/1 | 1780 | 12.945 | 2780 | 0 | 6 |
| l1-no-risk | {"mu": 0.0} | 4/1 | 1780 | 12.945 | 2780 | 0 | 6 |
| l1-no-starvation-cap | {"starvation_cap_ms": null} | 4/1 | 1780 | 12.945 | 2780 | 0 | 6 |

cell `reverse/batch1`：

| arm | 覆写 | SLO met/viol | max wait (ms) | 设备秒 | interactive p99 TTFT | ring 准入 | defers |
|---|---|---|---|---|---|---|---|
| l1-base | {} | 4/1 | 1510 | 11.805 | 3010 | 0 | 4 |
| l1-no-coop | {"max_group": 1} | 4/1 | 1510 | 11.805 | 3010 | 0 | 4 |
| l1-no-externality | {"lam": 0.0} | 5/0 | 302 | 6.782 | 468 | 5 | 3 |
| l1-no-risk | {"mu": 0.0} | 4/1 | 1510 | 11.805 | 3010 | 0 | 4 |
| l1-no-starvation-cap | {"starvation_cap_ms": null} | 4/1 | 1510 | 11.805 | 3010 | 0 | 4 |

### V2 三类误差归因

- 可行性错误（仿真内）：静态拒绝 0（其中协同本可承接 0）；defer 后仍准入的等待 6；预测可行但回放缺失实现 0。
- 代价偏差（signed pred-real, ms）：
  - `calibrated`: finish_ms bias=0 mae=0 n=6
  - `projected`: queue_ms bias=0 mae=0 n=6
  - `unknown`: comm_ms bias=0 mae=0 n=6
- 调度损失：见 V1 表（离线最优 vs 各策略 realized sum-of-completion）。

E2/013 真机测量回放（fit/validation 分离后的 prefill 偏差）：

| arm | 状态 | 样本 | prefill 偏差均值 (ms) | 相对误差范围 |
|---|---|---|---|---|
| adaptive | replayed (white) | 4 | 259.814 | 0–2.452 |
| cp1 | replayed (white) | 4 | -344.492 | 0–0.444 |
| ring | replayed (ring) | 4 | -248.016 | 0–0.039 |

- 注意：013 pool carries no model geometry -> full cost.estimate replay is profile_pending (feasibility class measured on 015 fixture pool only)

### V3 真机对照（条件执行）

- 连通性 `white`: reachable
- 连通性 `pearl`: reachable
- 判定：blocked (scope)
- 原因：节点可达性与有线直连条件满足，但 decision→executor 适配器不在 015 第一轮实现范围（rust/ 全仓零改动约束，plan.md §6 V3 仅验收闭环且允许如实 blocked）；真机闭环列入下一轮，与 021 校准合并执行。

## 失败与负收益记录

- l1-no-externality 在 reverse/batch1 优于 l1-base（SLO 5/0 vs 4/1、设备秒 6.8 vs 11.8）：
  占用外部性在该负载形态抑制了正确的协同准入，属于本轮已知负结果，不做掩盖。
- forward/batch1 消融各 arm 无差异：该 cell 饥饿上界与风险项未被触发，
  记录为「机制未激活」而非「机制无效」。
- 013 池无模型几何 -> cost.estimate 真机可行性回放 profile_pending（不硬造数字）。

## 指标口径

见 `docs/METRICS.md` §15（决策日志、代价分解、三类误差归因、SLO 合格 goodput、
分组尾延迟、调度损失、设备秒）。

