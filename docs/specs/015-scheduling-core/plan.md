# 015 scheduling-core — 技术方案

对应 `spec.md` FR-1501…FR-1505。原则：新代码集中在 `sim/joint/` 新包，与 E7 旧引擎并存互不影响；复用面优先，改动面最小。

## 1. 总体结构

```
013 画像/账本 ─┐
E2/E3/E5 raw ──┼─→ sim/joint/resource.py（动态资源视图）      ┐
2026-12-28 复测 ┘                                             │
                                                              ├─→ sim/joint/joint_engine.py（事件循环）
trace_gen / 真机轨迹 ─→ sim/joint/schema.py（任务/方案/决策）──┤        ↑
                                                              │   sim/joint/scheduler.py
RL 阶段任务（018/019 前以 schema 表达）───────────────────────┘   ├ candidates.py（方案生成+可行性）
                                                                  ├ cost.py（代价模型+来源分级）
                                                                  ├ policies.py（L0 基线 + L1 联合策略）
                                                                  └ offline.py（小规模离线最优）
输出：bench-event-v1 兼容事件流 + hcp-decision-log-v0 → metrics.aggregate 扩展 → reports/015-scheduling-core/
```

## 2. 模块设计（新增文件）

| 文件 | 内容 | 复用 |
|---|---|---|
| `sim/joint/__init__.py` | `JOINT_SCHEMA_VERSION` | `sim/__init__.py` 惯例 |
| `sim/joint/schema.py` | 四份 schema 构造函数 + 校验（fail-closed，缺字段不猜） | `experiments/bench/schema.py`（make_event / bench-event-v1）风格 |
| `sim/joint/resource.py` | 从 013 `hcp-device-profile-v0` / `hcp-link-profile-v0` + 复测 raw 构建 DevicePool：五要素预算、速率 profile dict、分方向链路分布（median/IQR 或样本数组）、占用状态机 | `calibration.py:242/:347` 输出结构 |
| `sim/joint/cost.py` | `estimate(task, plan, pool, now) → PlanEstimate`；分解项 + 关键路径修正 + 占用外部性；参数表数据驱动（去掉 `engine._PROFILE_KEYS` 硬编码限制） | `sim/model.py:28–117` 闭式公式、`sim/calibrate.py:171 fit_profile` |
| `sim/joint/candidates.py` | 枚举候选方案（standalone×设备、stage_split、intra_task×子集×chunk 方案、defer 到预测可行时刻、reject、fallback）+ 硬约束可行性过滤 | `experiments/bench/capacity.py:115 allocate_by_capacity`、`:165 plan_chunk_sizes`、`:440 evaluate_standalone_demand` |
| `sim/joint/policies.py` | 策略注册表：8 个 L0 基线 + L1 联合策略（评分 `finish + λ·externality + μ·risk`，λ/μ 配置化）；饥饿上界与配额约束 | `sim/policy.py`（保留为其中一条基线） |
| `sim/joint/offline.py` | ≤4 任务×≤3 设备×时间桶的枚举/DP 参考最优，规模守卫超限直接 raise | 无（新写，stdlib itertools） |
| `sim/joint/joint_engine.py` | 离散事件循环：事件 kinds 扩展 `arrival / decide / prefill_done / stage_done / finished / device_change / link_change / replan`；准入时决策（非到达时定死）；输出决策日志 | `sim/engine.py` 事件语义与确定性约定（heapq + 序号 tie-break，`int(round)` 输出） |
| `sim/joint/scheduler.py` | 决策主逻辑：候选→过滤→估计→评分→承诺；再决策触发器；版本/租约检查器（无状态纯函数） | 语义移植 `rl/scheduler.py:27/:71/:136/:167/:284`，代码独立 |
| `sim/joint/replay.py` | V2 回放与归因：逐请求预测 vs 实际、三类误差分解表 | `experiments/bench/runtime.py:154`、`calibration.correct_timing` 口径 |

**CLI**：`sim/cli.py` 增子命令 `joint-run / joint-sweep / joint-offline / joint-replay / joint-report`，沿用 `--repo-root/--out` 惯例。

**不改动**：`sim/engine.py`、`sim/policy.py`、`sim/model.py`、E7 报告与旧 raw；`rust/` 全仓零改动。

## 3. 数据与实验设计

- **画像输入**：`reports/013-capacity-calibration/raw/{device_profile,link_profile}.json` + `network_recheck_20261228*.json`（本地）；外部节点（Thor/4080S）仅 `profile_pending` 假设配置。
- **负载构造**：`bench/trace_gen.TraceConfig` 扩展任务类（interactive / batch / burst / rl-stage-mix）；固定 seed 生成；到达率、输入输出长度分布、SLO 松紧、混比按 V1 轴网格。
- **验收场景（FR-1505 V1 门槛）**：按 `docs/thesis/plan.md`「第一轮验收场景」实现为具名场景 `scn-contention-01`（批任务占关键设备→交互请求仅少数设备可按时完成→反转到达顺序与混比）。
- **对照公平性**：同组固定模型/画像/轨迹/预算/网络，仅策略不同；增加设备、改变执行器、改变策略三类实验分开。
- **输出**：`reports/015-scheduling-core/raw/`（gitignored）+ `summary.md`（登记 manifest）；METRICS 新增 §15（决策日志、代价分解、三类误差归因口径）。

## 4. 算法空间与推进顺序（不预设终稿）

1. **第一轮（本规格内）**：L1 = 准入时刻联合评分贪心 + 占用外部性 + 再决策 + 饥饿上界；全部判定式可解释。
2. **视证据扩展**：局部搜索（swap/移入移出候选设备）、预留式准入（为高优先级任务保留 headroom）、竞争比分析；仅在 L1 暴露可定位瓶颈时立项。
3. **明确暂缓**：多智能体 RL 调度、去中心化拓扑（蓝图第九节判断维持）。

## 5. 测试与验证命令

- `python3 -m py_compile sim/joint/*.py sim/cli.py`
- 新增 `sim/tests/test_joint_{schema,resource,cost,candidates,policies,offline,engine,replay}.py`（手算夹具、fail-closed、重放确定性、离线最优 ≤ 任一启发式、饥饿上界生效）
- 回归：`python3 -m unittest discover -s sim/tests`、`-s experiments/bench/tests`、`-s rl/tests`、`-s thesis/tests` 全绿；`git diff -- rust/` 为空
- 冒烟：`python3 -m sim.cli joint-run --scenario scn-contention-01 --policy l1-joint`（决策差异断言：不同 policy 在同一轨迹上选择序列不全同）

## 6. 风险与回退

| 风险 | 缓解 | 失败时 |
|---|---|---|
| 代价模型粗 → 排序失真（E7 已见 43–149% 误差） | V2 回放归因 + 参数敏感性；结论限定为相对排序 | 报告限定适用范围，021 校准后再外推 |
| 负载仍无决策冲突 → 策略不可区分 | 验收场景先行构造对抗负载 | 如实记录不可区分（E7 六格先例），不硬造收益 |
| 离线最优组合爆炸 | 硬规模守卫 + 时间桶粗化 | 超限场景只用贪心参照，不做损失声明 |
| 真机执行面漂移（Rust 旧执行器已知限制） | V3 只验决策/计时/释放口径与一条协作路径 | 该路径 blocked/已知限制如实标注 |
| stdlib-only 限制统计质量 | 重复 + 区间用纯 Python 实现 | 若需外部库先请示用户 |
| 侵蚀 E7 基线 | 全部新文件、零旧路径改动 | 回退 = 删 `sim/joint/` 与 cli 子命令注册 |

## 2026-12-29 第二轮

先用固定设备合成反例、原网格和 E2 留出重放检验 A。随后 B 复用 L1 选择器并只开放可执行动作，利用本机模型做实际推理。先核对生命周期，再做多次交错对照。独立推进 018，不等待 021。
