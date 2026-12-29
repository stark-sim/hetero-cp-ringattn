# 021 sim-calibration — 技术方案

对应 `spec.md` FR-2101…FR-2106。原则：021 是评估制度层，最大化复用 015 已有机制（`sim/joint/*`、`joint-policy-freeze`、决策差异闸、`--check` 复算、预注册格式），新代码集中在 `sim/joint/calib/` 新子包，不改策略语义。

## 1. 总体结构

```
013 画像 / 015 fit 数据 ──→ cost.py 标定（既有）──→ 参数表(来源分级)
                                    │
trace 生成（seed+内容摘要）──→ 三级划分登记 (FR-2101/2102)
   fit / selection / blind         │
   回归集=015 旧轨迹 ──────────────┤
                                    ▼
六场景族配置 C-1…C-6 ──→ 区分闸（仿真内预演, FR-2103）──→ 盲测清单
                                    │
             ┌──────────────────────┼──────────────────────┐
             ▼                      ▼                      ▼
   sim 运行(joint_engine)   真机配对运行(policy_api)   离线最优(offline.py)
             └──────────┬───────────┘                      │
                        ▼                                  │
        四轴度量 calib/metrics.py ←────────────────────────┘
        (预测误差/排序一致性/调度损失/决策开销, FR-2104)
                        ▼
        迁移与外推判定 calib/transfer.py (FR-2105) → reports/021-sim-calibration/
```

## 2. 模块设计（盲测执行轮实现，本轮只定契约）

| 文件（计划） | 内容 | 复用 |
|---|---|---|
| `sim/joint/calib/__init__.py` | `CALIB_SCHEMA_VERSION` | `sim/joint/__init__.py` 惯例 |
| `sim/joint/calib/split.py` | 轨迹三级划分登记表 `hcp-calib-split-v0`：trace_id、级别、seed、任务内容 SHA-256、冻结时间戳；fail-closed（blind 轨迹在冻结前读取即 raise） | `joint-policy-freeze` 的 calibration-only 过滤 |
| `sim/joint/calib/scenarios.py` | C-1…C-6 场景族构造器（负载×资源×到达形态参数化），输出标准 trace + 预期分歧声明 | `sim/joint/schema.py` 任务构造、`reports/015-*` 轨迹格式 |
| `sim/joint/calib/gate.py` | 区分闸：给定场景与策略集，运行仿真验证决策序列/终态指标差异 ≥ 阈值；不达标场景标记 `regression_only` | S15-4 决策差异闸（`test_joint_engine` 分歧闸做法） |
| `sim/joint/calib/metrics.py` | 四轴计算：分项预测误差（§15.8 方向、决策前口径）、Spearman/Kendall + top-k 失配归因、相对五强基线净调度损失（扣决策开销）、设备秒/有效产出（E17） | `policy_online_analysis._prediction_rows`、`experiments/bench/metrics.py:aggregate` |
| `sim/joint/calib/transfer.py` | 外推分级判定：按注册阈值输出 `transferable / bounded / blocked` 及理由码 | `repro_manifest` 的 `blocked:*` 标签惯例 |
| `sim/cli.py` 子命令 | `calib-split` / `calib-gate` / `calib-audit`（盲测一次性复算 + verdict） | `joint-*` 参数与输出风格 |

统计口径：同轨迹 ≥2 次重复交错执行，报告波动区间；排序一致性阈值、失配归因规则在预注册里给数字（执行轮定数，本轮先占位 `[待冻结]`）。

## 3. 阶段

- **D0（本轮）**：设计三件套 + README + 图节点；确定六场景族与四轴契约。
- **D1**：`split.py` + 回归集名单落盘（015 各 raw 登记为 regression）；`scenarios.py` C-1/C-2/C-5/C-6（纯仿真可先行）。
- **D2**：`gate.py` 区分闸运行，产出盲测候选清单 + 预注册 JSON 草案；C-3 需先做独占服务分布校准（依赖 I2 第 1 条协议）。
- **D3**：冻结门 checklist（FR-2106）逐项闭合（含 C0/B0/I1 依赖状态核对），参数冻结文件 + split 摘要哈希登记。
- **D4（盲测轮）**：正式盲测执行、四轴报告、E16/E17 材料；负结果与失效区间如实登记。

## 4. 依赖与风险

| 风险 | 缓解 |
|---|---|
| blind 轨迹被无意回看（污染盲测） | split 登记内容哈希 + 读取守卫 fail-closed；raw 不入 Git，清单只登摘要 |
| 场景产生不了分歧（重蹈 020 无竞争覆辙） | 区分闸前置到 D2；强度先按独占服务分布校准 |
| 排序一致性与绝对误差打架 | 四轴同报；外推判定以排序+净损失为主，MAE 只作归因 |
| C0/B0/I1 未修完导致对应轴不可用 | FR-2106 第 4 条按轴隔离依赖：未闭合的轴跳过并标 blocked，不阻塞其余轴 |
| 运行波动冒充机制差异（015 λ=0 教训） | 相同决策序列下的差异记为方差，不归因机制；配对/交错重复强制 |

## 5. 报告与登记

`reports/021-sim-calibration/`（summary.md + cmd.txt 入库，raw gitignored 并登记进 `LOCAL_ARTIFACTS` 机制）。E16/E17 数字全部可回溯 raw；每 checkpoint 完成即子图 evidence 节点（source 含 commit + 命令）。
