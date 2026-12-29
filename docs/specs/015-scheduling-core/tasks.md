# 015 scheduling-core — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit / 命令）。

## 任务

- [x] **S15-open 规格开启（研究设计）**：`docs/specs/015-scheduling-core/{spec,plan,tasks}.md` + `docs/specs/README.md` 015 行 + 子图 task/decision/GOVERNS + blueprint 范围恢复段。
  - DoD：spec/plan/tasks 一致；动机六问入 decision 节点；根图方向纠正节点（用户已记）被引用。
- [x] **S15-1 统一描述 schema 与装载（FR-1501）**：`sim/joint/{__init__,schema,resource}.py` + `sim/tests/test_joint_schema.py` / `test_joint_resource.py`；013 画像与 2026-12-28 复测 raw → DevicePool；决策日志与重放约定。
  - DoD：四 schema fail-closed 单测；同输入重放逐字节一致；外部节点仅 `profile_pending`。
- [x] **S15-2 代价模型与标定（FR-1502）**：`sim/joint/cost.py` + 单测；参数数据驱动（兼容 E7 profile 字段并扩展通信/迁移/外部性项）；013 + E2/E3 raw 标定并输出逐参数误差与来源分级。
  - DoD：手算夹具；校准/验证集分离；关键路径修正不重复计时；provenance 标注进产出 JSON。
- [x] **S15-3 基线策略 + 离线最优（FR-1503）**：`sim/joint/{policies,offline}.py` + 统一 runner + 单测；FCFS+first-fit 与 E7 引擎同轨迹结果一致（回归锚点）。
  - DoD：≥8 条 L0；小实例离线最优 ≤ 任一启发式目标值；规模守卫 raise。
- [x] **S15-4 联合调度器（FR-1504）**：`sim/joint/{scheduler,joint_engine}.py` + `sim/cli.py joint-*` 子命令 + 单测；准入时决策、再决策触发、饥饿上界、版本/租约检查器。
  - DoD：`scn-contention-01` 上不同策略产生**可复现的**不同决策序列（决策差异闸）；逐请求决策日志完整；反转到达顺序实验可跑通。
- [x] **S15-5 三层验证与报告（FR-1505）**：`sim/joint/replay.py` + V1 sweep（扩展轴）+ V2 回放归因 + V3 真机对照（条件执行，如不可达如实 blocked）；`reports/015-scheduling-core/{summary.md,cmd.txt}`；`docs/METRICS.md` §15；thesis manifest/consistency 登记。
  - DoD：三类误差归因成表；消融逐项给出「谁受益、谁延迟、是否依赖丢弃难请求」；指标含 SLO 合格 goodput / 分组尾延迟 / 调度损失 / 决策开销 / 设备秒；数字全部可回溯 raw；失败与负收益保留。
- [x] **S15-Z 收尾**：tasks 勾选/汇总、README 015 状态、spec 状态、子图 + 根图 evidence、提交。
  - DoD：任务表与实际状态一致（未达成项 `[~]` 并说明）；evidence source 含 commit/命令；全量回归绿。

## 汇总（完成后填）

| 任务 | Commit（主仓 / graph） | 验证命令 | 结果 |
|---|---|---|---|
| S15-open | `a5f81cf` / `e346b99` | spec/plan/tasks 落盘；README 015 active；子图 task/decision（动机剖析六问）+ GOVERNS；blueprint 范围恢复段 | OK |
| S15-1（FR-1501） | `9386b38` / `647b6fa` | `unittest discover -s sim/tests`（test_joint_schema/test_joint_resource）；四 schema fail-closed；同输入 canonical_json 逐字节一致 | OK；外部节点仅 `profile_pending` |
| S15-2（FR-1502） | `6a56d3e` / `cb7d280` | 手算夹具单测；`cost.estimate` fail-closed；校准/验证 split；provenance 标签入产出 JSON | OK |
| S15-3（FR-1503） | `a2c9841` / `ff44e48` | 9 条 L0 + 离线最优小实例界；fcfs-firstfit 与 E7 `simulate(cp1, fcfs)` 同轨迹回归锚点；规模守卫 raise | OK |
| S15-4（FR-1504） | `62b7e44` / `45f5310` | `test_joint_engine` 25 项：分歧闸（两变体决策序列可复现地不同）、逐请求决策日志完整、defer/饥饿/版本租约机制 | OK；反转到达实验可跑通 |
| S15-5（FR-1505） | `cc9ec4a` / `0285186` | `joint-sweep`（闸 6/6 PASS、3 排名反转）；`joint-replay` / `joint-replay-e2`（三类误差成表）；`joint-report`；`manifest --check`（10 reports PASS）；`test_joint_replay` 15 项 | OK；λ 负收益与 V3 blocked(scope) 如实保留；METRICS §15 固化口径 |
| S15-Z | 本 commit / 见 graph | README/spec 015 closed、本汇总表、子图 + 根图 evidence；全量回归 sim 328 / bench 189 / thesis 57 / rl 99 OK；`git diff -- rust/` 空 | 015 第一轮 closed；第二轮（λ 语义修正、V3 decision→executor 闭环）与 021 合并立项 |

## 2026-12-29 第二轮

- [x] A 准入反例、同口径基线、留出回放与报告重跑。见 reports/015-round2/summary.md，sim 332 项通过。
- [x] B 常驻派发、计时、回收与重用。单 Mac CPU + MPS，各 6 请求 × 三策略，故障释放另用测试验证。
- [ ] B 扩展至跨机与真实协同路径。
- [x] C 稀缺资源、预测不确定性与算法对照。A+B 完成软/硬稀缺反例、同规则 count/opportunity/risk 消融、StandalonePolicy 真机接入与冻结参数新留出；20 runs 独立复算通过，λ=0 时机制无增量且机会成本开销更高，负结果保留。见 reports/015-policy/、reports/015-online/raw/policy_online_v1.json 与 METRICS §15.8。

## 2026-12-29 第三轮验证

- `joint-policy-freeze`：calibration-only 选择 opportunity λ=0、μ=0.5；原 holdout 不再作为调参后盲验。
- B 真机 calibration→独立 policy-holdout，5 臂×2 次×2 轨迹共 20 runs；A `joint-policy-online-audit` 独立复算 `recomputed-pass`，0 errors。
- A+B 组合定向检查：128 项 OK；B 最终 resident/policy-api 检查：12 项 OK。
- 跨机与真实协作仍未关闭。C 交付后已完成三线集成验收：A/B/C 组合 143 项 OK，RL 三档 `--check` 均通过；C 的 2/3、seed 17 pipeline GPU hang 与首个无效目录保留，详见 reports/015-policy/summary.md 最终三线节和 018 spec。

## 2026-12-30 第四轮（交接 P0 修复）

- [x] **A0 预测误差方向与时点对齐**：审计与报告口径统一为 METRICS §15.8 的 `predicted − actual`；旧 raw `prediction_error_ms`（`actual − predicted`）逐条对账。新留出 70 条：service bias −25.3846、MAE 26.9252。复核发现首 token/TTFT 混用预测时点——纠正为**决策前** `predicted.first_token_ms` 口径（bias −14.9017、MAE 15.7081），准入后重构（−14.3462、15.2495）单列仅作对账。`policy_online_analysis._prediction_rows` 输出 `first_token_signed_ms`/`ttft_signed_ms`（决策前）+ `ttft_reconstruct_signed_ms`，无 `predicted` 块回退并标记。`joint-policy-online-audit` 复跑（`raw/policy_online_audit_v3.json`）`recomputed-pass` 0 errors。测试夹具加决策前 `predicted` 块使两口径可区分，sim 344 项 OK。执行器写侧方向留待 B0。
- [x] **I0 补充（集成）本机工件清单**：`scripts/local_artifact_manifest.py` 生成 `reports/LOCAL_ARTIFACTS.md`（路径/大小/mtime/SHA-256/入库 commit/恢复入口，9 条线 188 个 gitignored 工件 + 3 个 .pt checkpoint + `models/` 标识）与 `reports/LOCAL_ARTIFACTS.sha256`（`shasum -a 256 -c` 全 188 项 OK）。原始数据仍不入 Git。已知告警入清单：019 checkpoint 覆盖态、020 reclaim 重复计入、旧 `prediction_error_ms` 方向、Qwen2.5-7B 权重不完整（仅 `.cache` 残片，需重下载）。
