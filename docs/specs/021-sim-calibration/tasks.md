# 021 sim-calibration — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit / 命令）。

## 任务

- [x] **S21-open 设计立项（本轮）**：`docs/specs/021-sim-calibration/{spec,plan,tasks}.md` + `docs/specs/README.md` 021 行 + 子图 task/decision（动机剖析六问）/GOVERNS + 根图交接引用。
  - DoD：三级划分、回归集名单、六场景族、四轴、外推分级、冻结门 checklist 落成条款；不含任何实现代码。
- [ ] **S21-1（D1）划分登记与回归集**：`sim/joint/calib/split.py` + 单测（fail-closed：冻结前读 blind 即 raise）；015 全部旧轨迹（`online_v1/v2`、`policy-holdout`、015-policy 校准/留出）登记为 regression；`scenarios.py` 先做 C-1/C-2/C-5/C-6。
- [ ] **S21-2（D2）区分闸与盲测清单**：`gate.py`；每场景族验证可复现分歧，不达标转 regression_only；产出盲测候选清单 + 预注册 JSON 草案（阈值数字在此冻结）。
- [ ] **S21-3（D2）四轴度量**：`metrics.py`（预测误差 §15.8 口径 / Spearman·Kendall+失配归因 / 扣决策开销净损失 / 设备秒产出比）+ 单测手算夹具。
- [ ] **S21-4（D3）冻结门 checklist**：FR-2106 逐项闭合；核对 C0（RL 质量轴）、B0（真机对照字段）、I1（020 账目）依赖状态，未闭合轴标 blocked。
- [ ] **S21-5（D4）正式盲测执行与报告**：一次性执行 + `calib-audit` 复算 verdict；`reports/021-sim-calibration/`；E16/E17 材料；负结果保留。
  - DoD：全部数字可回溯 raw；外推判定按 transfer.py 分级给出边界。

## 汇总（完成后填）

| 任务 | Commit（主仓 / graph） | 验证命令 | 结果 |
|---|---|---|---|
| S21-open | 本 commit | 三件套落盘；README 021 active；子图 task/decision+GOVERNS 行存在 | 设计轮交付 |
