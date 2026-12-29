# SDD（Spec-Driven Development）工作约定

本目录承载硕士毕设「异构生态调度系统」的规格驱动开发文档。
代码仓库：`hetero-cp-ringattn`（主仓；图记忆在 `graph-memory/`，总工作区图在上级 `graph-memory/`）。

## 流程

1. **spec**：先写清楚要解决什么、给谁用、可验收的功能需求（FR）与非目标。没有验收标准的条目不许进入 tasks。
2. **plan**：技术方案、改动点（文件/模块）、测试与验证命令、风险与回退。
3. **tasks**：有序、可勾选的任务清单；每个任务 ≤ 1 个提交检查点，含「完成定义（DoD）」。
4. **implement**：按 tasks 顺序实现；每个任务完成即验证（单测/编译/实验），在 tasks.md 勾选并在 graph-memory 记 evidence（source 写 commit / 命令）。
5. **变更**：需求或方案变更时先改 spec/plan 再改代码；一个规格目录内保持 spec→plan→tasks 一致。

## 目录约定

```
docs/specs/<NNN>-<feature>/
  spec.md   # 问题、用户场景、FR、验收、非目标
  plan.md   # 设计、改动点、验证、风险
  tasks.md  # 任务清单与 DoD（勾选驱动）
```

- `000-thesis-program`：毕设总程序（总目标、架构、里程碑、实验矩阵）。
- `001-...` 起：按可独立交付的特性拆分；编号只增不复用。
- 一个特性完成后不改写历史结论，后续变更开新编号并在旧文档标注 `superseded by NNN`。

## 门控与诚实边界

- 任何性能/价值结论必须带可部署基线对照；没有实测就不写进结论。
- 实验证据写 `reports/` 或 `docs/`，摘要写 graph-memory；`source` 必须可追溯（commit / 命令 / 文件）。
- 需求变更、范围扩大时先更新 `spec.md` 的「非目标」与「验收」。

## 规格清单

| 编号 | 名称 | 状态 | 依赖 |
|---|---|---|---|
| 000 | thesis-program | closed | — |
| 001 | g0-fail-closed | closed | 000 |
| 002 | bench-harness-v0 | closed | 000, 001 |
| 003 | scheduler-v1 | closed | 000, 001, 002 |
| 004 | cp1-dataplane | closed | 000, 003 |
| 005 | e2-dispatch-comparison | closed | 000, 002, 003, 004 |
| 006 | e4-overhead-bandwidth | closed | 000, 002, 005 |
| 007 | rl-scheduling | closed | 000, 002 |
| 008 | e3-capacity-scan | closed | 000, 002, 003, 004, 005, 006 |
| 009 | e5-homogeneous-baseline | closed | 000, 002, 003, 004, 005 |
| 010 | e7-simulator | closed | 000, 002, 005, 006, 008, 009 |
| 011 | thesis-repro | closed | 000, 002, 003, 004, 005, 006, 007, 008, 009, 010 |
| 012 | thesis-finalize | closed | 000, 011 |
| 013 | capacity-calibration | closed（首批；S13-4 `[~]`） | 000, 002, 005, 008, 009 |
| 015 | scheduling-core | active（第三轮 A+B 单机真机联调完成；跨机/真实协作见 016） | 000, 007, 010, 013 |
| 016 | elastic-inference | completed（white+laptop 限定轨迹；失败 ring 内释放与扩展矩阵留作边界） | 015 |
| 018 | resident-rl | active（本机质量信号与预注册三臂完成；动态/恢复见 019） | 007 |
| 019 | dynamic-rl | completed（本机动态/独立 PID 恢复；跨机恢复与质量/性能优势未验证） | 018 |
| 020 | shared-pool | completed（单 Mac 正常独立 online+本机 RL 限定范围；跨机/ring/非空 moment 恢复未验证） | 016, 019 |
| 021 | sim-calibration | active（设计立项：三级划分/四轴/外推协议；正式盲测待冻结门） | 013, 015 |
