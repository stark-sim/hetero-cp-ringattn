# 011 thesis-repro — M4 论文（大纲→章节）与复现包（一条命令 + reports SHA-256 清单）

状态：closed（2026-12-26 开启并完成；S11-Z 汇总见 tasks.md，图记忆 evidence-thesis-repro-s11-5-20261226 / evidence-thesis-repro-s11-z-20261226）
来源：`docs/specs/000-thesis-program/tasks.md` M4.1（写作大纲→章节，对应 spec 的验收项逐条勾选）+ M4.2（复现包：一条命令跑关键实验；reports/ commit/SHA-256 清单）+ 000 spec §5「验收（论文级）」（正确性 / 调度 / 边界 / RL / 可复现）+ 000 spec FR-9（可复现实验）+ 000 plan §3 M4 行 + 既有 9 份报告（003–010、m0.3）与 `docs/METRICS.md` §1–§13 + `docs/paper/HCP_METHOD_DRAFT_ZH.md`（2026-08-02 方法草稿，只作素材，不改写）。

## 1. 问题

- **十个规格已 closed，但「论文级交付」仍为空**：001–010 交付了 G0 fail-closed、bench harness、调度器 v1、CP=1 数据面、E2/E3/E4/E5/E6/E7 实验与报告；000 tasks 的 M4.1/M4.2 仍是 `[ ]`：没有论文大纲、没有主张台账（主张 ↔ 实验 / 报告 / commit / 诚实边界），也没有把 000 spec §5 五条验收项逐条落到章节与证据上。
- **现有 `docs/paper/HCP_METHOD_DRAFT_ZH.md`（2026-08-02）只是方法草稿**：覆盖 HCP 问题模型 / 算法 / 证明义务 / 评测计划，不含调度系统设计（003/004/005）、RL 扩展（007）、仿真器（010），也不含 E1–E7 实测结果与诚实边界，不能直接当毕设论文。
- **「可复现」还缺一条命令与清单**：各实验有独立脚本（`scripts/run_e2..e7`）与报告，但没有统一入口把「关键实验」串起来；没有一份机器校验的 reports 清单（commit + SHA-256）；论文引用的数字 / 报告路径 / commit 没有自动核对，写作期间容易与报告漂移。
- **验收项未逐条落点**：000 spec §5 五条验收（正确性 / 调度 / 边界 / RL / 可复现）需要一份 claims 台账映射到章节 + 报告 + commit + 诚实边界，才能「逐条勾选」。

既有资产盘点（2026-12-26）：tracked 557 files；9 个规范报告目录（003-scheduler-v1-smoke、004-cp1-smoke、005-e2-dispatch-comparison、006-e4-overhead-bandwidth、007-rl-scheduling、008-e3-capacity-scan、009-e5-homogeneous-baseline、010-e7-simulator、m0.3-two-domain-smoke）各含 `summary.md` + `cmd.txt`；`raw/` 本地有 3–95 文件但被 `.gitignore` 的 `reports/**/raw/` 忽略（m0.3 无 raw）；测试：bench 166 / sim 168 / rl 99（Python），cargo 162 passed（Rust，001 记录）；实验脚本 `scripts/run_e2_dispatch_compare.sh` … `run_e7_simulator.sh`；口径字典 `docs/METRICS.md` §1–§13。

## 2. 用户与场景

- 论文作者：按大纲逐章写作，所有数字 / 结论直接引用既有报告（不新造数据）；claims 台账随时回答「这个主张的证据在哪、边界是什么」。
- 答辩 / 审稿：任何主张可追溯到 `reports/<id>/summary.md` + commit + raw 路径；自动核对脚本验证引用路径 / commit / 关键数字一致。
- 复现者：`bash scripts/reproduce_thesis.sh` 一条命令跑离线验证（清单校验 + 一致性 + 单测 + 语法）；有硬件 / raw 时按 `MODE=experiments` 复跑关键实验（E7 纯离线可跑；E2–E6 需真机 / SSH，缺失记 blocked 不崩）。
- 后续维护者：`python3 -m thesis.cli manifest --check` 防报告漂移。

## 3. 功能需求（FR）

### FR-1101 论文大纲（`docs/thesis/outline.md`）

- 论文题目（暂定）、摘要 / Abstract 要点、8 章 + 附录的章节结构：每章列节标题、要点（3–6 条）、引用资产（报告 / 规格 / 文档相对路径）、字数预算。
- 章节骨架固定为：1 绪论 / 2 相关工作 / 3 异构上下文并行（HCP）模型与正确性 / 4 异构生态调度系统设计 / 5 实现与实验方法 / 6 实验评测（E1–E7） / 7 讨论与有效性威胁 / 8 结论与展望 + 附录（A 复现包 / B 术语表 / C 图表清单）。
- 大纲必须覆盖 000 spec §5 五条验收，并在 outline 中给出「验收项 → 章节」映射表（5/5）。
- 大纲保持指向性描述，不新造数字。

### FR-1102 主张台账（`docs/thesis/claims.md`）

- 每条主张一行：`claim_id`（C-01…）、主张陈述、证据报告（`reports/<id>/summary.md` 相对路径）、commit 短 SHA（在 git 历史中可解析）、关键数字（分隔字符串列表，须逐字出现在该报告 summary 中）、`data_source`（measured / simulator / model-level / archive）、诚实边界。
- 台账覆盖 E1–E7 与调度 / 容量 / 开销 / 同构基线 / RL / 仿真主结论，并含「000 spec §5 验收项 → claim_id → 章节」逐条映射表（5/5，每条至少一个 claim）。
- 台账只引用已入库报告（tracked）；raw 不入库，只写路径。

### FR-1103 论文章节初稿（`docs/thesis/chapters/`）

- `docs/thesis/chapters/` 落盘章节初稿（Markdown；中文正文）：`00-abstract.md`、`01-introduction.md` … `08-conclusion.md`、`appendix-a-repro.md`、`appendix-b-glossary.md`（文件名与 outline 清单一致）。
- 每章：标题 + 正文；引用报告用相对路径 `reports/<id>/summary.md` + 短 commit；所有数值与报告一致；未实测 / 模型级处按报告诚实边界标注；外部文献先以占位（「作者（年），待补引用」）标注，不伪造条目细节。
- 章节素材：HCP 方法与正确性（`docs/paper/HCP_METHOD_DRAFT_ZH.md` + 001/003/004）；调度系统设计（003/004/005/007/008/010）；实验方法（002 + METRICS §1–§13）；评测（003–010 报告）；讨论（各报告诚实边界）。
- 不改 `docs/paper/HCP_METHOD_DRAFT_ZH.md` / `HCP_METHOD_DRAFT.md`（历史草稿保留原样）。

### FR-1104 论文一致性与数字核对（`python3 -m thesis.cli check`）

- 新建 `thesis/` Python 包（纯 Python 3.9 stdlib，零 Rust 改动）：`thesis/consistency.py` + `thesis/cli.py` + `thesis/tests/`。
- 核对规则（fail-closed，任一失败 exit 非 0 并逐条列明）：
  1. claims.md 每行引用的报告路径存在且 git tracked；
  2. 每个 commit 短 SHA 可在 git 历史解析（`git cat-file -e <sha>^{commit}`）；
  3. 每条 claim 的「关键数字」逐字出现在其引用的 summary.md 中；
  4. 000 spec §5 五条验收项在映射表中全部出现（5/5），每条至少一个 claim；
  5. `docs/thesis/chapters/` 章节文件与 outline 章节清单一致（不缺章、存在、非空）；
  6. `docs/thesis/` 下 Markdown 中出现的 `reports/<id>/summary.md` 路径均存在（防断链）。
- 单测 `thesis/tests/test_consistency.py` 覆盖正反用例（缺失文件、错数字、非法 commit、缺验收项）。

### FR-1105 复现清单（`python3 -m thesis.cli manifest` + `reports/REPRO_MANIFEST.md`）

- `thesis/manifest.py` 登记 9 个规范报告：实验号（E0 / E1–E7）、报告目录、生成 commit（来自 cmd.txt 代码基线 + git 历史）、`summary.md` / `cmd.txt` 的 SHA-256、`data_source`、raw 路径（不入库声明）、重跑入口（脚本 + `PHASE` / 命令）。
- `python3 -m thesis.cli manifest --write` 生成 `reports/REPRO_MANIFEST.md`（人读表 + 机器可读 `reports/repro_manifest.json`）；`--check` 重算 SHA-256 逐项比对（漂移 / 缺文件 → 非 0）。
- 清单只覆盖 git tracked 文件；raw 不进清单（只列路径与说明）；m0.3 无 raw 如实记 `no_raw`。

### FR-1106 一条命令复现入口（`scripts/reproduce_thesis.sh`）

- `MODE=verify`（默认）：单机离线、不触网、不依赖 SSH / GPU、不改 tracked 文件：
  1) `python3 -m thesis.cli manifest --check`；2) `python3 -m thesis.cli check`；3) `python3 -m py_compile`（thesis / experiments.bench / sim / rl 核心模块与测试）；4) `python3 -m unittest discover`（bench ≥166、sim 168、rl 99、thesis）；5) `bash -n` 关键脚本（run_e2..run_e7、run_cp1_smoke、run_scheduler_v1_smoke、reproduce_thesis.sh）。
- `MODE=experiments`：按报告清单逐项执行关键实验的文档化入口（E7 仿真离线可跑，`REPORTS_ROOT` 重定向到临时目录避免污染 tracked 报告；E2–E6 真机 / SSH 前置不满足时写 `blocked:<reason>`，不崩）；结果写 `repro_run.json`（默认 `tmp/` 下，可 `REPRO_OUT` 指定；含每实验 status / command / commit / 耗时）；全部跑完 exit 0。
- 脚本 `bash -n` OK，输出含环境快照（git head、python 版本、uname）。

### FR-1107 收尾（S11-Z）

- 000 `tasks.md` M4.1/M4.2 勾 `[x]` + 注记；000 `plan.md` M4 注记；000 `spec.md` 状态 closed；`docs/specs/README.md` 011 closed、000 closed；011 spec 标 closed；tasks 汇总表填满；子图 + 根图 graph-memory evidence（根图 `evidence-hcp-011-thesis-repro-closed-20261226` SUPPORTS thesis task）。

## 4. 非目标（明确不做）

- 不新造实验 / 不补跑新数据（M4 只整理、核对、给复现入口；数字来自既有 003–010 报告与 METRICS）。
- 不写 LaTeX / Word 排版稿（Markdown 初稿；学校模板排版后置）。
- 不写未核验的文献细节：外部引用用占位标注，不编造条目。
- 不改写已 closed 规格的结论与历史；不改 `docs/paper/` 历史草稿；零 Rust 改动。
- 不承诺真机实验在任意机器可跑：E2–E6 需要拓扑 / 主机 / 模型权重，不可达记 blocked；E7 离线可跑但依赖本地 gitignored raw。
- 不把 simulator 输出写成实测；不把单 seed n=1 写成统计显著。

## 5. 验收总则

- `python3 -m py_compile thesis/*.py thesis/tests/*.py` OK；`python3 -m unittest discover -s thesis/tests` 全绿；bench / sim / rl 单测不回归（≥166 / 168 / 99）。
- `bash -n scripts/reproduce_thesis.sh` OK；`bash scripts/reproduce_thesis.sh`（默认 verify）exit 0；`MODE=experiments` 在本机（raw 齐备）E7 可复跑、其余 blocked 不崩。
- `docs/thesis/outline.md`、`claims.md`、`chapters/*` 落盘；`python3 -m thesis.cli check` exit 0；`manifest --check` exit 0；`reports/REPRO_MANIFEST.md` + `reports/repro_manifest.json` 入库。
- 每任务一个 commit + tasks 勾选 + graph-memory evidence（source 含 commit 与命令）；零 Rust 改动；S11-Z 后 011 closed、000 closed。
