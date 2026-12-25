# 011 thesis-repro — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S11-open 规格开启**：`docs/specs/011-thesis-repro/{spec,plan,tasks}.md` + `docs/specs/README.md` 规格行 + 000 `tasks.md` M4 注记 + 子图 task/decision/evidence（动机剖析六问）。
  - DoD：spec/plan/tasks 落盘且互相一致；README 加 011 active 行；000 M4 注记 011；子图 task 节点（DEPENDS_ON 007/010）、decision（PART_OF + preference GOVERNS）、evidence（SUPPORTS）；主仓 commit + 子图 graph commit 均 push。
- [x] **S11-1 论文大纲与主张台账（FR-1101 / FR-1102）**：`docs/thesis/outline.md`（题名、摘要要点、8 章 + 附录骨架、每章要点/素材/字数预算、验收项 → 章节映射 5/5）+ `docs/thesis/claims.md`（C-01… 主张台账：报告路径 / commit / 关键数字 / data_source / 诚实边界；000 spec §5 验收映射 5/5）。
  - DoD：outline 章节清单与 plan §1 一致；claims 覆盖 E1–E7 与 5 条验收项，每条引用已入库报告 + 可解析短 commit + 数字逐字可核；不新造数字。
- [x] **S11-2 论文章节初稿（上）：摘要 + 第 1–4 章（FR-1103）**：`docs/thesis/chapters/{00-abstract,01-introduction,02-related-work,03-hcp-model,04-scheduling-design}.md`。
  - DoD：5 个文件落盘、非空；第 1–4 章按 outline 要点展开；数字引用与 claims 一致；文献用占位「作者（年），待补引用」；引用报告路径全部存在。
- [x] **S11-3 论文章节初稿（下）：第 5–8 章 + 附录（FR-1103）**：`docs/thesis/chapters/{05-implementation-method,06-evaluation,07-discussion,08-conclusion,appendix-a-repro,appendix-b-glossary}.md`。
  - DoD：6 个文件落盘、非空；E1–E7 数值与报告一致（第六章表格）；含诚实边界与有效性威胁；附录 A 指向 repro 入口与清单；outline 章节清单与 chapters 文件一致。
- [x] **S11-4 论文一致性与数字核对（FR-1104）**：`thesis/{__init__,consistency,cli}.py` + `thesis/tests/test_consistency.py`；`python3 -m thesis.cli check` 通过。
  - DoD：`py_compile` OK；`unittest discover -s thesis/tests` 全绿（正反用例覆盖 6 条规则）；`python3 -m thesis.cli check` exit 0（当前 docs/thesis 通过）；缺报告 / 错数字 / 坏 commit / 少验收项 / 缺章节 / 断链均报错 fail-closed。
- [x] **S11-5 复现包：清单 + 一条命令（FR-1105 / FR-1106）**：`thesis/manifest.py` + `thesis/tests/test_manifest.py` + `reports/REPRO_MANIFEST.md` + `reports/repro_manifest.json` + `scripts/reproduce_thesis.sh`。
  - DoD：`python3 -m thesis.cli manifest --write` 生成清单；`--check` exit 0；`bash -n scripts/reproduce_thesis.sh` OK；`bash scripts/reproduce_thesis.sh`（MODE=verify）exit 0（manifest check + thesis check + py_compile + 4 套 unittest 不回归 + bash -n）；`MODE=experiments` 本机 E7 复跑 ran / 其余 blocked，`repro_run.json` 落盘且不改 tracked 文件。
- [x] **S11-Z 收尾**：000 `tasks.md` M4.1/M4.2 勾选/注记、000 `plan.md` M4 注记、000 `spec.md` closed、`docs/specs/README.md`（011 closed、000 closed）、spec 011 标 closed、tasks 汇总表、子图 + 根图 graph-memory evidence（2026-12-26 开启；2026-12-26 完成）。
  - DoD：011 closed；000 closed；主仓/子图 commit push；根图 evidence 落盘。

## 汇总（完成后填）

| 任务 | Commit（主仓 / graph） | 验证命令 | 结果 |
|---|---|---|---|
| S11-open | `85ddd2f` / `0e4023b` | spec/plan/tasks 落盘；README 011 active；000 M4 注记；子图 task/decision/evidence | OK |
| S11-1（FR-1101/1102） | `9a321ef` / `33e787a` | `docs/thesis/outline.md`（11 章 + 验收映射 5/5）；`docs/thesis/claims.md`（C-01..C-20 报告/commit/数字/data_source/边界） | OK；数字逐字可核，不新造数字 |
| S11-2（FR-1103 上） | `3751c80` / `3bee1ba` | 5 章节文件（00-abstract..04-scheduling-design）落盘非空；报告引用存在；文献占位 | OK |
| S11-3（FR-1103 下） | `311027f` / `d68ea35` | 6 章节文件（05..08 + 附录 A/B）落盘非空；E1–E7 数值与报告一致；outline 11=11 | OK；745 行；9 报告引用；占位 `reports/<id>/summary.md` 保留 |
| S11-4（FR-1104） | `b532d1b` / `1fb745e` | `py_compile`；`unittest discover -s thesis/tests`（13 tests OK）；`python3 -m thesis.cli check [--json]` | exit 0；6/6 PASS，0 errors / 0 warnings（20 claims、127 数字 token、验收 5/5、11 章一致、9 引用不断链） |
| S11-5（FR-1105/1106） | `b987b9f` / `82e8b88` | `python3 -m thesis.cli manifest --write` / `--check`；`bash -n scripts/reproduce_thesis.sh`；`bash scripts/reproduce_thesis.sh`（verify）；`MODE=experiments` | verify exit 0 5/5 步（thesis 26 / bench 166 / sim 168 / rl 99）；experiments E7 ran 630 ms、E2–E6 blocked:remote_disabled；`tmp/repro_run.json` 落盘，tracked 零改动 |
| S11-Z | 本 commit / 见 graph | 000 M4.1/M4.2 勾选+注记、000 plan M4 注记、README 000/011 closed、spec 000/011 closed、汇总表、子图+根图 evidence | 011 closed；000 closed |
