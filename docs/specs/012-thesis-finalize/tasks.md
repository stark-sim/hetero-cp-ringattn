# 012 thesis-finalize — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S12-open 规格开启**：`docs/specs/012-thesis-finalize/{spec,plan,tasks}.md` + `docs/specs/README.md` 012 行 + 子图 task/decision/evidence（动机剖析六问）；task DEPENDS_ON 011 task。
  - DoD：spec/plan/tasks 落盘且互相一致；README 加 012 active 行；子图 task 节点（DEPENDS_ON `task-thesis-repro-011-20261226`）、decision（PART_OF + preference GOVERNS）、evidence（SUPPORTS）；主仓 commit + 子图 graph commit 均 push。
- [x] **S12-1 真实参考文献与占位替换（FR-1201）**：`docs/thesis/references.md`（编号 [1]..[N]，4 条研究线 + 方法背景，元数据经检索核对）+ 替换 13 处「待补引用」占位（01/02/05 章 + outline）为 `[n]`。
  - DoD：references.md 落盘且编号唯一连续；`grep -rn 待补引用 docs/thesis` 为空；02 章对比表 4 行带编号；`python3 -m thesis.cli check` 仍 exit 0（规则 7 未加前不回归）；数字不新造。
- [x] **S12-2 论文图表（FR-1202）**：`thesis/figures.py`（stdlib SVG 渲染 + verbatim 校验 + write/check）+ `docs/thesis/figures/data/*.json`（10 图，schema `thesis-figure-v0`）+ 生成 `docs/thesis/figures/*.svg` + `thesis/cli.py` figures 子命令 + `thesis/tests/test_figures.py` + 06 章 10 处插图与图注。
  - DoD：`python3 -m thesis.cli figures --write` 生成 10 SVG；`--check` exit 0；`py_compile` OK；`unittest discover -s thesis/tests` 全绿（含 test_figures）；10 个 verbatim 列表全部逐字命中对应 summary.md；06 章每处图引用文件存在。
- [x] **S12-3 一致性规则 7 与文档同步（FR-1203 / FR-1204）**：`thesis/consistency.py` 加 `citations-and-figures`（7 条规则）+ `thesis/tests/test_consistency.py` fixture 与正反用例更新 + `outline.md` / `02` / `05` / `appendix-a-repro.md` 同步（写作约定、测试基线、figures --check）。
  - DoD：`python3 -m thesis.cli check` exit 0（7/7 PASS）；`unittest discover -s thesis/tests` 全绿（规则 7 正反用例）；`manifest --check` exit 0；`bash -n scripts/reproduce_thesis.sh`；`bash scripts/reproduce_thesis.sh`（verify）exit 0；bench/sim/rl 不回归（≥166/168/99）。
- [x] **S12-Z 收尾**：README 012 closed、012 spec 状态 closed、tasks 汇总表填满、子图 + 根图 graph-memory evidence（根图 `evidence-hcp-012-thesis-finalize-closed-20261226`）。
  - DoD：012 closed；主仓/子图 commit push；根图 evidence 落盘；`git diff <基线>..HEAD -- rust/` 为空。

## 汇总（完成后填）

| 任务 | Commit（主仓 / graph） | 验证命令 | 结果 |
|---|---|---|---|
| S12-open | `3a3d2a0` / `5f52dc8` | spec/plan/tasks 落盘；README 012 active；子图 task/decision/evidence（动机剖析六问）；task DEPENDS_ON 011 task | OK |
| S12-1（FR-1201） | `0e25cb3` / `6e25522` | `docs/thesis/references.md` 26 条 `[n]`；13 处占位替换（01/02/05 章 + outline）；`grep -rn 待补引用 docs/thesis` 空；`python3 -m thesis.cli check` | OK；26 refs 编号唯一连续且全部被引用；6/6 PASS（规则 7 未加，不回归） |
| S12-2（FR-1202） | `9805a29` / `8be8894` | `thesis/figures.py` + `docs/thesis/figures/data/*.json`（10）+ `*.svg`（10）+ figures --write/--check；06 章 10 处插图；`unittest discover -s thesis/tests`（51 tests OK） | OK；figures --check 10/10 PASS；verbatim 全命中；check 6/6、manifest --check PASS；verify 5/5 步（thesis 51 / bench 166 / sim 168 / rl 99）；rust diff 空 |
| S12-3（FR-1203/1204） | `bffb489` / `8bc63c1` | `python3 -m thesis.cli check`（规则 7）；`python3 -m thesis.cli figures --check`；`unittest discover -s thesis/tests`（57 tests OK）；`bash scripts/reproduce_thesis.sh`（verify） | OK；7/7 PASS（references=26, cited==1..26, figures_linked=10, figures_data=10）；verify 6/6 步（thesis 57 / bench 166 / sim 168 / rl 99）；outline/05/appendix/reproduce 同步 |
| S12-Z | 本 commit / 见 graph | README 012 closed、spec 012 closed、tasks 汇总表、子图 + 根图 evidence（`evidence-hcp-012-thesis-finalize-closed-20261226`）、`git diff 18cbbcc..HEAD -- rust/` 空 | 012 closed；主仓/子图 push；根图 evidence 落盘 |
