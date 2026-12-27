# 012 thesis-finalize — 论文终稿化（真实参考文献 + 图表 + 一致性规则 7）

状态：closed（2026-12-26 开启并完成；S12-Z 汇总见 tasks.md，图记忆 evidence-thesis-finalize-s12-3-20261226 / evidence-thesis-finalize-s12-z-20261226）
来源：`docs/specs/011-thesis-repro/spec.md` FR-1103「外部文献先以占位标注，不伪造条目细节」与 `docs/thesis/outline.md` 写作约定（「外部文献用占位『作者（年），待补引用』」）的终稿化；011 closed 后（000–011 全部 closed）的下一增量；`docs/thesis/claims.md`、`reports/<id>/summary.md`（图数据源）。

## 1. 问题

- **论文骨架已落盘（011 closed：outline + claims C-01..C-20 + 11 章节 1824 行 + thesis 校验工具 + 复现包），但仍是「初稿」**：
  - **13 处「待补引用」占位**分布在 01 章（2）、02 章（8，含对比表 4 行）、05 章（1）与 outline（1）——第 2 章「相关工作」不能独立成稿；
  - **全文没有一张图**：第 6 章 E1–E7 评测只有表格与文本，答辩/审稿缺少可视化；数据表在 005/006/007/008/010 summary 中已齐备（三臂 goodput、capacity ceilings、带宽标定 crossover、RL 三臂 staleness 直方、E7 五维 sweep 等）；
  - **校验盲区**：`thesis/consistency.py` 六条规则核对 claims ↔ 报告 ↔ 章节，但不检查「正文 [n] 引用 ↔ 文献表」与「图 ↔ 数据源」——终稿化后容易漂移。
- **环境约束**：本机 Python 3.9.6 无 matplotlib / PIL；`thesis/` 包坚持纯 stdlib、零第三方依赖、零 Rust 改动。
- **图的数据纪律**：图里的每个数字必须来自已提交的 `reports/<id>/summary.md`，不允许为「好看的图」新造或插值数字。

## 2. 用户与场景

- 论文作者：把初稿推进到可交导师审阅的终稿形态：文献表可点（[1]..[N]）、第 6 章有图、图注标明来源与 data_source 分级。
- 答辩 / 审稿：任何图上的数值能在对应 summary.md 中逐字找到；任何 [n] 编号能在 `references.md` 中找到且反向全被引用。
- 维护者：`python3 -m thesis.cli figures --check` 防图数据 JSON 与 SVG 漂移；`python3 -m thesis.cli check` 的规则 7 防引用/图清单漂移；`scripts/reproduce_thesis.sh`（verify）把两者纳入一条命令。

## 3. 功能需求（FR）

### FR-1201 真实参考文献（`docs/thesis/references.md` + 替换 13 处占位）

- 新建 `docs/thesis/references.md`：编号从 `[1]` 起连续的文献表；每条 = 作者（姓 + 首字母）、年份、题目、venue 或 arXiv 编号；**只写经公开检索核对的元数据**（arXiv 编号 / 会议名），不编造卷期页码、不写未核实的 DOI。
- 覆盖 4 条相关研究线 + 方法背景：上下文/序列并行（Ring Attention、BPT、激活重算、Ulysses、FlashAttention、Megatron-LM）；异构分布式推理与 P/D 分离 / offload（Splitwise、DistServe、Helix、HexGen、FlexGen、Petals）；LLM 推理系统与请求调度（Orca、vLLM/PagedAttention、Sarathi-Serve、Llumnix）；解耦 RL 与 staleness（HybridFlow、A3C、IMPALA、Ape-X、SEED RL）；方法背景（RLHF、InstructGPT、PPO、LoRA、GRPO/DeepSeekMath）。
- 替换 `docs/thesis/chapters/`（01/02/05 章）与 `docs/thesis/outline.md` 中全部「待补引用」占位为 `[n]` 编号引用（含异常内部空格变体，如「待补引 用」「（作者 （年）」「作者（ 年）」）；替换后 `docs/thesis/` 下不再出现「待补引用」字样（规则 7 强制）。
- 02 章对比表 4 行的「典型方法」列改为带 `[n]` 编号的表述；02 章章首说明与 05 章引用纪律、outline 写作约定同步改为「编号引用 → references.md」。

### FR-1202 论文图表（`thesis/figures.py` + `docs/thesis/figures/` + 第 6 章插图）

- `thesis/figures.py`：纯 Python 3.9 stdlib 的 SVG 渲染器（无 matplotlib/PIL、无第三方依赖）；`render_bar_chart(spec)` / `render_line_chart(spec)` 返回 SVG 字符串（确定性：同 JSON 同输出）；`check_figures(repo_root)` / `write_figures(repo_root)`；schema 常量 `THESIS_FIGURE_SCHEMA_VERSION = "thesis-figure-v0"`。
- `docs/thesis/figures/data/<id>.json`：每图一个 JSON：`schema`、`id`、`chapter`、`title`、`kind`（bar / line）、`x`（类别标签或数值）、`x_label`、`y_label`、`series`（name + values）、`log_x` / `log_y`、`ref_lines`（可选参考线）、`source_report`（`reports/<id>/summary.md`）、`source_table`（summary 中的节/表名）、`verbatim`（图中出现的全部数字 token 字符串列表）、`notes`（诚实边界一句话）。
- **verbatim 校验**：每个 `verbatim` 数字 token 必须逐字出现在 `source_report` 的 summary.md 中；任一不中 → fail-closed（防新造/笔误数字）。
- `docs/thesis/figures/*.svg`：由 `python3 -m thesis.cli figures --write` 从 JSON 生成；`--check` 重渲染逐字节比对（漂移 → 非 0 exit）。全部 SVG 入库（tracked）。
- 图清单（10 张，全部数据取自已提交 summary）：fig-6-1 E2 三臂 goodput（005）；fig-6-2 E2 TTFT p50/p99 对数轴（005）；fig-6-3 E3 准入 ceilings 静态 vs 动态握手 + context_limit 参考线（008）；fig-6-4 E4 crossover expanded vs compact + 带宽标定参考线（006）；fig-6-5 E6 三臂 samples/s（007）；fig-6-6 E6 staleness 直方分组柱 lag 0/1/2（007）；fig-6-7 E7 workers 轴 TTFT p50 cp1 vs ring 对数轴（010）；fig-6-8 E7 hetero 轴 TTFT p99（010）；fig-6-9 E7 bandwidth 轴 TTFT p50 对数-对数（010）；fig-6-10 E7 long_ratio 轴 goodput cp1 vs ring（010）。
- `thesis/cli.py` 增加 `figures --write|--check [--root PATH]` 子命令（仿 manifest 分支）。
- 第 6 章 `06-evaluation.md` 对应节插入 10 处图引用（`![图 6-x ...](../figures/fig-6-x-*.svg)`）+ 图注（数据源报告 + data_source 分级）。
- `thesis/tests/test_figures.py`：渲染器纯函数测试（bar/line 产出 `<svg`、series 点数、空数据/坏 kind 报错）、verbatim 反例（改错数字 → check 失败）、`write_figures`/`check_figures` 正反（漂移、缺 SVG、孤儿 SVG）、CLI figures 子命令。

### FR-1203 一致性第 7 条规则（`citations-and-figures`）

- `thesis/consistency.py`：`RULES` 追加第 7 条 `("citations-and-figures", "引用编号与文献表一一对应、章节图链接与 figure 清单一致")`；`check_thesis` 生成 7 项 check；docstring 改「seven」。
- 规则 7 内容（fail-closed）：
  1. `docs/thesis/references.md` 存在，编号定义 `[n]` 连续且唯一（1..N）；
  2. `docs/thesis/chapters/*.md` 与 `outline.md` 不残留「待补引用」；
  3. 所有正文 `[n]` 引用编号 ⊆ 文献表编号，且文献表每条至少被正文引用一次；
  4. 章节/outline 中出现的 `figures/<name>.svg` 文件存在且非空；`docs/thesis/figures/*.svg` 无孤儿（每个 svg 均在 `figures/data/*.json` 登记）；
  5. 调用 `thesis.figures.check_figures(root)`（verbatim + 重渲染逐字节一致）。
- `thesis/tests/test_consistency.py`：fixture 补 `references.md` + 最小 figure（data JSON + SVG）+ 章节引用；`test_fixture_passes_all_six_rules` 更新为 7 条规则名列表；新增规则 7 正反用例（缺文献表、残留占位、未定义编号、未被引用文献、孤儿 svg、坏 verbatim）。

### FR-1204 文档同步

- `docs/thesis/outline.md`：写作约定改为「外部文献用 `[n]` 编号引用，对应 `docs/thesis/references.md`」；第 2 章要点去掉「占位」表述；第 6 章要点补「图 6-1..6-10」；附录 A 测试基线 / 校验命令更新（thesis 单测数、7 条规则、figures --check）。
- `docs/thesis/chapters/appendix-a-repro.md`：校验命令补 `python3 -m thesis.cli figures --check` 与 7 条规则、最新 thesis 单测数。
- `docs/thesis/chapters/05-implementation-method.md` 第 5 条引用纪律、`02-related-work.md` 章首说明同步改为编号引用。

### FR-1205 收尾（S12-Z）

- `docs/specs/README.md` 012 行改 closed；012 `spec.md` 状态 closed；`tasks.md` 全勾 + 汇总表填满；子图 + 根图 graph-memory evidence（根图 `evidence-hcp-012-thesis-finalize-closed-20261226` SUPPORTS thesis task）。

## 4. 非目标（明确不做）

- 不新造实验 / 不补跑数据：图数字全部逐字取自既有 summary.md（verbatim 校验强制），不插值、不估算。
- 不写 LaTeX / Word 排版稿；不生成 PNG/PDF（SVG 矢量可直接在 Markdown / 浏览器 / Word 查看）。
- 不改 `docs/paper/` 历史草稿；不改已 closed 规格（000–011）的结论与历史；零 Rust 改动；不引入第三方 Python 依赖。
- 不写未核验的文献元数据：每条必须有公开可查的 arXiv 编号或会议/期刊出处。
- 不把模型级 / 仿真写成实测；不宣称学位论文「达到发表标准」——只做终稿化交付。

## 5. 验收总则

- `python3 -m py_compile thesis/*.py thesis/tests/*.py` OK；`python3 -m unittest discover -s thesis/tests` 全绿（consistency + manifest + figures）；bench / sim / rl 单测不回归（≥166 / 168 / 99）。
- `python3 -m thesis.cli check` exit 0（7/7 PASS）；`python3 -m thesis.cli manifest --check` exit 0；`python3 -m thesis.cli figures --check` exit 0；`bash scripts/reproduce_thesis.sh`（verify）exit 0；`bash -n` 全部关键脚本 OK。
- `docs/thesis/references.md` + 10 张图（data JSON + SVG）落盘且 git tracked；`docs/thesis/` 下无「待补引用」残留；`git diff <基线>..HEAD -- rust/` 为空。
- S12-Z 后 012 closed；子图 + 根图 evidence 落盘；每任务一个主仓 commit + 一个子图 graph commit，均已 push。
