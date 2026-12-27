# 012 thesis-finalize — 技术方案

## 0. 总体思路

零 Rust 改动、纯 stdlib、不新造数字；在 011 论文初稿之上做三件终稿化的事——真实参考文献、SVG 图表、一致性第 7 条规则：

```
docs/thesis/references.md              编号 [1]..[N] 文献表（S12-1）
docs/thesis/chapters/*.md, outline.md  13 处「待补引用」占位 → [n]（S12-1 / S12-3 同步）
thesis/figures.py                      stdlib SVG 渲染 + verbatim 校验 + write/check（S12-2）
docs/thesis/figures/data/*.json        10 图数据（schema thesis-figure-v0；S12-2）
docs/thesis/figures/*.svg              10 图（由 cli figures --write 生成；S12-2）
docs/thesis/chapters/06-evaluation.md  10 处插图 + 图注（S12-2）
thesis/cli.py                          + figures --write|--check 子命令（S12-2）
thesis/consistency.py + tests          规则 7 citations-and-figures（S12-3）
```

数据流：`summary.md`（唯一数字源）→ `figures/data/*.json`（verbatim 列表）→ `figures/*.svg`（确定性重渲染）；`thesis.cli check` 规则 7 把「引用编号 ↔ references.md」与「图 ↔ JSON ↔ SVG」纳入 fail-closed。

## 1. 参考文献设计（FR-1201）

`docs/thesis/references.md` 格式（每条一行编号条目，规则 7 用 `^- \[(\d+)\]` 解析）：

```
# 参考文献（012-thesis-finalize / FR-1201）

编号与正文 `[n]` 对应；元数据经公开检索核对（arXiv 编号 / venue），不写卷期页码与未核实 DOI。

- [1] Liu, H., Zaharia, M., Abbeel, P. (2023). Ring Attention with Blockwise Transformers for Near-Infinite Context. arXiv:2310.01889.
```

编号分配（4 条研究线 + 方法背景；每条用在哪一节在实现时按正文占位语义对号入座）：

| 研究线 | 小节 | 文献（编号在 S12-1 落盘时确定） |
|---|---|---|
| 上下文 / 序列并行 | 2.1、1.1 | Ring Attention（Liu 2023, arXiv:2310.01889）；Blockwise Parallel Transformer（Liu & Abbeel, NeurIPS 2023, arXiv:2305.19370）；激活重算（Korthikanti et al., MLSys 2023, arXiv:2205.05198）；DeepSpeed Ulysses（Jacobs et al., 2023, arXiv:2309.14509）；FlashAttention（Dao et al., NeurIPS 2022, arXiv:2205.14135）；Megatron-LM（Shoeybi et al., 2019, arXiv:1909.08053） |
| 异构分布式推理 / P-D 分离 / offload | 2.2 | Splitwise（Patel et al., ISCA 2024, arXiv:2311.18677）；DistServe（Zhong et al., OSDI 2024, arXiv:2401.09670）；Helix（Mei et al., ASPLOS 2025, arXiv:2406.01566）；HexGen（Jiang et al., ICML 2024, arXiv:2311.11514）；FlexGen（Sheng et al., ICML 2023, arXiv:2303.06865）；Petals（Borzunov et al., ACL 2023 Demo, arXiv:2209.01188） |
| LLM 推理系统与请求调度 | 2.3 | Orca（Yu et al., OSDI 2022）；vLLM/PagedAttention（Kwon et al., SOSP 2023, arXiv:2309.06180）；Sarathi-Serve（Agrawal et al., OSDI 2024, arXiv:2403.02310）；Llumnix（Sun et al., OSDI 2024, arXiv:2406.03243） |
| 解耦 RL / 异步 off-policy / staleness | 2.4 | HybridFlow（Sheng et al., 2024, arXiv:2409.19256）；A3C（Mnih et al., ICML 2016, arXiv:1602.01783）；IMPALA（Espeholt et al., ICML 2018, arXiv:1802.01561）；Ape-X（Horgan et al., ICLR 2018, arXiv:1803.00933）；SEED RL（Espeholt et al., ICLR 2020, arXiv:1910.06593） |
| 方法背景 | 2.4 | RLHF（Christiano et al., NeurIPS 2017, arXiv:1706.03741）；InstructGPT（Ouyang et al., NeurIPS 2022, arXiv:2203.02155）；PPO（Schulman et al., 2017, arXiv:1707.06347）；LoRA（Hu et al., ICLR 2022, arXiv:2106.09685）；GRPO/DeepSeekMath（Shao et al., 2024, arXiv:2402.03300） |

占位替换点（必须精确匹配异常内部空格，2026-12-26 已用 python repr 确认）：
- `chapters/01-introduction.md` L5（Ring Attention 处）、L79（全文约定句）；
- `chapters/02-related-work.md` L3（章首说明）、L7、L18、L28、L40、L54–57（对比表 4 行）；
- `chapters/05-implementation-method.md` L105（引用纪律第 5 条）；
- `outline.md` L39（写作约定）。
替换语义：占位括号整体换成 `[n]` 或 `[n][m]` 编号；约定句改为「外部文献用 `[n]` 编号引用，对应 `docs/thesis/references.md`」。替换后 `grep -rn 待补引用 docs/thesis` 为空。

## 2. 图表设计（FR-1202）

10 张图，每张一个 JSON（`docs/thesis/figures/data/fig-6-x-*.json`）+ 一个 SVG（同名，由 CLI 生成）。数字逐字取自已提交 summary（S12-2 实现时再次从 summary 原文拷贝，不手改小数位）：

| 图 id | kind | 数据源 | x 轴 / 类别 | series / 关键值 | log | 插入节 |
|---|---|---|---|---|---|---|
| fig-6-1-e2-goodput | bar | 005 §3 | 三臂 ring / cp1 / adaptive | goodput 0.020 / 0.555 / 0.875（verbatim） | — | 6.2 |
| fig-6-2-e2-ttft | bar | 005 §3 | 三臂 | TTFT p50 39460.000 / 1570.000 / 934.000；p99 60576.340 / 3176.490 / 1522.300（两 series） | log_y | 6.2 |
| fig-6-3-e3-ceilings | bar | 008 §2.5/2.6 | CP=1 / ring 均分 / ring capacity-aware | 静态 567,977 / 848,041 / 991,998 + 动态握手 567,977 / 862,037 / 998,996（两 series）+ ref 131072 | — | 6.3 |
| fig-6-4-e4-crossover | line | 006 crossover 表 | 请求 1..4（prompt 105/102/38/39） | expanded 2789.805 / 4875.811 / 1187.574 / 2294.249；compact 398.544 / 696.544 / 169.653 / 327.75（单位 ms）；带宽标定 145.438 kB/s 不同量纲，只入 notes/verbatim 不画参考线 | — | 6.4 |
| fig-6-5-e6-throughput | bar | 007 §3 | 三臂 A / B / C | samples_per_s 13.7894 / 0.7603 / 1.773 | — | 6.6 |
| fig-6-6-e6-staleness | bar（分组） | 007 §3 | lag 0 / 1 / 2 | A 1024/0/0；B 544/480/0；C 64/192/720（3 series） | — | 6.6 |
| fig-6-7-e7-workers | line | 010 workers 轴 | 1 / 2 / 4 / 8 | cp1 TTFT p50 18740.5 / 485.0 / 38.0 / 38.0；ring 58.0 / 1522959.5 / 2314304.0 / 2710719.5 | log_y | 6.7 |
| fig-6-8-e7-hetero | line | 010 hetero 轴 | 1 / 2 / 4 / 8 | cp1 TTFT p99 10619.2 / 12537.5 / 17736.7 / 28135.6 | — | 6.7 |
| fig-6-9-e7-bandwidth | line | 010 bandwidth 轴 | 50..50000 | ring TTFT p50 71292685.0 / 24465509.5 / 7068731.0 / 2314304.0 / 653162.5 / 14168.0；cp1 恒 38.0（参考） | log_x + log_y | 6.7 |
| fig-6-10-e7-longratio | line | 010 long_ratio 轴 | 0.0 / 0.25 / 0.5 / 0.75 / 1.0 | cp1 goodput 0.4918 / 0.3657 / 0.2158 / 0.1315 / 0.0318；ring 0.4421 / 0.0116 / 0.0030 / 0.0012 / 0.0000 | — | 6.7 |

JSON schema（`thesis-figure-v0`）：

```json
{
  "schema": "thesis-figure-v0",
  "id": "fig-6-1-e2-goodput",
  "chapter": 6,
  "section": "6.2",
  "title": "E2 三臂 goodput 对照",
  "kind": "bar",
  "x": ["ring", "cp1", "adaptive"],
  "x_label": "调度臂",
  "y_label": "goodput (/s)",
  "log_y": false,
  "series": [{"name": "goodput", "values": [0.02, 0.555, 0.875]}],
  "ref_lines": [],
  "source_report": "reports/005-e2-dispatch-comparison/summary.md",
  "source_table": "§3 三臂对照",
  "verbatim": ["0.020", "0.555", "0.875"],
  "notes": "单 seed n=1；三臂多因素并列非因果（005 诚实边界）。"
}
```

- `verbatim` 是图中出现的全部数字 token 的**字符串**形式（按 summary 原文写法，如 `0.020` 保留尾零、`567,977` 带千分位）；`values` 为数值用于渲染。check 时断言每个 verbatim token 是 source_report 文本的子串（`in text`），且「verbatim 解析出的浮点集合 ⊇ values/ref_lines 展平的浮点集合」（防 JSON 手改数值但没改 verbatim）。
- fig-6-5 双指标 samples_per_s 与 learner_utilization 量纲不同：fig-6-5 只画 samples_per_s（同量纲三臂），learner_utilization 0.0136 / 0.4338 / 0.979 作为 verbatim 数字写进 notes 文本（图注可见），避免双 Y 轴。
- fig-6-3 两 series 同量纲（tokens）可同图分组柱；ref_lines 画 131072（context_limit 模型约束，参考线不参与纵轴范围截断）。

## 3. thesis/figures.py 设计

纯 Python 3.9 stdlib；模块常量 `FIGURES_REL = "docs/thesis/figures"`、`DATA_REL = "docs/thesis/figures/data"`、`THESIS_FIGURE_SCHEMA_VERSION = "thesis-figure-v0"`（定义在 `thesis/__init__.py`）。

API：
- `validate_figure_spec(spec) -> List[str]`：schema 版本、id、kind ∈ {bar, line}、x 与 series 长度一致、values 数值、verbatim 非空、source_report 匹配 `reports/<id>/summary.md`、notes 非空；返回错误列表（空 = OK）。
- `verify_verbatim(spec, repo_root) -> List[str]`：读 source_report 的 summary.md；每个 verbatim token 必须 `in text`；「数字等价类」比较——把 verbatim 字符串解析为 float 集合 + 把 values/ref_lines 展平为 float 集合，要求前者 ⊇ 后者（verbatim 可多不可少）。
- `render_bar_chart(spec) -> str` / `render_line_chart(spec) -> str`：手写 SVG（viewBox 720×420；左边距 70、右边距 20、上 40、下 70；5 条水平网格线；刻度用 nice-number（1/2/5×10^k）；bar 支持多 series 分组、line 支持 log_x/log_y、ref_lines 虚线 + 标签；标题/轴标签/图例用 `<text>`；固定色盲友好调色板 `#1f77b4`/`#d62728`/`#2ca02c`）。所有文本 XML 转义（`xml.sax.saxutils.escape`）。输出确定性：不含时间戳/随机数。
- `write_figures(repo_root) -> Dict`：遍历 `docs/thesis/figures/data/*.json`（按文件名排序），逐一 validate + verify_verbatim，任一错 → 不写并返回 not ok；全通过则写 `docs/thesis/figures/<id>.svg`，返回 `{ok, written, figures}`。
- `check_figures(repo_root) -> Dict`：同遍历；validate + verify_verbatim + 重渲染与现有 SVG 逐字节比对 + SVG 非空；同时检查 `figures/*.svg` 无孤儿（每个 svg 的 stem 都在 data 中）；缺 data 目录/无图 → 失败；返回 `{schema, ok, errors, figures}`。
- `format_figures_human(result)`。

`thesis/cli.py`：`figures --write|--check [--root PATH]` 子命令（互斥组，默认 --check），exit 0/1；描述字符串更新为「011/012 thesis tooling」。

## 4. 规则 7 与测试 fixture（FR-1203）

`thesis/consistency.py`：
- `RULES` 追加 `("citations-and-figures", "引用编号与文献表一一对应、章节图链接与 figure 清单一致")`；`check_thesis`: `checks = [_new_check(i) for i in range(1, 8)]`；`_check_citations_and_figures(root, check)`：
  1. `docs/thesis/references.md` 存在；用 `^- \[(\d+)\]` 解析编号列表；要求唯一、从 1 连续；空 → error；
  2. 扫 `docs/thesis/chapters/*.md` + `outline.md`：出现「待补引用」→ error（列文件）；
  3. 正文（chapters + outline）中 `\[(\d+)\]` 引用编号集合 ⊆ 文献编号集合（正则 `\[(\d+)\](?!\()` 排除 Markdown 链接）；文献编号每条至少被正文引用一次（未被引用 → error）；references.md 自身不参与引用扫描；
  4. 扫 chapters + outline 中 `figures/([A-Za-z0-9._-]+\.svg)`：文件存在且非空；`figures/*.svg` 无孤儿（每个 svg 的 stem 必须在 `figures/data/<stem>.json` 登记）；`figures/data/*.json` 的 id 必须等于文件名 stem；
  5. 调 `thesis.figures.check_figures(root)`：result["ok"] 为 False → 把各 error 以 `figures: ...` 前缀塞进 check["errors"]；import 用函数内 `from thesis.figures import check_figures`（避免循环依赖：figures 不 import consistency）。
- 规则 7 的 `details`：`references`、`cited`、`figures_linked`、`figures_data`。

`thesis/tests/test_consistency.py` fixture 变更（`_build_fixture`）：
- 加 `docs/thesis/references.md`（`- [1] Test Author (2024). Fixture Ref. arXiv:0000.00000.`）；
- 加 `docs/thesis/figures/data/fig-1-1-fixture.json`（最小 bar：x=["a"], series=[{name:"s", values:[1.25]}], verbatim=["1.25"], source_report reports/001-x/summary.md, title/notes 非空）+ 对应 `fig-1-1-fixture.svg`（用 `thesis.figures.write_figures` 生成，保证字节一致；fixture 先建 reports/summary，再 write_figures）；
- `ABSTRACT_TEXT` 加 `[1]` 引用 + 图链接 `![fig](../figures/fig-1-1-fixture.svg)`（确保无占位残留且编号被引用）；
- 测试改名 `test_fixture_passes_all_seven_rules`，规则名列表加 `"citations-and-figures"`；
- 新增反例：`test_rule7_missing_references`（删 references.md → fail）、`test_rule7_placeholder_left`（章节写回「待补引用」→ fail）、`test_rule7_undefined_citation`（正文 `[9]` → fail）、`test_rule7_uncited_reference`（references.md 多一条 [2] 无引用 → fail）、`test_rule7_orphan_svg`（figures/ 下多一个 svg → fail）、`test_rule7_bad_verbatim`（图 JSON verbatim 改错 → fail）。
- 既有 `test_rule6_broken_link` 等不受影响（`ABSTRACT_TEXT + 断链` 仍保留 [1] 与图链接）。

## 5. 文档同步点（FR-1204）

| 文件 | 改动 |
|---|---|
| `docs/thesis/outline.md` | L39 写作约定（占位句 → 编号引用）；2.1–2.4 节要点里「引用占位」字样改「编号引用」；2 章「要点」行去掉「文献均用占位格式」；6 章要点补「图 6-1..6-10（`docs/thesis/figures/`）」；附录 A 测试基线更新（thesis 单测数、7 条规则、figures --check） |
| `docs/thesis/chapters/02-related-work.md` | L3 章首说明（占位句 → 编号引用 + references.md） |
| `docs/thesis/chapters/05-implementation-method.md` | L105 第 5 条引用纪律同步 |
| `docs/thesis/chapters/appendix-a-repro.md` | 校验步骤补 figures --check；规则数 6→7；thesis 单测数更新 |
| `docs/thesis/chapters/06-evaluation.md` | 10 处插图 + 图注（S12-2） |

## 6. 验证命令

- `python3 -m py_compile thesis/*.py thesis/tests/*.py`
- `PYTHONPYCACHEPREFIX="$PWD/tmp/pycache" python3 -m unittest discover -s thesis/tests -p 'test_*.py'`
- `PYTHONPYCACHEPREFIX="$PWD/tmp/pycache" python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'`（≥166）
- `PYTHONPYCACHEPREFIX="$PWD/tmp/pycache" python3 -m unittest discover -s sim/tests -p 'test_*.py'`（168）
- `PYTHONPYCACHEPREFIX="$PWD/tmp/pycache" python3 -m unittest discover -s rl/tests -p 'test_*.py'`（99）
- `python3 -m thesis.cli check [--json]`（7/7 PASS）；`python3 -m thesis.cli manifest --check`；`python3 -m thesis.cli figures --write` / `--check`
- `bash -n scripts/reproduce_thesis.sh`；`bash scripts/reproduce_thesis.sh`（verify exit 0）
- `grep -rn 待补引用 docs/thesis` 为空；`git diff <基线>..HEAD -- rust/` 为空

## 7. 风险与回退

- **文献元数据错写**：每条 S12-1 落盘前用 WebSearch 复核 arXiv 编号 / venue；不确定的字段留空不写；不写 DOI / 页码。回退：改 references.md 单条 + 同步正文即可。
- **图数字与 summary 不一致**：`verbatim` 逐字校验 + 数值等价校验把风险关在 check 里；任何改数必须回 summary 原文拷贝并重跑 `figures --write`。
- **SVG 手写渲染 bug（刻度/溢出/负值）**：渲染器纯函数 + 单测覆盖（bar/line/log/ref line/空数据/坏 kind）；数值范围全为正（summary 中无负值）；不追求视觉完美，求确定性可检查。
- **规则 7 误报**：`[n]` 引用正则排除 Markdown 链接 `](`；references.md 不参与引用扫描；outline 中示例避免裸写 `[1]`（用反引号 `` `[n]` ``）；fixture 测试覆盖正例。
- **thesis 单测数变化导致 appendix A 数字漂移**：S12-3 完成时以实际 `unittest discover` 输出数字更新 appendix A。
- **回退**：012 为纯新增文件（references.md、figures/）对既有文件的编辑（占位替换、06 插图、consistency 规则、fixture、outline/appendix）；出问题回退单个 commit，不影响 001–011 结论与报告。
