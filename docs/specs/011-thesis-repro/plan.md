# 011 thesis-repro — 技术方案

## 0. 总体思路

零 Rust 改动；M4 只做「把已交付的 001–010 整理成论文级交付 + 可复现入口」：

```
docs/thesis/{outline.md, claims.md}             论文大纲 + 主张台账（S11-1）
docs/thesis/chapters/*.md                       章节初稿：8 章 + 附录（S11-2 上 / S11-3 下）
thesis/{__init__,consistency,manifest,cli}.py   校验 / 清单工具包（纯 stdlib）+ thesis/tests/（S11-4/S11-5）
reports/REPRO_MANIFEST.md                       + reports/repro_manifest.json（S11-5）
scripts/reproduce_thesis.sh                     一条命令入口 MODE=verify|experiments（S11-5）
```

所有数字的唯一来源：`reports/<id>/summary.md` 与 `docs/METRICS.md`；`docs/thesis/claims.md` 是「主张 → 证据」的唯一索引；`python3 -m thesis.cli check` 自动核对。

## 1. 论文结构（FR-1101 / FR-1103）

题目（暂定）：**《异构加速器生态的上下文并行推理与调度系统》**。

| 章 | 文件 | 内容要点 | 主要素材 | 预算（字） |
|---|---|---|---|---|
| 摘要 | `chapters/00-abstract.md` | 问题 / 方法 / 结果 / 边界（中文 400 字 + Abstract） | 全文 | ~800 |
| 1 绪论 | `chapters/01-introduction.md` | 背景（异构生态、KVCache 压力）；问题与挑战；贡献（FR-1..FR-9 对应）；组织 | 000 spec、HETERO_FEASIBILITY_EVIDENCE.md | ~2500 |
| 2 相关工作 | `chapters/02-related-work.md` | 同构 CP / 序列并行；异构推理与 PD 分离；推理调度；解耦 RL 系统与 staleness；定位差异（引用占位） | HCP_METHOD_DRAFT_ZH.md §1、外部文献（占位） | ~2500 |
| 3 HCP 模型与正确性 | `chapters/03-hcp-model.md` | worker/拓扑、位置索引 KV、capacity-weighted 所有权、统一生命周期、自驱动 decode 环 exact-once、引理 1–4、G0 fail-closed、E1 证据 | HCP_METHOD_DRAFT_ZH.md §2–§9、001/003/004、000 spec §5 正确性 | ~3500 |
| 4 异构生态调度系统设计 | `chapters/04-scheduling-design.md` | 架构总览（控制面/数据面）；资源抽象与双重准入（12288 B/token、reserve 1536）；请求池 CP=1 与弹性 CP 组；策略接口（fcfs/capacity-greedy/slo-aware）；fail-closed；RL 角色调度（版本/租约/staleness/配额）；仿真器 | 003/004/005/007/008/010、000 spec FR-1..FR-9 | ~4000 |
| 5 实现与实验方法 | `chapters/05-implementation-method.md` | 实现栈（Rust coordinator + Python worker SDK + QUIC + bench/sim/rl）；事件与指标口径（bench-event-v1 / METRICS §1–§13）；实验矩阵 E1–E7；data_source 分级；硬件与拓扑 | 002、METRICS、009 审计、001–010 plan | ~3000 |
| 6 实验评测 | `chapters/06-evaluation.md` | E1–E7 逐节（数值 + 表）+ 结果综合（RQ 回答，诚实边界） | 003–010 summary.md | ~4500 |
| 7 讨论与有效性威胁 | `chapters/07-discussion.md` | 主要发现；何时 CP 值得 / 容量墙 / 异构协作区间；有效性威胁（内部/外部/构念/可复现）；诚实边界清单；设计启示 | 各报告诚实边界、006/008/010 结论 | ~2000 |
| 8 结论与展望 | `chapters/08-conclusion.md` | 总结；局限；展望（1.5B、多 seed、抢占/优先级、跨集群） | 全文 | ~1200 |
| 附录 A 复现包 | `chapters/appendix-a-repro.md` | reproduce_thesis.sh、REPRO_MANIFEST、9 报告 commit/SHA-256 摘要 | reports/REPRO_MANIFEST.md | ~800 |
| 附录 B 术语表 | `chapters/appendix-b-glossary.md` | HCP / CP / ring / P/D / stale / lease / worker / 术语与缩略语 | 全文 | ~600 |

写作约定：
- 中文正文；引用报告写相对路径 + 短 commit（如 `reports/007-rl-scheduling/summary.md`，commit `04837ce`）；
- 数值与 claims 台账一致（`thesis.cli check` 核对台账，章节里尽量复用同一数字串）；
- 实测（measured）、仿真（simulator）、模型级（model-level）、归档（archive）四级来源在表注中标明；
- 外部文献先写「作者（年），待补引用」，不编造卷期页码。

## 2. 主张台账设计（FR-1102）

`docs/thesis/claims.md` 结构：

```
# 主张台账
## 1. 主张
| claim_id | 主张 | 报告 | commit | 关键数字 | data_source | 诚实边界 |
|---|---|---|---|---|---|---|
| C-01 | ... | reports/003-scheduler-v1-smoke/summary.md | 7fca912 | 4/4 restored, 0.21875 | measured | ... |
## 2. 验收映射（000 spec §5）
| 验收项 | claim_id | 章节 |
|---|---|---|
| 正确性 | C-01, C-02 | 第 3 章 / 第 6.1 节 |
| 调度 | ... | ... |
| 边界 | ... | ... |
| RL（若做） | ... | ... |
| 可复现 | ... | 附录 A |
```

- 「关键数字」列写成 `;` 分隔的字符串（如 `sps 13.7894; util 0.0136`），检查器只取其中「数字 token」（含小数点 / 百分号 / × / 千分位逗号）并断言逐字出现在对应 summary.md。
- commit 取该报告入库 commit（`git log --format=%h -1 -- reports/<id>/summary.md` 或由清单登记），必须 `git cat-file -e <sha>^{commit}` 可解析。
- 每条的「诚实边界」一句，来自报告 §诚实边界。

## 3. 工具包设计（FR-1104 / FR-1105）

新建 `thesis/` 包（纯 Python 3.9 stdlib；零第三方依赖；零 Rust）：

| 模块 | 职责 |
|---|---|
| `thesis/__init__.py` | 版本常量（`REPRO_MANIFEST_SCHEMA_VERSION = "repro-manifest-v0"`、`THESIS_CHECK_SCHEMA_VERSION = "thesis-consistency-v0"`） |
| `thesis/manifest.py` | `REPORTS` 登记表（9 个规范报告：id / experiment / summary / cmd / script / command / data_source / raw_note / commit）；`sha256_file()`；`build_manifest(repo_root)`；`write_manifest()` 生成 `reports/REPRO_MANIFEST.md` + `reports/repro_manifest.json`；`check_manifest()` 重算比对 |
| `thesis/consistency.py` | 解析 claims.md（表格行 + 验收映射）；`check_thesis(repo_root)` 返回 `{ok, errors, warnings, checks}`；六条规则：（1）报告存在 + git tracked；（2）commit 可解析；（3）关键数字 token 逐字命中 summary；（4）§5 五条验收 5/5 且各至少 1 claim；（5）outline 章节清单 ↔ chapters 文件一致且非空；（6）docs/thesis 下 `reports/.../summary.md` 引用不断链 |
| `thesis/cli.py` | `python3 -m thesis.cli manifest [--write|--check]`；`python3 -m thesis.cli check [--json]` |
| `thesis/tests/test_manifest.py` | sha256 / manifest 结构 / 确定性 / 缺文件报错 / 漂移检测 |
| `thesis/tests/test_consistency.py` | 正例 + 反例（缺报告、错数字、坏 commit、少验收项、缺章节、断链） |

实现要点：
- git 查询用 `subprocess.run(["git", "-C", root, ...])`，不可用时 fail-closed（报 error，不静默通过）；
- claims.md 用 Markdown 表格解析（按 `|` 切分、去空白）；`claim_id` 必须匹配 `^C-\d{2}$` 且唯一；
- 数字 token 提取：`re.findall(r"\d[\d,]*(?:\.\d+)?[%×]?", text)`，去掉纯符号后逐个 `in summary_text`；
- `check` 输出人读报告 + 可选 JSON；exit 0/1。

## 4. 复现入口设计（FR-1106）

`scripts/reproduce_thesis.sh`（bash 3.2 兼容，`set -euo pipefail`）：
- 头部环境快照：`git rev-parse HEAD`、`python3 --version`、`uname -srm`、`MODE`。
- `MODE=verify`（默认）按序：
  1. `python3 -m thesis.cli manifest --check`
  2. `python3 -m thesis.cli check`
  3. `python3 -m py_compile`（thesis/*.py、thesis/tests/*.py、experiments/bench/*.py、sim/*.py、rl/*.py）
  4. `python3 -m unittest discover -s thesis/tests`、`-s experiments/bench/tests`、`-s sim/tests`、`-s rl/tests`
  5. `bash -n` 关键脚本（run_e2/e3/e4/e5/e6/e7、run_cp1_smoke、run_scheduler_v1_smoke、reproduce_thesis.sh）
  6. 汇总 PASS/FAIL，exit 0/1；不改 tracked 文件。
- `MODE=experiments`：
  - 逐实验表（E7 优先：`REPORTS_ROOT=<tmp>/repro_reports PHASE=all bash scripts/run_e7_simulator.sh`，仅当 `reports/005-e2-dispatch-comparison/raw` 存在时执行，否则 `blocked:no_local_raw`；
  - E2/E3/E4/E5/E6：对应 `run_e*.sh` 的 `PHASE`（E2: 005 脚本；E6: `PHASE=audit` 或 `PHASE=all`）；前置探测（脚本存在 / python 存在 / 关键 raw 或 ssh 可达）不满足 → `blocked:<reason>`；
  - 不实际触发远程改动机器（仅当 `RUN_REMOTE=1` 才真跑 E2–E6；默认只跑本地离线 E7 + 记录其余 blocked 命令）；
  - 结果写 `repro_run.json`（默认 `tmp/repro_run.json`，`REPRO_OUT` 覆盖）：`{schema, git_head, python, uname, started_at, finished_at, results: [{id, status: ran|blocked|skipped, reason, command, exit_code, duration_ms}]}`；exit 0（个别实验失败如实记 `failed` 并 exit 1）。
- 不在脚本内改任何 tracked 报告（E7 用 `REPORTS_ROOT` 重定向）。

## 5. 验证命令

- `python3 -m py_compile thesis/*.py thesis/tests/*.py`
- `PYTHONPYCACHEPREFIX="$PWD/tmp/pycache" python3 -m unittest discover -s thesis/tests -p 'test_*.py'`
- `PYTHONPYCACHEPREFIX="$PWD/tmp/pycache" python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'`（≥166）
- `PYTHONPYCACHEPREFIX="$PWD/tmp/pycache" python3 -m unittest discover -s sim/tests -p 'test_*.py'`（168）
- `PYTHONPYCACHEPREFIX="$PWD/tmp/pycache" python3 -m unittest discover -s rl/tests -p 'test_*.py'`（99）
- `python3 -m thesis.cli check`；`python3 -m thesis.cli manifest --check`
- `bash -n scripts/reproduce_thesis.sh`；`bash scripts/reproduce_thesis.sh`；`MODE=experiments bash scripts/reproduce_thesis.sh`
- `git diff <基线>..HEAD -- rust/` 为空（零 Rust 改动）

## 6. 风险与回退

- **论文数字与报告漂移**：claims.md 数字逐字断言 + 检查器；写作中每次改数字必须重跑 `thesis.cli check`。
- **报告后续变更导致 manifest 漂移**：`manifest --check` 会报错；届时重跑 `--write` 并如实提交新清单（不手改 sha256）。
- **文献占位被误当完整引用**：全文统一格式「作者（年），待补引用」；大纲/台账注明文献核验不在 M4 验收内。
- **E2–E6 复跑依赖硬件**：MODE=experiments 默认不触远程（`RUN_REMOTE=1` 才触发）；不可达写 `blocked:<reason>`，不把 blocked 写成通过。
- **E7 复跑污染 tracked 报告**：`REPORTS_ROOT` 重定向到 `tmp/`；`--check` 只对比入库 sha256，不重写。
- **回退**：011 为纯新增文档 + 校验工具 + 脚本，不改任何既有代码/报告；有问题回退单个 commit 即可，不影响 001–010。
