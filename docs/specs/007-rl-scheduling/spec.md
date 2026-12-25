# 007 rl-scheduling — 解耦 rollout/learner 调度原型与 E6 三组对照（RL 第三类负载）

状态：closed（2026-12-25 开启并完成；S7-Z 汇总见 tasks.md，图记忆 evidence-rl-scheduling-s7-4-20261225 / evidence-rl-scheduling-s7-z-20261225）
来源：`docs/specs/000-thesis-program/tasks.md` M3.1（解耦 rollout/learner 调度原型：adapter 版本/租约、staleness 上限）+ M3.2（小规模 RL 三组对照（E6）：0.5B/1.5B LoRA）+ 000 plan §1/§2 RL 扩展（不修改 HCP 核心协议；rollout 用现有推理路径；learner 独立训练进程（PyTorch + LoRA）；中间样本队列 + 版本化 adapter 文件；调度器只管角色配额与版本租约、staleness 上限）+ 000 plan 实验矩阵 E6 行（co-located 同构 / 解耦同构 / 解耦+异构 rollout；samples/s、learner 利用率、staleness 分布、reward–steps）+ `docs/METRICS.md` §5 E6 行（v0 仅通用字段；staleness/reward 随 007-rl-scheduling 扩展 schema，版本号递增）+ 000 spec FR-8 / 场景 S4 / 验收「RL（若做）」。

## 1. 问题

- **第三类负载缺位**：001–006/008/009/010 已交付推理侧调度（请求池 CP=1、弹性 CP 组、仿真），但 000 spec FR-8 的 RL 角色调度（rollout 与 learner 分离、适配器/权重版本切换、staleness 上限、rollout:learner 资源配比）仍是「未开始」（000 spec §6）。000 验收要求：解耦 rollout/learner 调度在 samples/s、learner 利用率或 staleness-收敛上有可测差异。
- **无调度原语可对照**：仓库内不存在 adapter 版本/租约、样本队列与 staleness 上限的实现，也没有 co-located 同构 / 解耦同构 / 解耦+异构 rollout 三组同任务对照。
- **E6 指标口径未定**：`docs/METRICS.md` §5 E6 行只有 v0 通用字段（counts/throughput，samples/s 可用 finished/window 近似）；staleness 分布、reward–steps、learner 利用率尚无 schema，须以新 schema 版本号递增扩展。
- **硬件可行性（2026-12-25 只读探针，S7-1 正式审计固化）**：
  - learner 候选：white RTX 4090 24GB（CUDA；`~/miniconda3/envs/comfyenv` 已有 torch 2.14.0+cu130 + transformers 5.16.1 + peft 0.20.0，无 trl；base miniconda torch 2.11.0+cu130）。
  - rollout 候选：laptop RTX 4060 8GB（CUDA；torch 2.11.0+cu130 + transformers 5.14.1，无 peft/trl）；本机 Mac M1 Pro 16GB（mlx 0.31.2 可 import；`~/.venv-vllm-metal` 的 mlx_lm 0.31.3 因 venv 内 torch/_C 符号错误被 transformers 导入阻断）；pearl RX 9060 XT（HIP 可达但无 torch）。
  - 模型：Qwen2-0.5B 在 white / laptop / 本机 `models/` 均在；Qwen2.5-1.5B 无现成权重（white 有 Qwen2.5-3B-Instruct / 7B-Instruct）。

## 2. 用户与场景

- 论文作者：E6 一节需要 A/B/C 三组对照的 samples/s、learner 利用率、staleness 分布、reward–steps 曲线，以及 adapter 版本/租约/丢弃样本的事件时间线。
- 复现者：`PHASE=all bash scripts/run_e6_rl_scheduling.sh` 复跑（小规模固定 seed；缺主机/依赖写 blocked 不崩）。
- 审稿 / 答辩：调度语义可审计（lease grant/release、version publish、sample discard 逐条落事件流）；如实暴露小规模与跨设备非因果边界。

## 3. 功能需求（FR）

### FR-701 环境与后端可达性审计（`PHASE=audit`）

- 探测 learner 与 rollout 候选（white / laptop CUDA；本机 MPS/MLX；pearl HIP）：ssh 可达性、python/包版本（torch、transformers、peft、mlx）、device/显存、模型权重路径与 config；输出 `raw/rl_backend_audit.json`（schema `rl-audit-v0`）；不可达/缺包写 `blocked:<reason>` 不崩。
- 固定口径：**同构** = 同一后端族（CUDA）；**异构** = 跨后端族（CUDA + MPS 或 CUDA + HIP）。
- 依审计结果给出 A/B/C 落点与降级：C 臂需至少一个非 CUDA rollout worker；若 MPS/HIP 均 blocked，如实降级为 CUDA 跨设备（4090+4060）并标「设备异构非后端异构」，写进诚实边界。
- 验证任务可学习性：base 模型对任务抽样 pass rate 非 0 也非全 1（否则降难度/换题并记录）；结果写入 audit JSON。

### FR-702 RL 调度原语（`rl/` 包，M3.1）

- 新建 `rl/` Python 包（本地编排器纯 stdlib；远程训练/生成脚本跑在 GPU 主机）：
  - **adapter 版本**：单调递增 `v{n}`；产物 `versions/v{n}/adapter_model.safetensors` + `manifest.json`（sha256、parent_version、train_steps、published_at）。
  - **租约**：调度器 → rollout worker 的 `(lease_id, version, prompt_batch, ttl)`；lease 事件（grant/release）落事件流；版本切换只在新 lease 生效，不打断已发 lease。
  - **样本队列**：`samples.jsonl`（prompt_id、prompt、completion、reward、policy_version、lease_id、worker_id、ts_ms）。
  - **staleness 上限**：`max_staleness`（版本滞后上限）；learner 仅接受 `current_version − sample.policy_version ≤ max_staleness` 的样本；超限记 `sample_discard_stale` 事件（lag 入事件），计统计不入更新。
  - **角色配额**：`role ∈ {colocated, rollout, learner}` + 并发配额配置（三组对照由此切换）。
  - **事件流**：`rl-event-v0` JSONL（`lease_grant`、`lease_release`、`rollout_start`、`rollout_finish`、`sample_discard_stale`、`learner_step_start`、`learner_step_finish`、`version_publish`），字段与校验器入 `rl/events.py`。
- learner 训练：white 4090（transformers + peft）LoRA（rank 8 / alpha 16，q/k/v/o proj；AdamW）+ GRPO-lite（同 prompt 组 G=4，组相对优势 `(r − mean)/(std + eps)`）；不依赖 trl；不修改 HCP 核心协议（零 Rust 改动）。

### FR-703 E6 三组对照（`PHASE=e6`）

- 任务与数据：确定性合成 verifiable-reward 任务（两位数加法，prompt 集 train n=64 / eval n=32，seed 固定；reward = 1.0 正确 / 0.0 其余，答案解析规则写入 METRICS §13）；模型 Qwen2-0.5B（主）；1.5B 权重缺失记 `model_1_5b: not_available` 不阻塞（验收以 0.5B 为准）。
- 三组（同任务、同种子、同超参；每臂 n=1 轨迹，steps=16、prompts/step=16、G=4、max_new_tokens=8）：
  - **A co-located 同构**：white 4090 单进程串行「rollout 批 → learner 步」，`max_staleness=0`（无异步重叠）。
  - **B 解耦同构**：rollout（laptop 4060，CUDA）与 learner（white 4090，CUDA）独立并发，异步样本队列，`max_staleness=2`。
  - **C 解耦+异构 rollout**：rollout 池 = CUDA worker（laptop 4060 或 white）+ 非 CUDA worker（本机 MPS/MLX 优先，按 FR-701 审计），learner 在 white 4090，`max_staleness=2`；若非 CUDA blocked 按 FR-701 降级并标注。
- 指标（`rl-run-v0`）：`samples_per_s`（accepted / window）、`learner_utilization`（learner busy_ms / window_ms）、`staleness`（max/mean/p50/p90 + histogram）、`reward.curve`（step → train mean / eval）、`counts`（generated/accepted/discarded_stale/learner_steps/versions_published）、`window_ms`、`data_source=measured:e6-rl`。
- 输出：`raw/rl_e6_{a,b,c}.json` + `raw/rl_{a,b,c}_events.jsonl`；每臂一项。

### FR-704 报告与文档（`PHASE=analyze`）

- `reports/007-rl-scheduling/summary.md`（生成器读 raw；缺 raw 写 skipped 不崩），6 节：
  1. 环境与后端审计（hosts / deps / models / 可学习性 pass rate）；
  2. 调度原语与版本/租约/staleness 机制（事件计数与时间线摘要）；
  3. 三组对照表（samples/s、learner 利用率、staleness 分布、discarded、versions、window）；
  4. reward–steps 曲线（initial vs final eval reward、train mean）；
  5. 诚实边界；
  6. 复现命令。
- `reports/007-rl-scheduling/cmd.txt`；`docs/METRICS.md` §13「E6 RL 调度口径（007）」；000 tasks M3.1/M3.2 注记。

## 4. 非目标（明确不做）

- 不宣称 RL 算法创新：使用既有 LoRA + GRPO-lite（不引 trl）；不做长训收敛 / SOTA 调参（steps=16/arm 小规模）。
- 不做统计显著性 / 多种子重复（单 seed 单轨迹 n=1，描述性对照 + 机制解释）。
- 不改 HCP 核心协议（零 Rust 改动）；rollout 不走 HCP 数据面/ring。
- 不承诺 1.5B 必做（权重缺失可记 not_available；Qwen2.5-3B 仅可选替补，验收以 Qwen2-0.5B 为准）。
- 不把 A/B/C 的吞吐/利用率差异写成因果定律（跨设备、跨后端、并发结构不同）；不做 off-policy 收敛理论。

## 5. 验收总则

- Python：`python3 -m py_compile rl/*.py rl/tests/*.py`；`unittest discover -s rl/tests` 全绿；既有 `experiments/bench/tests`（≥166）与 `sim/tests`（168）不回归。
- 脚本：`bash -n scripts/run_e6_rl_scheduling.sh`；`PHASE=audit|e6|analyze|all` exit 0（缺主机/依赖 blocked 不崩）。
- 三臂各产出 `rl_e6_<arm>.json` + 事件流；A staleness=0、B/C 有 staleness 分布与 discard（或如实说明未触发及原因）；报告 6 节数值可核对。
- 报告含 commit、命令、审计、三臂指标、诚实边界；`raw/` 不入库；零 Rust 改动。
- 每个任务一个 commit + tasks 勾选 + graph-memory 记 evidence（source 含 commit 与命令）。
