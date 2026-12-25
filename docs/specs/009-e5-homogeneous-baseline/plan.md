# 009 e5-homogeneous-baseline — 技术方案

## 0. 总体思路

零 Rust 改动；**不重写 E2 驱动**：复用 005 的 `experiments.bench.cli gen-trace / drive / runtime-events / aggregate / bench-report` 与 `compare-arms` 的字段口径，新写一个脚本 `scripts/run_e5_homogeneous_baseline.sh` 承载三件事：

```
PHASE=audit    只读探测 5 主机的 4 后端（MPS/CUDA/HIP/NPU）→ raw/e5_backend_audit.json (e5-audit-v0)
PHASE=single   最强单域（white 4090；回退 laptop 4060）单 worker CP=1 同 trace → raw/e5_single_*
PHASE=homog    同构多卡（sd-1/sd-2/a100-4x，如可得）→ raw/e5_homog_* 或 raw/e5_homog_blocked.json
PHASE=analyze  汇总 raw → reports/009-e5-homogeneous-baseline/{summary.md,cmd.txt}（5 节）
```

`PHASE=all` = audit → single → homog → analyze；`SKIP_AUDIT=1` / `SKIP_SINGLE=1` / `SKIP_HOMOG=1` 复用已有 raw。`raw/` 落入 `reports/009-e5-homogeneous-baseline/raw/`（被 `.gitignore:10` 忽略，不入库）。

端口段：`29910–29912 / 18192`（与 005 的 `29710–29712/18190`、008 的 `29810–29812/18191` 不冲突）。

## 1. FR-901 后端可达性审计（`PHASE=audit`）

- 主机矩阵（硬编码默认值，env 可覆盖；来源 `harness/infra.yaml`）：
  - `mps`（本机 Mac，`uname -m`/`sw_vers`，`rust/target/release/hcp-ringattn-rust`，`MODEL_DIR=/Users/stark_sim/models/qwen2-0.5b`）
  - `white`（`stark@100.118.253.68`，CUDA RTX 4090 24GB，`/home/stark/models/Qwen2-0.5B`）
  - `laptop`（`stark@100.96.154.1`，CUDA RTX 4060，`MODEL_DIR` 硬编码在 005 口径）
  - `sd-1`（`user@100.64.0.93`）、`sd-2`（`user@100.64.0.94`）（各 4×4080 SUPER）
  - `a100-4x`（`root@223.109.239.30 -p 25412`，4×A100-SXM4-40GB；模型 7B）
  - `pearl`（`stark@100.111.242.55`，HIP RX 9060 XT gfx1200，`/home/stark/models/Qwen2-0.5B`）
  - `npu`：无主机 → `archived`（列出归档报告路径）。
- 每台探测（只读，`ssh -o BatchMode=yes -o ConnectTimeout=6`，每主机 ≤ 1 次命令）：
  - 连通性（输出 `OK <hostname>` 或失败原因 → `blocked:ssh_unreachable|ssh_timeout|ssh_auth`）；
  - 设备：CUDA `nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader`；HIP `rocminfo | grep -m2 Marketing Name/gfx`；本地 `uname -m`；
  - 资产：模型目录存在（`test -f <model>/config.json`）、release 二进制存在（`test -x <repo>/rust/target/release/hcp-ringattn-rust`）、`git -C <repo> rev-parse --short HEAD`；
  - `status = restored` 当且仅当：ssh 可达 且 设备存在 且 模型 config.json 存在 且 二进制存在；否则 `blocked:<reason>`；无主机 `archived`。
- 输出 JSON 顶层：`schema="e5-audit-v0"`、`captured_at`、`hosts`（数组：name/backend/host/status/device/model_present/binary_present/git_head/error/evidence_cmd）、`archived_evidence`（NPU 等归档报告路径列表）、`summary`（每后端 restored/blocked/archived 计数）。
- 最小推理 smoke（可选，`PHASE=smoke` 或 audit 内尽力）：对 restored 的 CUDA white / HIP pearl 尝试 `hcp-ringattn-rust --infer-model-dir <model> --infer-prompt "Hello" --infer-max-tokens 2`（超时 180s），记录 `smoke_exit`/`smoke_ms`/`smoke_error`；失败则把该主机改 `blocked:smoke_failed`（不伪造）。smoke 结果写入 audit JSON 的每主机 `smoke` 字段。

## 2. FR-902 最强单域基线（`PHASE=single`）

- 负载与 005 E2 默认完全相同（同 trace 文件内容可比对、`meta` 记录参数）：`TRACE_SEED=7, NUM_REQUESTS=4, LONG_RATIO=0.34, SHORT_PROMPT 32-48, LONG_PROMPT 96-128, SHORT/LONG_OUTPUT 2, ARRIVAL_RATE_PER_S=1.0, START_MS=0, fcfs, RESERVE=1536`；模型 `Qwen2-0.5B`；trace 由本地 `experiments.bench.cli gen-trace` 生成 `raw/e5_trace.jsonl`（与 005 默认参数一致 → 可与 005 raw 共享同一 trace；报告注明）。
- 实施路径（按序尝试，成功即止，失败写 blocked 记录）：
  1. **white（首选，RTX 4090 24GB）**：`ssh white` → `cd ~/hetero-cp-ringattn && git fetch origin && git checkout main && git pull`（源码只经 git remote 同步，符合偏好）→ 若需要构建：`source` 环境（`LD_LIBRARY_PATH=/home/stark/libtorch/lib`、`LIBTORCH=/home/stark/libtorch`、`PATH` 含 cargo；cargo 走 rsproxy 联网）`cargo build --release --features tch-backend` → 启动 coordinator（`--distributed-role coordinator --listen-addr 127.0.0.1:<COORD> --num-domains 1 --worker-addrs 127.0.0.1:<W0> --http-addr 0.0.0.0:18192 --dispatch-mode cp1 --scheduling-policy fcfs --trace-jsonl ... --activation-reserve-mb 1536 --model-dir ...`）与 1 个 worker（`--distributed-role worker --domain-id 0 --listen-addr 127.0.0.1:<W0> --coordinator-addr 127.0.0.1:<COORD> --num-domains 1 --model-dir ...`，`HCP_TCH_DEVICE=cuda:0`）→ 预生成 prompts（`gen_prompt`）→ 在 white 上跑 `python3 -m experiments.bench.cli drive --trace ... --http-url http://127.0.0.1:18192/...`（或从本地 Mac 经 Tailscale 访问 white:18192；以脚本实测可行者为准）→ 采集 `/metrics` → 停服 → 拉回 `responses.jsonl`/`runtime_events.jsonl`/`metrics.json` 到 `raw/` → 本地 `runtime-events` + `aggregate` + `bench-report`（同 005 字段）。
  2. **回退 laptop（RTX 4060）**：沿用 004/005 模式（本地 Mac 起 coordinator `--num-domains 1 --worker-addrs <laptop_w0>`；laptop 只起 1 个 worker；`/tmp/hcp-m0.3-src` 快照方式同 005/008 脚本）→ 同 trace drive → `raw/e5_single_*`，`meta.hardware` 标注 `laptop RTX 4060`。
  3. 两路都失败 → `raw/e5_single_blocked.json`（试过哪些主机、各失败原因、checked_at），报告 §3 写 blocked，不伪造。
- 产物：`raw/e5_trace.jsonl`、`raw/e5_single_drive.json`（或 cli 输出）、`raw/e5_single_responses.jsonl`、`raw/e5_single_runtime_events.jsonl`、`raw/e5_single_metrics.json`、`raw/e5_single_aggregate.json`、`raw/e5_single_bench_report.json`、`raw/e5_single_meta.json`（host/backend/device/model/precision/trace 参数/命令）。
- 字段与 005 相同（goodput、TTFT p50/p99、TPOT、completed、slo_met 等）；与 005 三臂同表并列时**显式声明硬件差异**（单域 4090 或 4060 vs 两域 MPS+4060）。

## 3. FR-903 同构多卡 TP（`PHASE=homog`，如可得）

- 先检查 audit 中 `sd-1`/`sd-2`/`a100-4x` 是否可达且资产齐备（≥2 且同构卡）；不可达 → 写 `raw/e5_homog_blocked.json`（hosts_checked、各失败原因、checked_at）并退出 0（不重试不隐藏）。
- 可达时：在同节点起 coordinator + 2（或 4）域 worker（`--num-domains N`，同 005 ring 口径、`--dispatch-mode ring` 或 `cp2` 以实际支持为准），同 trace 驱动；模型必须同 `Qwen2-0.5B`（a100 仅 7B → 若不能放 0.5B 记 blocked:model_mismatch，不上 7B 当 E5 性能）。
- 报告 §4：成功则同字段表；否则 blocked 记录 + 归档引用（`docs/A100_VALIDATION_REPORT.md`：4-domain 7B 正确性/长上下文，仅作「同构多卡可行」的归档边界，不写 E5 性能结论）。

## 4. FR-904 报告与文档（`PHASE=analyze`）

- `reports/009-e5-homogeneous-baseline/summary.md`（生成器读 `raw/`，风格同 008 脚本：相对路径 `_rel`、缺 raw 写 skipped）：
  1. §1 输入与拓扑（commit、日期、主机清单、同负载/同模型/同精度声明、MiB/单位）；
  2. §2 后端可达性审计表（host × backend × status × device × model/binary × smoke）；
  3. §3 最强单域基线（arm 表：hardware/model/goodput/TTFT p50/p99/TPOT/completed；blocked 则写原因）；
  4. §4 同构多卡（成功表或 blocked + 归档边界引用）；
  5. §5 与 005 异构两域臂的同负载对照（descriptive；硬件差异声明、非因果、n=1 无显著性）+ 诚实边界（spec §4 逐条）。
- `reports/009-e5-homogeneous-baseline/cmd.txt`：实际命令与 env 快照。
- `docs/METRICS.md` §11「E5 同构基线口径（009）」：E5 字段（与 E2 相同）；同负载/同模型/同精度三约束；`meta.hardware/model/params` 臂别标注；最强单域 vs 同构多卡 TP；3/4 后端可达性口径（restored/blocked/archived）；不可得时归档边界；不把不同硬件对照写成因果。
- 000 `tasks.md` M2.4 注记 009（S9-Z 勾选）。

## 5. 验证与风险

- 验证：`bash -n scripts/run_e5_homogeneous_baseline.sh`；`PHASE=audit` exit 0；`PHASE=analyze` exit 0；`PHASE=single` 实跑（或 recorded blocked）；`py_compile` + `unittest discover`（≥166，不回归）；`git diff <008 close>..HEAD -- rust/` 空（零 Rust 改动）。
- 风险与回退：
  - white 构建 CUDA 二进制可能耗时/失败（缺 cargo/依赖/网络）→ 记录 blocked，回退 laptop 4060 单域；
  - ssh 受沙箱/网络限制（BatchMode 失败、Tailscale 抖动）→ audit 记 blocked，脚本不崩；
  - pearl HIP 缺模型（需 rsync Qwen2-0.5B 或已有路径）→ 记 blocked:model_missing 或跳过 smoke（仍记设备可达 = restored？——**不**：按 spec restored 需模型+二进制齐备，否则 blocked）；
  - sandbox 命令不允许读 ~/.ssh 时，ssh 步骤单独命令执行（与 git push 同处理）；
  - 同构多卡主机不可达（sd-1/sd-2 tailscale 超时观察）→ 直接 blocked + 归档边界。
