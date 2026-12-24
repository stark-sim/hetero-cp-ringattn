# 002 bench-harness-v0 — 技术方案

## 1. 改动点与做法

### 1.1 指标字典（FR-205）

文件：`docs/METRICS.md`

- 定义 `bench-event-v1` 事件 schema（必填/可选字段、事件枚举、单位：ms/MB/bytes）。
- 定义每个指标的精确定义：TTFT、TPOT、goodput、观测窗口、分位（线性插值）、接纳率、完成率、峰值显存、字节、注入计数。
- E1–E7 → 指标字段映射表（只列字段与数据来源，不编造实验结果）。
- 报告模板（元数据头 + 指标表 + 产物 SHA-256）。

### 1.2 harness 模块（FR-201..204/206）

新增目录 `experiments/bench/`（纯 Python 3.9，无第三方依赖）：

| 文件 | 职责 |
|---|---|
| `__init__.py` | 包标记与版本常量 `SCHEMA_VERSION = "bench-event-v1"` |
| `trace_gen.py` | 混合负载 trace 生成：`generate_trace(config) -> list[dict]`、`write_trace(path, ...)`、`TraceConfig` dataclass |
| `schema.py` | 事件构造/校验：`make_event(...)`、`validate_event(ev)`、`load_events(path)`、`write_events(path, events)`、`EVENT_TYPES` |
| `metrics.py` | 聚合：`aggregate(trace, events) -> dict`、`percentile(values, p)`；核心规则见 spec FR-203 |
| `report.py` | `render_markdown(metrics, meta, artifacts) -> str`、`sha256_file(path)`、`write_report(...)` |
| `cli.py` | `gen-trace` / `aggregate` 子命令（argparse，`python3 -m experiments.bench.cli ...`） |
| `tests/test_bench.py` | 确定性、schema 校验、指标精确值、边界、报告 SHA-256、CLI 往返 |
| `README.md` | 用法与目录说明 |

关键约定：
- 时间统一整数毫秒 `ts_ms` / `arrival_ms`；窗口 `window_ms = max(ts_ms) - min(arrival_ms)`，下限 1ms。
- 分位 `percentile(values, p)`：排序后 `rank = (n-1) * p / 100`，线性插值；空列表返回 None。
- TTFT 取 `first_token.ts_ms - arrival.ts_ms`（`arrival` 取首个 `arrival` 事件时间戳，缺失时回退 trace 的 `arrival_ms`）；缺 `first_token` 的请求不进入 TTFT 样本并计入 `notes.ttft_excluded`。
- TPOT 取 `(finished.ts_ms - first_token.ts_ms) / (output_tokens - 1)`，`output_tokens <= 1` 时该请求 TPOT 为 null 不进入样本。
- SLO 判定：trace 中请求提供 `slo_ttft_ms`/`slo_tpot_ms` 时，相应指标存在且 <= 阈值才算满足；未提供 SLO 的请求默认满足（goodput 等同于完成速率）。
- 合成事件夹具仅用于测试（`tests` 内部构造），明确不冒充运行时数据。

### 1.3 M0.3 两域最小复现（FR-207）

- 优先尝试现有脚本（`scripts/run_cross_node_2domain_smoke.sh` 等）经 Mac MPS + laptop 4060（Tailscale 地址按 `infrastructure-inventory` 查询，不猜）。
- 产出目录 `reports/m0.3-two-domain-smoke/`：`cmd.txt`（实际命令）、`summary.md`（结果）、原始日志。
- 若远程不可达或环境缺失（模型/env/端口），写 `summary.md` 明确阻塞原因与已做的最小替代（如本地 `run_distributed_2node_smoke.sh`），不伪造成功。

## 2. 验证命令

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
# CLI 冒烟
python3 -m experiments.bench.cli gen-trace --out /tmp/trace.jsonl --seed 1 --num-requests 20
python3 -m experiments.bench.cli aggregate --trace /tmp/trace.jsonl --events /tmp/events.jsonl --out-json /tmp/metrics.json --out-md /tmp/report.md
```

## 3. 风险与回退

- 指标定义歧义：在 `docs/METRICS.md` 写死公式与样本排除规则；测试覆盖边界。
- 报告元数据依赖 git 环境：commit 获取失败时记录 `"unknown"`，不阻塞聚合。
- M0.3 远程环境不可控：按阻塞记录回退，不把失败包装成成功。
- 不改动现有运行时/调度代码，回退仅需移除 `experiments/bench/` 与相关 docs。
