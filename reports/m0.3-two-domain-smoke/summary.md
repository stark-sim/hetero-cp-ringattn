# M0.3 两域最小复现记录 — Mac MPS + laptop RTX 4060 CUDA

- 日期：2026-12-24（本地时间 00:24–00:26）
- 仓库 commit：`32701c9`（主仓 main，运行 `run_cross_node_2domain_smoke.sh` 时的 HEAD）
- 路由：`scripts/run_cross_node_2domain_smoke.sh`（未修改）+ 环境变量覆盖，完整命令见 `cmd.txt`
- 结果：**通过**（script exit code 0；coordinator/worker 日志见同目录 `*.log`，已被 `.gitignore` 忽略、仅本地保留）

## 拓扑与输入

| 项 | 值 |
|---|---|
| Coordinator | Mac（macOS，MPS 后端），Tailscale `100.121.35.138`，监听 `0.0.0.0:29500` |
| Worker 0 | Mac（MPS，domain 0），监听 `0.0.0.0:29501`，next peer = laptop:29502 |
| Worker 1 | laptop（Ubuntu，RTX 4060 Laptop 8188 MiB，CUDA，domain 1），Tailscale `100.96.154.1`，监听 `0.0.0.0:29502`，next peer = Mac:29501 |
| 远端源码 | laptop `/tmp/hcp-m0.3-src`（32701c9 源码快照，rsync 自本地；未改动 laptop `~/hetero-cp-ringattn` 旧工作区） |
| 模型 | Qwen2-0.5B（Mac `/Users/stark_sim/models/qwen2-0.5b`；laptop `~/models/Qwen2-0.5B`） |
| 负载 | 1 条 prompt，`SEQ_LEN=256`，`MAX_NEW_TOKENS=3`，prompt = 重复句 "The quick brown fox jumps over the lazy dog."（gen_prompt） |

## 结果（coordinator.log）

```
[coordinator] starting, num_domains=2, workers=[], listen=0.0.0.0:29500
[coordinator] QUIC endpoint listening on 0.0.0.0:29500
[coordinator] worker connection established (accept order 0)
[coordinator] worker 0 connected (accept order 0), capacity=8192 MB
[coordinator] worker connection established (accept order 1)
[coordinator] worker 1 connected (accept order 1), capacity=6633 MB
[coordinator] worker capacities after 1536 MiB activation reserve: [6656, 5097] MiB
[coordinator] loaded 1 prompt(s)

[coordinator] === Request 1 / 1 ===
[coordinator] generated:  the lazy dog

[coordinator] all requests done, shutting down workers
[coordinator] shutdown complete
```

worker 日志确认：两端均建立双向 QUIC 连接并打开 24 条层间 stream（Qwen2-0.5B 24 层），
ring attention 0..23 层全部跑完；随后 3 次 Decode 命令依次下发 token `279, 15678, 5562`，
`ReleaseRequest` 正常释放并优雅退出（`[multi-worker] all domains finished`）。

## 过程说明（诚实记录）

1. **首次尝试（4096 tokens）已中止，归档在 `aborted-seq4096/`**：默认 `SEQ_LEN=4096` 在 00:13 启动，
   到 00:23 仅推进到 worker0 的第 10/24 层；日志显示 Tailscale 中继路径上每层 Phase 2 `avg recv ≈ 20–40 s`
   （单 micro block 约 3.67 MB，带宽约 0.1–0.2 MB/s），预计总耗时 >30 min。因 M0.3 只要求**最小复现**、
   非性能测量，手动终止并以 `SEQ_LEN=256 MAX_NEW_TOKENS=3` 重跑；这不是正确性失败（路径在持续推进）。
2. **重跑（256 tokens / 3 decode）**：约 2 分钟完成（文件 mtime 00:24 → 00:26），exit 0。
3. **laptop 远端源码准备（非破坏性）**：laptop `~/hetero-cp-ringattn` 主工作区停留在旧 commit `717a8e0`
   且有本地未提交修改，未执行 pull/覆盖；改为 rsync 32701c9 的 `rust/`（源码，不含 target）与仓库根 `src/`、`include/`
   到 `/tmp/hcp-m0.3-src`，`rust/target` 软链到 laptop 既有 cargo 缓存（增量构建 11.8s），并在该目录临时
   `git init` + 本地 bare origin 使现有脚本的 `git pull --ff-only` 成为 no-op。副作用：laptop 主工作区
   `rust/target/release/hcp-ringattn-rust` 构建产物被刷新为 32701c9 源码版本（源码工作区未改）。
4. **清理**：脚本结束后本机与远端 worker 均已退出（`pgrep -fl hcp-ringattn-rust` 为空），端口 29500–29502 释放。

## 结论与边界

- M0.3 目标（Mac MPS worker + laptop 4060 CUDA worker 经现有 coordinator 路径跑通两域 ring 推理）**达成**。
- 本记录仅证明最小可运行性（1 请求 / 256 prompt tokens / 3 decode steps），**不是性能或指标结果**；
  延迟数据受慢速 Tailscale 中继路径与未优化 ring 传输影响，不应引用为基准。
- 本次运行未产出 `bench-event-v1` 事件（运行时埋点随 `003-scheduler-v1` 接入）；指标记录与报告链路见
  `002-bench-harness-v0`（`experiments/bench/`、`docs/METRICS.md`）。
