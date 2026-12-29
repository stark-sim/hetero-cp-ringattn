# 016 单元 A：跨机独立执行与失败重派

结论：**通过本单元验收**。有效证据为 `raw/cross-host-v4/`，`data_source=measured`；故障触发为 `synthetic-fault-at-real-executor`。本结果只覆盖独立请求、争用、释放、拒绝、去重和失败重派，不代表真实 KV 交接或任务内协作完成。

## 环境与接入

- 严格用 `lookup.py white|laptop --from mac-local` 返回的 `ssh_argv`，保留 BatchMode、StrictHostKeyChecking、HostKeyAlias、UserKnownHostsFile、端口和密钥路径；未读整个 inventory，未猜用户，未安装或持久部署。
- white：RTX 4090，Python 3.14.7，torch 2.14.0+cu130，transformers 5.16.1；laptop：RTX 4060 Laptop，Python 3.11.15，torch 2.13.0+cu130，transformers 5.14.1。当前只读审计见 `raw/audit-{white,laptop}.json`。
- 两端模型 config SHA256 均为 `b2388df676bbbe4f6aae6b617bdfa6e7c471c7a5b23862baae3dfbf85a5fe9ef`，权重 SHA256 均为 `9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad`。config 为 qwen2、24 层、hidden 896、GQA KV heads 2、上下文 131072。
- laptop 的默认 HF cache 探测未命中，改用 007 历史记录给出的 `/home/stark/models/Qwen2-0.5B` 并重新读取 config/tokenizer/权重验证；不是沿用历史可用性结论。

## 固定请求与逐 token 结果

两端常驻加载同一权重，实际运行 dtype 均为 float32（不是 config 默认 bf16），CUDA、eager attention、greedy；输入 19 token，输出预算 12 token。完整输入见 `raw/cross-host-v4/fixed-input.json`，参考见 `raw/reference-output.json`：

`[576, 4226, 1265, 387, 264, 3175, 11652, 13, 576, 4226, 1265, 387]`

reference(white)、independent(laptop)、contended(white)、reuse(white)、failover(laptop 重派) 均逐 token 相等，mismatches 均为空。duplicate 返回同一逻辑结果，没有新执行。

## 同轨迹状态证据

`raw/cross-host-v4/events.jsonl` 使用 Mac 控制器同一 `perf_counter` 时间轴。成功 attempt 均有 `acquire/send/first-received/finish/release`，请求另有 arrival；远端只返回自身 `remote_ttft_ms/service_ms`，没有跨机本地时钟相减。

- **双机独立与争用**：reference 与 independent 在两端并行；contended 已到达但直到 reference 释放后才 acquire/send，证明同机独占隔离而非并行混用。
- **释放复用**：reference、contended、reuse 依次复用 white；每次 release 后占用归零。
- **永久不可行**：permanent 的输入加输出预算超过上下文墙，rejected，未 send、未 acquire。
- **失败重派**：failover-a1 在 white 真实算出首 token 后，由注入命令执行 `os._exit(73)`，控制器观察到真实 SSH/stdout EOF，记录 failed 并释放；failover-a2 使用同一 request_id 在 laptop 重新执行，未再次注入，finish/release 成功。故障是合成触发，进程与传输失败及重派执行是真实的。
- **逻辑去重**：重复提交 failover 返回 failover-a2 的缓存结果；该逻辑请求只有两次 send（首次失败和重派），没有第三次执行。
- **终态**：`occupancy_after={white:0,laptop:0}`，`worker-close.json` 两端均为 true。

远端服务时间（仅本机单调时钟差，非跨机时延）：reference 499.67 ms、independent 712.21 ms、contended 73.77 ms、reuse 84.11 ms、failover 135.07 ms。首轮包含冷运行影响，样本仅一次，不作设备性能排序或普适结论。逐请求 Mac 原始时间戳见 events，不在这里用远端时间拼凑网络时延。

## 检查与开发失败保留

- `python3 -B -m unittest experiments.bench.tests.test_elastic -v`：6 项通过，覆盖重派不重复注入、并发/顺序去重、争用独占、永久拒绝、生命周期和释放；raw 为 `raw/offline-tests.log`。
- 独立复算 `raw/raw-audit.json` 为 PASS：逐 attempt 事件序列、12 token 参考、失败→重派、去重、争用顺序和零占用均一致。
- v1 远端 `-c` 引号错误，未运行模型；v2 事件回调签名错误；v3 错把故障注入也传给重派端，导致 laptop 同样退出。这些 raw 全部保留但不作为有效结果。v4 修正为只注入首次 attempt，并通过全部验收。
- 性能锁授予和释放原文见 `performance-lock.txt`，无时间戳，未补造。真实运行后所有 worker 已关闭并明确释放锁。

## 后续单元

B 已完成，真实 KV、双参考、成本及损坏清理见 `handoff-summary.md` 和 `raw/kv-handoff-v2/`。C 已完成，真实 N=2 ring、三次交错选择、通信/释放和失败回退见 `ring-summary.md`、`raw/ring-smoke-v1/`、`raw/dynamic-v3/`；限定轨迹选择 independent:white，未外推普适排名。
