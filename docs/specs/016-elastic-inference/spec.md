# 016 弹性跨机推理（E12）

状态：completed（A/B/C 均在 white+laptop 限定短请求轨迹完成；适用范围见 ring-summary，未做链路降级矩阵或大规模外推）。目标是从每请求单设备独立执行，逐步走到真实 KV 交接和任务内协作；独立执行正确、跨机失败可重派是后续协作的前提，不得用本机双进程、仿真或合成输出替代真机证据。015 的候选/账本语义和 018 的常驻执行经验可复用，旧报告保持不变。

## 范围与不变量

- 控制器在 Mac 记录每请求 `arrival/send/first-received/finish/release` 的同一单调时钟时间；执行端只报告自身单调时钟服务耗时。禁止跨机直接相减本地时钟，网络 RTT 不得混入远端服务耗时。
- 同一逻辑请求有稳定 `request_id`，每次执行另有 `attempt_id`。已提交结果按逻辑请求去重；失败尝试、重派尝试和最终唯一结果均可从 raw 区分。终态所有设备租约/占用为零。
- 同模型、权重、精度、输入 token 和输出预算下，独立请求输出与参考逐 token 比较。设备差异、失败和重派不得改变请求预算。
- 暂时争用必须排队或选择其他可行设备；永久不可行必须 fail-closed 拒绝。释放后的设备可复用。一台执行端真实 EOF/异常后，另一台物理设备可重派；合成故障必须标注注入点，真实传输失败与模型执行结果分别记录。
- 不安装依赖、不持久部署、不改 Rust。远端脚本通过 SSH stdin/stdio 临时运行，模型只读加载，退出即释放。

## 单元 A：跨机独立与失败重派（本次验收）

1. 用 inventory 的 source-specific `ssh_argv` 和 host-key pinning 解析并连接 white/laptop；重新审计 Python、torch、transformers、模型 config、权重路径和设备，不沿用 007 的可用性结论。
2. 至少两台物理机常驻加载同一 Qwen2-0.5B，以 float32、相同输入 token 和输出预算独立解码。保存环境审计、模型/分词器摘要、控制器与执行端原始事件和参考输出。
3. 同一轨迹覆盖双机并行、同机争用隔离、完成后释放复用、永久不可行拒绝、执行端注入崩溃导致真实 SSH EOF 后跨机重派，以及重复逻辑请求不重复执行。
4. 离线定向测试覆盖状态机、去重、暂忙与永久拒绝、失败释放/重派和时钟口径；真实运行单独标为 measured，注入故障标为 synthetic-fault-at-real-executor。

## 单元 B：真实 KV 交接

- 在同一模型兼容的执行端之间导出并传输真实 KV cache，校验层数、形状、dtype、序列位置和输入关联；接续输出与不交接参考逐 token 比较。
- 分别记录导出、传输、导入、接续的计算时间与字节数；失败不得把不完整 cache 当作成功。形成独立、PD 交接的公平同输入对照。

## 单元 C：真实任务内协作与弹性切换

- 接入既有 HCP/ring 执行路径，不修改 Rust；在至少两类设备/链路条件下验证真实协作输出与参考一致。
- 依据实测独立、交接、协作成本做候选选择，覆盖设备进入/退出、链路降级和协作失败回退。只有计入通信、同步和占用后仍更优才选择协作；负收益同样验收。
- 多 seed/交错重复、释放审计和独立复算后，才讨论收益或适用边界；不把本单元的独立执行结果外推为协作收益。

## 证据分级与限制

`measured` 表示本次真实模型/真实 SSH 执行；`synthetic-fault` 只表示故障触发方式，不否认其导致的真实进程/传输失败；`simulated` 仅用于离线状态机测试。原始日志必须保留失败尝试。无性能锁许可不得运行 Mac 控制器端到端性能测量；协调原文可保存，但不虚构时间戳。A/B/C 分别验收独立执行、KV 交接和真实 ring，三类证据不得互相冒充；注入失败请求的资源释放缺口必须保留。

## 集成直接复核（2026-12-29）

直接读取 `raw/dynamic-v3/run.json`、`preregistration.json`、`ring/trace.jsonl` 和事件，独立重算三次中位数为 independent:white=265.193 ms、independent:laptop=299.097 ms、ring=2708.069 ms、KV=5459.124 ms，按预注册规则仍选 independent:white。三个正常 ring trace 均为 `reserved_bytes=released_bytes=[249856,131072]、group_state=released`；request 4 明确为 `group_state=failed、released_bytes=[]`，只验证后续进程 teardown，不声明失败 ring 内正常释放。worker 退出后的独立回退成功不抵销该缺口。

最终组合命令在此前 143 项上增加 `experiments.bench.tests.test_elastic experiments.bench.tests.test_kv_wire rl.tests.test_dynamic rl.tests.test_recovery`，实际 **165 项通过**。`python3 -B -m py_compile experiments/bench/elastic_ring.py experiments/bench/elastic_dynamic.py` exit 0。跨机计时、KV wire 和释放口径见 `docs/METRICS.md` §16；未测链路降级矩阵、大规模并发、其他模型或普适协作排名。
