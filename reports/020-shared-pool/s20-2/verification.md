# 020 S20-2 验证与证据边界

## 最终有效记录

- `raw/run.json`：`local-pass`，SHA256 `c285b90fd0d7475bfb3a64fb80a90ccf2e8b0b5d5d35314e7dcf0686e387c503`。
- `preregistration.json`：SHA256 `9d73c78e20ab08cd4c9fc2f87de6df36636a9246ac09006205c1b4316aa91468`，先于真实故障/恢复测量落盘。
- S20-1 `reports/020-shared-pool/raw/run.json` 哈希仍为 `ce71ad2782e25853656767de3ad75dec3cfd96ea47ea59ab87c6d0c353607f1f`，未修改。
- checkpoint：`raw/recovery-checkpoint.pt`，含 LoRA、AdamW state_dict、version、attempt/sample ledger、完整 ready 样本、next_batch、事件和质量。
- 运行时源代码哈希存于 raw。最终 `experiments/bench/shared_pool_recovery.py` 哈希 `137bef15eec835f3b0fc4c8145a8a22a28ce979ece19d2f8fc52838c77966e9a`；测量后仅扩展报告文字，未改变执行或校验逻辑。

## 实际故障与守恒

control：20 executed/generated/accepted/consumed，0 故障；recovered：28 executed、24 个唯一发布、20 accepted/consumed、4 TTL expired、4 before-publish unpublished、4 duplicate publications、1 before-execute failure、0 duplicate consumption。

预注册四类 RL 故障均有实际事件：批 0 TTL 真实经过时间大于 1ms；批 1 执行前异常没有生成/KV；批 2 真实生成后发布前异常；批 3 accepted 后 ack 异常并重放持久化结果，未重新生成。三次重派保持 sample id 和采样 seed，control/recovered 的接受样本输出与最终 CPU adapter 一致。两臂均 2 次 AdamW、8 个有效优势样本，六次留出评分均 0.125。

## 独立 PID 与 online 连续性

checkpoint PID 31433，resume PID 31485；checkpoint→resume ready 窗口 9805.20ms，其中加载 2272.15ms。ready batch 2 的 generation PID=31433、update PID=31485，生成结束 wall time 早于 checkpoint，`restored_from_checkpoint=true`，没有重新生成。

恢复窗口内有 23 个 online 事件和 3 个请求完成，`long-0`、`post-resume-0` 均在 resume 后完成。online PID/instance id 与基础权重哈希保持不变。跨进程窗口只用 wall clock，TTFT 只用控制器单调时钟。

checkpoint 时 version=0、optimizer steps=[]，因为前两批没有非零优势更新；这是实际空 AdamW state 与超参数的保存/恢复，不宣称非空 optimizer moment。resume 后批 2 产生第 1 步，最终两臂均为 2 步且 adapter 一致。

## 在线失败、SLO 与清理

`burst-1-a000` 在真实 decode/KV 释放后、客户端发布前抛出 EOFError，输出未发布；`burst-1-a001` 使用同一 online instance/MPS slot，失败输出、重试输出和参考输出逐 token 一致。最终 TTFT=311.63ms，满足 500ms SLO；本次没有故障导致的 SLO 违例，未补造。两臂均 9/9 SLO met。

终态 ready/pending/lease/online queue/MPS owner/active KV 为零。control/recovered controller post-cleanup MPS current 均为 0，MPS driver 均约 31.14MiB，RSS 和非零 driver 原样保留；RL worker post-cleanup 也记录 RSS/MPS/KV/quota。

## 检查与开发记录

```text
020 recovery: TTL, boundary faults, online retry, ready restore, PID, quality, and cleanup agree
Ran 36 related tests in 0.660s — OK
py_compile exit 0
```

首次完整真实运行通过故障/守恒检查，但 `OnlineTrace.model` 使 post-cleanup MPS current 仍接近完整模型大小。该运行完整保留于 `invalid/controller-model-retention/`，不纳入最终 raw。修正模型所有权并增加内存下降校验后，按相同预注册重跑得到上述最终记录；未改变故障点、seed、trace、SLO 或训练预算。

本结果仅证明本机合成故障触发、真实 Python 异常边界和独立进程恢复，不证明硬件故障、跨机恢复、ring 恢复或性能/质量优势。
