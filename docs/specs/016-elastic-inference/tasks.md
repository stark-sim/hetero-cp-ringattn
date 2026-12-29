# 016 验收任务

- [x] A1 重新审计 white/laptop 的 SSH、Python、torch、transformers、模型与设备，保存只读探测 raw。
- [x] A2 双物理机同模型/精度/输入/输出预算独立执行，Mac 五阶段计时、远端服务计时和逐 token 参考比较齐全。
- [x] A3 同轨迹验证争用隔离、释放复用、永久不可行拒绝、真实 EOF 后的跨机重派、逻辑去重和最终零占用。
- [x] A4 定向离线测试与真实命令/raw/摘要可复核，明确 measured 与 synthetic-fault 边界。
- [x] B1 真实 KV cache 导出、传输、导入与完整性验证，接续输出逐 token 对齐参考。
- [x] B2 独立与交接的同输入成本对照，覆盖失败清理和释放。
- [x] C1 接入真实 HCP/ring 协作并验证输出，测量通信、同步、占用。
- [x] C2 实测驱动独立/交接/协作弹性选择，覆盖设备退出和失败回退（未做链路降级矩阵）。
- [x] C3 三次交错重复和独立复算，报告适用范围及负结果。

A/B/C 已在 white+laptop、19 输入/12 输出 token 的限定轨迹关闭。PD/KV 交接不称为 ring；三次测量不证明普适收益。正常 ring 请求全部释放，注入失败的 request 4 保留 `released_bytes=[]` 负结果，只声明后续进程 teardown。
