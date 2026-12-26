# D组合跨视角更新分配

本阶段已完成。D组合实际梯度诊断及唯一有界尺度均衡对照共27图，完整审计通过；均衡未获支持，不扩步、不搜索权重，不把旧阶段局部收益重标为验收通过。

- [最终报告](../../docs/results/VIEW_ALLOCATION_FINAL_REPORT_20261030.md)、[六项目标完成审计](evidence/goal_completion_audit.json)、[全部重复主指标图](evidence/confidence_repeats.png)、`completion_status.json`。
- 中/远相对J保守强置信度收益仅.004714/.009122，均低于.03；近景J/N重复及最坏对照退化也失败。新增车辆抑制/区域清除0/3，最终6未读，不进入攻击强度实验。

- [诊断协议](docs/DIAGNOSTIC_PROTOCOL.md)、[实际D诊断结果](docs/D_GRADIENT_DIAGNOSTIC_RESULT.md)、[技术修正](docs/TECHNICAL_CORRECTION.md)。
- [唯一分支及分析规则修订](docs/BRANCH_DECISION.md)：保留内置起点3倍条件false；综合两个状态连续证据，在新UE前决定唯一J/N有界均衡，不执行另一条UE分支。
- [新UE冻结协议](docs/UE_PROTOCOL.md)：4步/12视角梯度各组、原边界、固定27图次序、主V/S及全重复保守收益，loss辅助且不追认旧失败。
- `experiment_freeze.json`、`tests.json`、`experiment_launch.json`：采集前来源与10项机制/验收测试；服务器run_20261030_133110_UTC为已完成权威现场，旧PID不重启。

首个技术停止6梯度/12探针与修正后6有效梯度/24探针均保留；没有诊断新UE/PRN训练/编码或最终6访问。两最终PNG先封存后完成全部27图和实际审阅。实验完成、均衡优化未获支持、攻击未成功、泛化未检验；所有进程结束，无待运行实验。
