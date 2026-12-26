# 存活检测目标 × 真实UE锚定：四组独立研究

本阶段已完成，按预声明重复失败分支结束；旧6.041%有限loss收益及其他失败结论保留，不重启旧实验。

- [最终报告](../../docs/results/SURVIVAL_ANCHOR_FACTORIAL_FINAL_REPORT_20261030.md)：24图完整；D有实质强置信度下降，但2128原loss重复差.821146超过限额.341314，完整验收失败，不扩大。新增车辆抑制/全类清除均0/3，最终6封存。
- [六项目标审计](evidence/goal_completion_audit.json)、[完整数据与决策审计](evidence/factorial_audit.json)、`completion_status.json`；本地证据摘要在evidence，全部原图/梯度/编码权威现场在服务器run_20261030_121534_UTC。

- [缓存诊断结果](docs/CACHE_DIAG_RESULT.md)：弱候选主导下降假设不成立；约10个强重叠候选承载主要损失，最强置信度仍存活。近景贡献约99%联合梯度投影，主要近乎正交而非强冲突；不加入均衡或梯度手术。
- [冻结四组协议](docs/FACTORIAL_PROTOCOL.md)：A原代理/原损失、B加存活项、C真实UE图像锚定、D组合。仅两个因素，无额外正则/剂量/轮次。
- `frozen/config.json`及`frozen/freeze.json`：在新UE图前固定共同当前纹理、原全局边界、三视角候选集合、权重/边际、24图预算和唯一确认选择规则。
- `baseline_launch.json`/`baseline_organizer_status.json`：独立会话中的6张共同基线及同CPU评估；先核实真实PID/状态，不重复启动。

四组各4步／12次视角梯度，4个真实编码，全部4 PNG先封存再采12候选UE图。唯一确认对象按冻结规则选D并始终确认A，共6确认图。所有作业已结束，原PID和pending日志只属历史。实验完成、可靠优化未验收、攻击成功未证明、泛化未检验；不自动60步／扩大边界，不换组补确认。
