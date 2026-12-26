# PRN先验引导的真实UE在环共享纹理攻击

本阶段仍活动，未完成独立攻击验收。冻结a78及唯一I=2d58dc3a…，不再训练PRN或共享校正器；全部旧模型、PNG、技术停止和失败保留。

一次768维共享纹理表示、一次正式初始化、64次真实UE在环更新；8优化/8开发，四检查点选择一次F、一次确认，不按结果追加分支。24池均已实际技术查看，按原顺序冻结前16，覆盖8方位×近远；其余备选不用于挑选有利结果。正常原生448、绝对480，技术恢复总计32以内且每目标最多一次；正式conf=.25等检测合同保持。

当前权威run：[run_20261103_052123_UTC](run_20261103_052123_UTC)。协调器3195696独立于SSH/本机关机运行，物理GPU0，同进程数值/梯度准入已通过，24灰图与32开发基线完成，真实UE反馈更新正在执行。计数与实际PID以`ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"`为准；不要重启存活进程，不因外部PID主动让卡，不干预别人。

- [冻结协议](docs/PROTOCOL.md)、design_freeze.json、final24_pool_freeze.json、final_technical_QA_freeze.json：方法/池/实际技术筛选来源。
- [执行记录](docs/EXECUTION_RECORD.md)：数值修复、源版本、采集/失败/恢复及实际画面QA。
- execution_source_freeze.json与execution_admission.json：当前源码/输入及执行准入；执行前失败源完整封存。
- [完成前缀审计入口](analysis/audit_completed_update_prefix.py)：逐步真实PNG/反馈/RNG/系数链重算，不调用模型或UE。
- [缓存统计复核入口](analysis/audit_cached_metrics.py)：开发基线模式可运行；final模式要求64步、唯一F和正式采集已完成，禁止提前读取最终数据。

BF→F整链与I→F本轮分开，车辆与全类区域分开，两域各自结果与对应成功分开；初始漏检不计新增成功，重复缺失保留未知。BF→F对应双域两项各50%为工程目标，非论文全部效果、统计显著性或跨场景普遍结论。64步/四检查点/唯一确认/最终16/实际QA/来源成本审计和交付全部完成后，才作一次路线判断，不自动扩大预算。
