# 完整预算纹理优化与真实UE迁移（已完成）

[最终报告](../../docs/results/FULL_BUDGET_ATTACK_TRANSFER_FINAL_REPORT_20261031.md)、[八项目标审查](evidence/all_eight_requirements_review.json)、[完整来源审计](evidence/goal_completion_audit.json)、[独立执行复核](evidence/execution_integrity_review.json)、[冻结协议](docs/PROTOCOL.md)、[完整执行记录](docs/EXECUTION_RECORD.md)。

唯一960步、12视角各80次梯度、963实际UE/Oodle编码、240/480/960检查点、同PNG两轮原生评价及最终6同PNG代理均完成。原生总78=72纹理场景+6独立灰图，未训练PRN。14最终QA面板均与先前实际直接查看面板逐字节一致，来源visual_review.json。

|集合/域|车辆新增抑制|全类别区域新增清除|
|---|---|---|
|优化12代理|7/9|8/10|
|优化12UE两轮确认|2/10|1/11|
|最终6代理|0/5|0/6|
|最终6UE两轮确认|0/5|0/5|

对应代理成功的UE保持：车辆1/7（0938），区域0/8。真实车辆确认0938/3904，区域3904；0938错分bed仍非区域清除，3904代理初始漏检不计对应迁移，2739两轮跨阈值不计确认清除。4161原生初始已漏检，且旧参考/本轮原生可见性对应未证实，限制已完整披露；没有换视角或调整相机。

实验完成；代理在优化12上有限成功，全部代理目标未达。局部真实UE成功与充分优化后的迁移差距同时保留，最终6代理无新增成功，泛化成功未证明。本预算结束，无自动扩大优化或参数搜索。

[最终PNG](frozen/selected.png)选960步，SHA2cff53a97adeecf239db1fad985287481a6a90c4636b2d7e977f77ca9337e88e；相对原bf RMS×25531.581/max234，明显变化，不称小扰动。a78/原249-61-3/313灰/scale100/repeat/槽0与3/正式conf.25不变；实际编码数值前向、resident-base avgpool STE反向是近似。

一次缺依赖和四次同卡运行中外部占用增长OOM完整保留。原失败集合只按gray1、重复17、tail4、last15成功11成员验收，不整体标成功。最终last4_completed.json为74图复用+4缺失完成记录；其他旧续采完成标记未生成。原17科学源未改，后验审计适配器与旧版本均留存。当前所有自有任务已退出，旧PID不得重启。

服务器权威run=/data/zhurunze/TACO_Reproduction/experiments/full_budget_20261031/run_20261031_022654_UTC。本机镜像1,166交付文件已逐SHA核验，见local_delivery_manifest.json/evidence/local_delivery_review.json；完整原生PNG、日志、codec二进制mip及优化器权重留服务器。源码/编码清单/冻结PNG/14QA/正式指标/全部审计已镜像。
