# 训练后接续复核与编码服务准备

2026-11-02：GPU3单次训练2220380最近已实际2525/6000步，过程正常。未修改cec25f…训练冻结源，没有新初始化/权重试验。

`queue_review_and_freeze_corrector.py`已脱离SSH启动，实际PID2230113，状态data/training_completion_review_queue_status.json，日志data/training_completion_review_queue.log。只等待明确的2220380及本run终态；观察失败或PID缺失不触发训练重启。训练完成后复核6000行角色/三损失权重、四份4707参数模型与连续Adam步数、双重留出28配对/14响应对的偏差算术及预声明排序，输出data/training_completion_independent_review.json和selected_corrector_freeze.json。当前仍等待，不将入队称为已通过或已选模。

复核只使用已有日志/权重/评价，不再调用模型前向或更新。它不宣称重放了全部评价像素，也不把验证改进称为真实攻击成功。

新增`shared_codec_service.py`支持每块固定641个真实UE/Oodle请求、重新20秒GPU稳定准入并提供一致的Python UUID快照，不做占位请求；运行中不因外部PID主动让卡。尚仅语法检查，未启动，须先完整攻击源冻结和实际梯度预检通过。

`shared_attack_proxy.py`已补新测试上下文参数接口：任何新测试输入文件读取前要求方法/模型/最终PNG冻结、选中模型SHA一致、16视角实际构图门禁及同一最终PNG绑定的几何上下文。接口目前仅语法检查，未打开新16 RGB/灰/深度。实际上下文生成、相机资产准备与原生调度仍待实现/核验；不能把接口存在当最终验收已执行。

接下来仍须最终选定模型的实际编码前向/固定部件/部署投影/梯度核验与冻结候选集合，完整协调器、新测试上下文及原生调度，然后一次2560更新和160新增图固定预算评价。训练、攻击、泛化成功分别报告。
