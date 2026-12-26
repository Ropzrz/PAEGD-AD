# 当前工程停止点与后续接口

本阶段目标仍活动，未完成；本记录用于接续，不能替代实际PID检查。

## 已执行与实际进程

- design_freeze.json、final24_pool_freeze.json已在任何新图/模型调用前冻结。768维、固定I、64步、8优化/8开发、24池、4检查点、448正常图/480绝对图、32恢复/目标一次；不要重选池、重选初始化或修改冻结数值。
- CPU低维合同、私有适配器两路径AST/原生计划合同通过。仅数学/静态，不是效果或实际画质检验。
- CPU NullRHI资产协调器3089487已完成（不要重启）；24新序列及两个MI位于`/Game/TACOReplay/PRNUEInLoop_20261103_FinalPool24`，读回相机位置/旋转/FOV通过。
- 灰图协调器3094606独立于SSH，run=`gray_capture_20261103_012838_UTC`；首次driver3094662已实际OOM结束，唯一恢复driver3105383在首视角4645等待GPU准入（2026-11-03T01:59Z核实）。请重新核实实际handle，不凭这些旧PID重启。source freeze SHA `1bd0b40b3850529b7c968f8bcc5d04552514517200d6920ad004ac91bd099167`，只准入24灰图，不等于64步执行已准入。
- 最新核实没有可用19000MiB显存余量GPU、灰图0、攻击更新0、新PRN/检测器调用0；实际引擎启动1、OOM1、已预约技术恢复1/32。首故障自有UE峰值9021MiB、外部新增15104MiB、最低空闲1MiB，证据evidence/gray_4645_attempt0_OOM.json。不要以GPU利用率为目的启动无效负载或动他人进程。

## 已有模块及不可混用的来源

- `code/lowdim.py`：θ(1,3,16,16)，I+bilinearθ，RGB8 STE；direction=normalize(.75normalize(PRN梯度)+.25Rademacher)，ε=2/255；实际更新符号只用两视角真实UE正/负`max_all_candidate`均值差，η余弦8/255→2/255。UE查询损失不是旧L0，勿误传L0（feedback函数要求[0,1]）。
- `code/a78_prior.py`：冻结a78、不导入共享模块/UE残差；旧8优化/8开发复用shared_corrector/input_cache_20261102_023042_UTC。scene完整1920×1080图严格保留编辑区外参考字节。loss为IoP>.6的80类最大原始概率；chain读实际Oodle entry，梯度用resident avgpool/RGB8 STE。尚未执行GPU前向/梯度准入。
- `code/official_metrics.py`：Evaluator类与旧shared_official_metrics的AST相同；只改新角色访问gate。最终池检测须selected_texture_freeze里updates_completed=64、method_frozen、technical_QA_freeze_sha256正确，且sid属于最终valid_ids。
- `code/native_plan.py`：group支持pool_gray、optimization、development_baseline、development_checkpoint、development_confirmation、final_texture。优化condition=`Q0001P/M`，开发`C0016`等，确认F repeat2。pool_gray用gray_capture_source_freeze；其他group要求execution_source_freeze。final/确认要求selected_texture_freeze字段updates_completed=64、method_frozen及唯一F。final要求final_technical_QA_freeze.actual_visual_review_complete及valid_ids、final_attack_results_read=0（创建时状态，之后不改冻结文件）。
- `code/native_budget.py`：全阶段单写者journal=data/native_budget_ledger.json。相同逻辑目标(group/sid/condition/repeat)不能重新正常请求；只有首次明确OOM技术失败可同PNG恢复一次，恢复总数32，正常逻辑最多448，原始PNG最多480，准备/实际启动/所有PNG/合同有效/缺失分开统计。`run_gray_capture.py`已持data/phase_controller.lock；未来主控制器须在灰图结束后取得该锁，不能并发写journal。
- 私有native_adapter五文件中四与旧源逐字节相同，replay仅新两MI精确白名单常量；原旧适配器未改。生产profile、材质槽、相机、UV均未改。
- `code/codec_editor.py`是旧ue_codec_online_editor独立副本，唯一等待窗口600→86400秒及消息改动，压缩设置不改。原生4查询+开发检查正常可超过旧10分钟超时，不能直接沿用旧服务。额外最多68个逻辑编码请求（64预更新+4导出），680mip记录；缓存命中/唯一编码另列，不计CityStreets原生图。尚未启动该服务。
- BF/I已有实际链可复用，来自shared_corrector/selected_texture_freeze：I entry在ue_generalization/run_20261101_072013_UTC/block_2/codec_entry_000640.json，BF entry在full_budget/run_20261031_022654_UTC/optimize/codec_entry_000000.json；须核PNG/response/10mip SHA。每实际预更新64次与4导出仍按68固定请求，不因复用基线漏发一请求让服务挂等。

## 尚须完成（按真实进度推进）

1. 完成灰图真实采集，并构建24池新相机几何/灰/深度缓存及实际全帧、目标ROI、几何/编辑/前景叠加QA。复用现有DifferentiableRenderer、scale100/repeat和frozen_context算法；新相机IoU<.9或重要遮挡等技术无效逐个隔离，不像旧原16那样让一个无效中止整池。没有灰图的候选单列输入未完成。不能只凭IoU自动判全部有效，不把深度阈值诊断当真值。不得修Mask/相机。按冻结池顺序选前16有效，不足保留较小集。
2. 待写完整codec启动管理、同PNG代理导出、64步主控制器、四检查点联合排名/唯一确认及最终评价/报告/审计。需记录θ、生成器状态、固定方向、正负PNG、每张原生receipt及真实损失差，必要查询缺失不能用PRN分数填充。GPU先重新检查，优先空闲；选定卡保留必要模型，native_plan支持request.physical_gpu固定卡（其他卡排除）；运行中不因新外部PID主动退让。
3. 在首次更新前完成实际I编码前向/梯度与同PNG正式输入数值合同；这不是再开小剂量UE门槛实验，不新增UE攻击试探、不按效果搜索权重/幅度。随后冻结完整execution_source_freeze/admission，不将目前gray-only准入当全流程已实现。
4. 完整64步及4开发检查点照冻结schedule执行，分数波动不审批/改算法。唯一F字段需总updates_completed=64（选中PNG本身可以来自16/32/48/64），并绑定最终技术QA SHA；确认失败仍原F测试、不补选。最终BF/I/F同PNG的a78与UE各两轮（proxy确定性一次）分别报告BF→F、I→F和共同双域成功/资格分母、初始漏检/缺失及50%工程指标。
5. 结束固定预算，全部旧失败/新技术失败保留，实际图/来源/成本/指标/要求逐项核验、本机交付和最终报告完整后才完成目标；无效/缺失不填零，不根据结果扩池或追加预算。

## 运行入口和保留事项

`ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"`已优先新阶段、核实际PID；本机只输出cached snapshot，不声称实时。root PROJECT_HANDOFF首段已更新新活动目标，旧完成记录保持在下方。之前root project/handoff字节在本阶段evidence/previous_operational_snapshots，旧共享校正器模型/报告/封包/完成元数据均不改写。

灰图冻结源（native_plan/native_budget/run_gray/check脚本/适配器/PROTOCOL等）已被在运行计划绑定，不要直接改这些文件导致当前队列身份失效。新功能优先写独立模块；若发现实质错误，先核实际引擎/计划状态、保留原版本与失败，再作明确技术修复，不能悄改算法或重复成功图。
