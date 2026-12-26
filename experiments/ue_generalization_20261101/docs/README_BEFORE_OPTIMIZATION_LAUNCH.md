# 广覆盖共享纹理泛化实验（active）

[冻结协议](docs/PROTOCOL.md)、config.json、split_freeze.json、transform_schedule.json、protocol_freeze.json及[执行记录](docs/EXECUTION_RECORD.md)为入口。唯一初始化是上阶段C960（8c06e28e…），a78与正式检测/画质不变。

32训练/8验证/16新测试按几何及原Mask一次冻结；数据虽有10个position_index，5000轨道中心实际一致，只声称同场景跨相机。训练/验证灰输入复用313原数据，混合平台来源保留；测试16未读取RGB。

一次2560更新，4×640，2564实际UE编码；新原生372上限：训练新增20 bf一次+I两次60、验证bf/I各两次32、训练4×32刷新128、验证4×8检查32、唯一验证确认8、测试灰16、测试bf/I/F各两轮96。训练保留原12，训练与验证严格分离；8变换每训练相机各10次，latest2训练残差最差条件，不进行机制筛选。

## 当前运行与未完成项

baseline_launch.json是92基线采集的脱离SSH入口，现有run为baselines_20261101_043500_UTC；原生子目录status.json逐张记录真实结果。GPU选择每次重新准入，运行中不主动退让。预检跟随队列preflight_queue_launch.json只在该采集正常结束后执行32几何/96还原/256S0，不自动开始训练。real PID/command必须实时核实，不能按文件名判断活跃或重启。

完整run_stage、验证/独立完整代理、唯一确认、灰图门禁、bf/I/F分域/分组统计和全源冻结入口已写好并通过静态/合成合同检查，尚未实际运行优化。仍未完成：92新+36复用基线全量实际QA、32+8几何/96还原/256S0真实预检、第一梯度前全源冻结、2560更新及160训练/验证检查、唯一选择/确认、独立16真实UE与代理及最终审计。新代码仍需在第一梯度前核验冻结；不得读新结果后改权重、候选、分组、阈值或预算。

后台QA整理队列baseline_QA_queue_launch.json等待预检成功后核验128源并生成28规范面板，不自动写视觉通过。详见执行记录、expected_native_schedule.json及evidence/coverage的几何覆盖图。

首张1541_BF_train_r1已实际查看，evidence/first_native_actual_visual_review.json仅证明首张，不代替全部92QA。CPU contract_tests五项通过，验证角色/预算/各相机变换访问次数、图像Mask与目标框一致、有限合成梯度及合成锚点还原，不冒称真实攻击有效。

根目录 `python project.py status` 不启动实验；本机是快照，服务器实时命令：

```powershell
ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"
```

工程目标是独立可检样本车辆抑制与全类区域清除分别>=50%，各>=12合格初始，成功各覆盖>=4方向箱及2距离组。初始漏检不计新增，测试无校准/选参，达预算结束。旧结果在上一阶段最终报告与本阶段docs/PREVIOUS_HANDOFF_ON_STAGE_OPEN.md，旧失败不改。
