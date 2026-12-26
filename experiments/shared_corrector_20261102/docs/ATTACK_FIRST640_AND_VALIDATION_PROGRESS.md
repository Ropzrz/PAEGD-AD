# 共享完整攻击首640更新及验证记录

2026-11-02，目标仍活动。权威run为 `attack_resume_20261102_072821_UTC`，协调器2443145，日志data/attack_resume_modulepath_worker.log。6000校正训练、唯一1000步模型、8新增基线与32实际QA均保持完成，不重启或重采。

## 全部开发验证，不只报均值

本次新增缓存报告 `CORRECTOR_ALL_VIEW_VALIDATION_REPORT.md` 和data/selected_corrector_all_view_validation.json，逐相机列出跨纹理23相机/46条件、跨相机14/96、双留出14/28及原训练锚定247全部指标；零模型/检测器调用、零新测试输入、零新UE图，未重新选模。

双留出平均指标改善，但V与S原始检测分数偏差均有5/14相机退化（0434、0938、1532、3776、3904）；变化响应3/14退化（0649、3904、4354）。原锚定179改善、68退化，平均误差增量−.00679781、最差+.04575519。保留全部退化，不能只按图像均值说代理攻击可靠。直接640模块验证的GPU原始分数诊断不替代部署完整图的正式CPU评价。

## 部署同PNG核对

实际完成26训练＋8开发的BF/I初始完整代理评价：136张完整代理PNG及正式CPU FP32/conf=.25结果，PRN和校正器均未更新。新最终16未打开。该完成status在run/training_and_development_initial_proxy/status.json，metrics SHA `942ea53df942f454c4ff46803dfe7e288667a6bfc69a7722f9aaf58d27f402c2`。

只用现有8开发×BF/I＝16条件与各两轮真实UE共32观测，生成 `DEPLOYED_INITIAL_PROXY_NATIVE_DIAGNOSTIC.md`、run/deployed_initial_proxy_diagnostic.json；同一PNG、实际编码、完整1080p量化图及同一正式CPU检测合同比较。编辑区图像MAE .06047998→.03881865，车辆分数绝对偏差 .12347540→.09692171，全类分数绝对偏差 .12125406→.09574663。16条件全部编辑区图像误差降低，但6条件检测偏差退化；原总损失偏差也有6条件退化。逐视角/纹理/原生重复完整保留，不作为改权重、改初始化或再选模型的依据，不等同UE攻击有效。

## 完整攻击的实际运行

重新准入后实际使用物理GPU3，第一块优化worker2462545、实际641请求编码服务2457505。08:00 UTC实际核实第一块已完成640次纹理更新、PRN_updates=corrector_updates=0；随后生成该检查点34视角的a78/共享完整PNG及正式检测结果。协调器steps_completed只在块产物及原生流程接续后更新，可能仍显示0；应以实际子worker进度区分已更新640和检查点全流程完成，不能据旧主状态重启。

run/first100_shared_updates_independent_review.json已实际复核恰好前100条完成更新：逐条冻结相机/变换清单、损失算术、有限非零梯度、100×10真实编码mip文件/响应/PNG来源。首次PNG SHA精确为2d58dc3a8adabdb8161b1d99705cbf979906523e2d7dc3e411ef86b06ca15b04，10级实际Oodle编码与冻结I逐字节一致；无新初始化或每相机UE残差。梯度L2范围 .10702635至69.05426025。此100步审查不替代全部2560执行审计或真实攻击验收。

新增独立CPU队列PID2467198（data/attack_checkpoint_review_queue_status.json），已核实实际等待同一2443145的四检查点终态；按每块640记录、单纹理Adam状态/全局step连续性、PNG与浮点参数量化一致、641真实编码链/6410mip和68完整代理图来源进行一次审查，不调用模型/检测器/UE，不影响选择，不自动重启。若主流程技术停止，保留已审查前缀并停止，不凭旧文件自行续跑。

余下工作仍包括四检查点真实UE对照、唯一选择/确认、完整2560、最终方法/模型/唯一PNG封存后新16灰图构图实际QA和96 BF/I/F原生双轮，以及全部实际QA、结果/成本/来源/七项目标审计。当前无最终攻击或泛化成功结论，160新增原生成功图上限不变。

08:02 UTC后续核实：第一块已完整结束（旧worker2462545/codec2457505结束不重启），CPU队列2467198已独立通过640全部记录/Adam step640、641编码链/6410mip和68代理图来源审查，继续等待下一检查点。checkpoint.json SHA `07775d13051efd8a23fceae1248c96d14e17628272b86b3d1384536833a70a52`，C640 PNG SHA `4522b1a7a6ba6980509b7bf39f88bba594b7413953cec27f360d611746c80807`。当前原生监督2468719、首张0088_C640_r1的UE2468994均实际存活，物理GPU3采集C640固定8开发图；该组未整体完成，所以当前确认新增原生仍8张基线。不得把C640候选称已选最终F或已证明攻击有效。

## 只读状态入口

以下命令核对实际PID/子worker及有界进度，避免主状态保留旧阶段名称时误判等待或重启：

```powershell
ssh taco-train "/data/zhurunze/miniforge3-taco/envs/taco/bin/python /data/zhurunze/TACO_Reproduction/experiments/shared_corrector_20261102/analysis/runtime_snapshot.py"
```

它不启动/恢复任何任务、不开最终输入、不改状态；找不到PID时只报告缺失，仍须检查终态/故障证据。长任务已独立于SSH/本机关机；GPU运行后不因外部PID主动让出、不干预其他任务、不用占位计算制造利用率。
