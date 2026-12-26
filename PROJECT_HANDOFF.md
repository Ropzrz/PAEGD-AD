# 项目接续入口（2026-11-11）

**UE可见表面梯度阶段已结项，独立双域指标未达标。** 完成960步固定优化，唯一纹理为第320步的 [F.png](experiments/ue_surface_gradient_20261105/selected_F/F.png)。16个独立视角的48张PRN和96张双轮UE均通过技术验收。BF→F双域车辆抑制2/15、区域清除1/15，相对I两项净增益均为0。累计204张新原生图、210/300次计费尝试。按协议结束本轮，不自动扩大预算或开启跨场景。见[最终报告](experiments/ue_surface_gradient_20261105/docs/T02_EVALUATION.md)。以下各阶段运行期快照保留备查。

**当前阶段为UE可见表面梯度。** 960步固定优化、两个检查点各16张刷新锚点和三个检查点各8张开发图均已完成。按冻结的并列最早规则，唯一F为C0320，SHA256 d6c31f9b10cb5918aa8f0bd56d261617c9f094bc972496bbb9938d465176d0ba。复核了960条更新、PNG、Oodle响应与9600个mip条目。独立技术队列固定24张中性灰，先完成实际技术质检才能冻结最终16，再串行生成48张代理图和96张两轮UE图。24张技术灰图已采齐并完成目视质检。2410和4108因前景遮挡未通过，22个通过视角覆盖15/16个方位与距离单元。原协议已写入技术停止，独立攻击未开启。已批准T01单次补采2693，但几何IoU 0.292低于0.90，补采启动前即按技术门槛停止。未开启独立评价，原停止记录保留。后续已授权T02按原排序先几何预检再补齐缺失单元，详见执行记录。见[T01提案](experiments/ue_surface_gradient_20261105/final_pool_QA/T01_SINGLE_CELL_PROPOSAL.md)。实时状态见 `python3 project.py status`，细节见[协议](experiments/ue_surface_gradient_20261105/docs/PROTOCOL.md)和[执行记录](experiments/ue_surface_gradient_20261105/docs/EXECUTION_RECORD.md)。
## 上一阶段固定64步结项

**本轮固定预算实验及最终独立16视角评价已完成，两项50%工程指标均未达标。** BF→F对应双域车辆3/15、区域0/15。I→F仅UE在4239有新增成功，双域车辆0/11、区域0/12。唯一F为CP16。完成64步、256个查询、448张原生图及其中96张最终UE图。正式检测复核、全部图像实际质检和本机交付哈希均已完成。本路线按固定预算结束。详见[最终报告](docs/results/PRN_UE_LOOP_FIXED64_FINAL_REPORT_20261105.md)和[交付清单](experiments/prn_ue_loop_20261103/delivery_F01/DELIVERY_SHA256.json)。

运行状态命令：`ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"`。机器的运行状态保留计算进程原始终态，结项字段来自独立交付验收记录。

以下为运行期历史快照。其等待状态和待办均对应当时的进度，终态以本页开头和结项报告为准。

## 当前任务与停止点

**用户已明确批准R01单次修订；F01协调器939682已脱离SSH启动，当前等待GPU准入。** 4566/Q0062M正常尝试及原唯一恢复均OOM、无PNG；旧硬停止完整保留。R01仅允许该原PNG一次额外恢复，失败即停，计入全局32恢复/480图，其余目标仍最多恢复一次。61步、第62步方向/PNG/RNG及65次原编码响应保留；原324图实际QA和61步复算完成。提案、批准、源码及检查证据见[R01目录](experiments/prn_ue_loop_20261103/runtime_recovery_exception_R01_20261104/R01_SINGLE_EXTRA_RECOVERY_PROPOSAL.md)。原R01协调器577056于GPU2数值检查通过后，连接编码服务时因未定义proc()退出，未消耗额外恢复。原代码/日志/冻结完整保留。F01独立目录runtime_R01_codec_fix_F01_20261105仅修复连接身份检查及路径，冻结ecc0601e…；原服务实际连接检查通过（next_id=65），账本338行未变。F01须重新完成同进程GPU数值检查，不能借用已退出进程的通过记录。

目标仍active且未完成：同一次PRN先验引导的64步真实UE在环共享纹理优化。当前完成 **61/64步、324张原生图**，状态`waiting_for_R01_idle_GPU_20000MiB_60s`；R01额外恢复尚未消耗。以实际进程和实时状态为准，不把此快照当实时值。

服务器根目录`/data/zhurunze/TACO_Reproduction`，阶段`experiments/prn_ue_loop_20261103`，原run=`run_20261103_052123_UTC`。61步/244查询的独立CPU复算误差0；实际图像QA已覆盖至完整61步，后续新图仍须实际查看。三开发CP16/32/48已完成，CP64、唯一F及最终测试尚未开启。

```powershell
ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"
```

## 后台、GPU及硬件接续

GPU1旧协调器419451已按协议硬停止退出；不得恢复它。R01F01协调器939682、PPID=1、SID=577056，日志为runtime_R01_codec_fix_F01_20261105/worker.log，来源为launch.json及stage_launch.json；独立于SSH和本机关机。现有等待器会自行检查四卡并续接，无需重复启动。采集子PID会变化，不能因观测超时、日志截断或子进程正常退出而重启。

原协调器3195696 **SIGSTOP保留原GPU0状态/模型/显存，不得SIGCONT造成双写**。原Oodle服务3316300继续在GPU0，沿用原请求序列总68；新GPU1只做已获授权的硬件路由/状态接续，原冻结算法和2110绑定未修改。原未启动请求293目录及旧账本封存，未增加逻辑查询/恢复次数。

硬件修订来源：[协议](experiments/prn_ue_loop_20261103/runtime_GPU1_continuation_20261104/PROTOCOL.md)、`source_freeze.json`（14de242c…）、`adoption.json`及`adoption_audit.json`。GPU1额外2次诊断梯度/2张代理PNG及CPU检测成本须披露（非新攻击方向/更新/UE图）；step51原PRN标量未落盘记null，原梯度/方向/PNG/RNG原样复用。完整说明见同目录NUMERICAL_ADMISSION_COST_CLARIFICATION.md。

四卡均获授权；R01初始及此次特殊恢复需≥20000MiB空闲、稳定60秒、无非本项目计算进程；后续普通请求≥20000MiB/20秒。选定后固定实际GPU UUID，运行中外部进程出现仅记录、不主动让卡、不干预他人。当前尚未选卡，状态入口不得显示旧GPU1为当前卡。不得伪造占用或降低画质/门槛。不得操控本机桌面/UE界面。

## 冻结科学合同

- a78冻结，不追加PRN/校正器训练。原BF、唯一I=2d58dc3a…；scale100、repeat UV、材质槽0/3及可编辑区域、原249/61/3和313灰图、UE生产画质及全部历史失败保留。
- 一次768维（3×16×16）、零系数起点、seed20261103，64步每步两视角正负共4真实UE查询。按design_freeze.json的精确顺序/方向/量化/步长更新，不能重算初始化或搜索参数。
- 优化8：1541/0608/1636/4786/4857/4566/4221/4735；开发8：0088/4354/3605/3776/3904/2616/3589/0434。
- 四CP16/32/48/64按冻结双域排名唯一选择F，确认失败不重选。最终16由冻结24池及完整几何/编辑/前景QA在读攻击结果前确定，见final_technical_QA_freeze.json，8方位×近远覆盖；4693技术未准入的灰图和成本保留，不据攻击成败换视角。
- 正式conf=.25/NMS=.45/车辆IoU≥.5/全类区域IoP>.6保持。BF→F整链与I→F本轮分开，PRN、UE双轮与对应双域成功均有明确分母，初始漏检不计新增成功，缺失未知。BF→F对应双域车辆/区域各≥50%为工程目标，不等于论文或跨场景效果。
- 正常原生计划448，绝对PNG上限480；全局技术恢复≤32，除已批准R01的4566/Q0062M可额外一次外，每逻辑目标≤1且仅技术OOM同PNG/相机/profile。当前13恢复、14次技术失败，全部旧失败保留；运行波动不改变算法或预算。

权威来源：[冻结协议](experiments/prn_ue_loop_20261103/docs/PROTOCOL.md)、`design_freeze.json`、`execution_source_freeze.json`（80005732…）、硬件修订源冻结。**不要修改运行中的任何绑定文件。** 新只读analysis工具/运行记录不构成新算法。

## 接下来必须完成

1. R01批准及源码/预算审计准入已完成，等待新GPU准入和同进程数值检查后从原状态继续至64；不得重算第62步方向/PNG。CP64完成后才唯一F/开发确认，再按原名单BF/I/F代理与真实UE两轮，不另开初始化/训练/搜索。
2. 实际查看所有后续原生图和最终48张代理图。native面板用analysis/make_incremental_native_QA.py及record_panel_review.py；最终proxy面板用make_final_proxy_QA.py（F64门槛后），代理实际查看必须单列proxy哈希，不能借用native记录。
3. 终态独立审计：audit_completed_update_prefix.py须确为64；audit_development_checkpoints.py须四CP；audit_codec_cost.py --require-complete须68；新增audit_native_budget_F01.py --require-complete（支持特殊recovery=2，旧工具保留）；audit_actual_native_QA_coverage.py --require-complete；audit_cached_metrics.py --scope final；audit_final_selection_and_access.py；audit_preserved_inputs.py重新核验原数据/模型/源。每个输出用新路径，不覆盖旧失败/快照。
4. export_final_detection_tables.py只在F64/终态/独立最终指标审计后导出全部连续和正式检测/逐视角收益退化/重复波动/初始漏检/保持/缺失，不能仅报总损失或平均改善。
5. 最终报告明确实验完成、优化收益、攻击成功、泛化的区别，并只作一次路线判断；无功能性收益则不自动扩预算。完成来源/成本/交付本机SHA核验及逐要求完成审计后，才可标goal complete。此刻远未完成，禁止按历史阶段完成而结束。

## 证据及历史入口

- [本阶段执行记录](experiments/prn_ue_loop_20261103/docs/EXECUTION_RECORD.md)含全部阻塞、OOM、数值修复和接续来源。
- [本次54/55接续复算](experiments/prn_ue_loop_20261103/evidence/completed_prefix_audit_after_GPU1_step61_20261104.json)、`runtime_GPU1_after_step61_20261104.json`及runtime_QA_*实际查看记录。现有辅助准备检查不等于最终验收已通过。
- [旧完整交接页归档](experiments/prn_ue_loop_20261103/docs/operational_history/PROJECT_HANDOFF_before_compaction_20261104_142502_UTC.md)，SHA256 `02ba01eab5cdb459ec8e71e910c74344c21fbf788ab028cfc70d503eca03a4dd`。全部旧停止记录完整保留，不必重读整个归档才能继续。
- 旧共享校正器阶段已完成且负结果：[旧阶段最终报告](docs/results/SHARED_CORRECTOR_REVISED_EVALUATION_FINAL_REPORT_20261103.md)。不得重做6000训练/2560优化/旧模型转换、UV核验、100轮训练；它不代表本轮64步目标完成。
