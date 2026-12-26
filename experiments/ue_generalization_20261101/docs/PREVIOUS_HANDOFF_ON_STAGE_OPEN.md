# 项目交接入口

更新：2026-11-01。先读本文件及最终报告，无需重读历史聊天。

## 最新完成：UE反馈残差校准与多视角鲁棒完整预算

本阶段已完成960新梯度、964次实际UE/Oodle编码、90张新增真实UE图、26面板实际画面审查和528条缓存正式检测合同独立标量复核。完整审计及独立八项目标审查均通过，无待执行实验。协调器、监督器和关联UE进程均已退出；历史launch/PID不是当前运行任务，不重启、不追加训练或搜索。

- 开发12视角，两轮确认：新增车辆抑制7/8，全类别区域清除8/9；各分母只包含两轮初始均检测到的视角。
- 独立新6：2458、4858、1224、4099、2392、2890；完整代理与真实UE两轮均新增车辆0/5、区域0/5。2890初始已漏检，保留其图像及既有树木遮挡，不计新增成功。零代理成功时保持率不适用。
- 结论：实验完成，UE反馈辅助开发优化有效；独立泛化未获支持。新视角代理本身也无攻击成功，不能全部归因于UE迁移；无同预算无校准对照，不能将全部开发收益归因于残差机制。
- 最终PNG：experiments/ue_calibrated_20261031/frozen/selected.png，SHA256 8c06e28e104b767e28bdb119f6c7624fa5c5654c6c354a97a9f614a3298ef4cf；唯一初始是上阶段960步PNG（2cff53a9…），不是原bf。相对本阶段初始RMS×255=16.2211、最大188，不称不可察觉。

入口：[最终报告](docs/results/UE_CALIBRATED_ROBUST_FULL_BUDGET_FINAL_REPORT_20261031.md)、[阶段说明](experiments/ue_calibrated_20261031/README.md)、[冻结协议](experiments/ue_calibrated_20261031/docs/PROTOCOL.md)、[执行记录](experiments/ue_calibrated_20261031/docs/EXECUTION_RECORD.md)、[八项独立审查](experiments/ue_calibrated_20261031/evidence/all_eight_requirements_review.json)、[目标审计](experiments/ue_calibrated_20261031/evidence/goal_completion_audit.json)。本阶段历史交接进度完整保存在[归档](experiments/ue_calibrated_20261031/docs/HANDOFF_PROGRESS_ARCHIVE_20261101.md)，不代表当前状态。

权威完成状态为阶段completion_status.json、stage_status.json及run_20261031_120829_UTC/final_completion.json。run/status.json保留控制器结束、人工审计前的原始快照，不改写历史。运行 `python project.py status` 会验证最终报告、两份审计及PNG哈希，再输出完成状态；不启动模型或GPU任务。本机交付文件范围及逐文件校验见阶段local_delivery_manifest.json和evidence/local_delivery_review.json；全部原始产物仍保留在服务器原路径。

a78、249/61/3划分、313灰图、比例100、repeat UV、材质槽0/3、生产画质、conf=.25和旧失败均保留。18份冻结科学源未改；四次共享显存争用故障及一次材质路径守卫故障均保持原失败记录，仅恢复缺失图。运行中未因外部进程出现主动退让，不干预他人。独立新6已使用，今后只能称历史测试，不得用于新一轮选参后仍称未见。

## 最新完成目标：完整960步纹理优化与真实UE迁移

已完成唯一960步、240/480/960三检查点、963次实际UE/Oodle编码、全部78张原生图、两轮确认、最终6同PNG代理评价、14张QA实际视觉复核及完整来源/执行/八项目标审计。本轮预算已结束，不追加训练、步数、初始化、权重、相机、视角或阈值搜索。

权威入口：[最终报告](docs/results/FULL_BUDGET_ATTACK_TRANSFER_FINAL_REPORT_20261031.md)、[八项目标审查](experiments/full_budget_20261031/evidence/all_eight_requirements_review.json)、[完整来源审计](experiments/full_budget_20261031/evidence/goal_completion_audit.json)、[独立执行复核](experiments/full_budget_20261031/evidence/execution_integrity_review.json)、[阶段入口](experiments/full_budget_20261031/README.md)。`python project.py status`与completion_status.json均为完成状态，历史失败PID不得重启。

|集合/域|车辆新增抑制|全类别区域新增清除|
|---|---|---|
|优化12：实际编码代理|7/9（77.78%）|8/10（80%）|
|优化12：UE两轮确认|2/10（20%）|1/11（9.09%）|
|最终6：实际编码代理|0/5|0/6|
|最终6：UE两轮确认|0/5|0/5|

代理成功案例的UE对应保持：车辆1/7（仅0938），区域0/8。UE车辆确认0938/3904，区域仅3904；0938仍误分为bed，不算区域清除。3904代理初始已漏检，不算代理成功迁移。2739末图.253989/.248122跨阈值，不算确认区域清除。4161本轮I两次均已漏检，排除UE新增成功分母；其旧参考与本轮native有窗框/树木遮挡差异，代理/原生可见性对应未证实，完整披露且未调相机、换视角或补图。

实验完成；优化12存在有限代理攻击效果及局部真实UE成功，仍有充分优化后的迁移差距，未达到全部代理目标。最终6代理本身无新增成功，不能简单归因UE迁移失败；最终泛化成功未证明。不是18视角全面或统计显著成功。

冻结最终PNG选960步，SHA `2cff53a97adeecf239db1fad985287481a6a90c4636b2d7e977f77ca9337e88e`；相对原始RMS×255=31.581、最大234，明显变化，不称不可感知。原bf初始化、a78、scale100/repeat/槽0与3、正式conf.25合同不变。实际编码数值前向，resident-base avgpool STE为近似，非真实UE导数。原249/61/3、313灰图、36,120保护文件及19历史结论绑定核查通过，旧失败不改写。

run=`/data/zhurunze/TACO_Reproduction/experiments/full_budget_20261031/run_20261031_022654_UTC`。78=72纹理场景+6独立灰图，未并入训练。一次缺依赖与四次运行中同卡外部增长OOM完整保留；失败集合只分别接受gray1/重复17/tail4/last15成功11成员，原集合仍failed。最终resume_last4.py仅续最后4缺失，last4_completed.json证实74复用+4新图，无优化/重选。实际GPU先1后3按逐次准入，不主动让卡、不干预他人；全部自有任务已正常退出，308159/317866等仅历史PID。

完整日志、78原生PNG、codec mip二进制和优化器权重留服务器权威run；本机已镜像1,166份交付文件并逐SHA核对，含14最终QA面板、全部正式指标、编码清单、源码、PNG及审计。交付证明local_delivery_manifest.json和evidence/local_delivery_review.json。阶段完整过程见[执行记录](experiments/full_budget_20261031/docs/EXECUTION_RECORD.md)，后验审计适配源历史在verification/history，17科学冻结源未改。

## 最新完成目标：中远单视角固定预算对照

已完成缓存可行域核查、两个固定4步候选、全部18张真实UE及三次重复、画面复核和完整来源/预算/旧资源/六项目标审计。[最终报告](docs/results/SINGLE_VIEW_PAIR_FINAL_REPORT_20261030.md)、[完成审计](experiments/single_view_20261030/evidence/goal_completion_audit.json)、[全重复图](experiments/single_view_20261030/evidence/single_pair_repeats.png)、[阶段入口](experiments/single_view_20261030/README.md)。实验完成；两个目标均未达到预声明可靠收益，正式车辆和全类区域检测仍存在，攻击成功未证明，泛化未检验。按冻结分流结束当前局部更新分配系列，不补采或扩大攻击强度。

2128：V/S相对I保守收益.027320，相对J .009709，门槛.03；对J比较仍被.01波动余量覆盖，结论证据不足，不追加重复。1636：对应收益.026157/.024838，重复稳定但均未达到.03，当前固定局部预算未获支持，不能据此断言不可攻击。两张不同的单视角纹理不合称共享攻击成功，未检验近景保持。原总loss仅辅助，全部观测均列出；连续代理、量化残差及实际编码PNG响应分开报告，不唯一归因物理根因。

S2128/S1636分别从C3一次4步，各4次目标梯度，共8新梯度；J严格复用上一阶段2d7b47…PNG及其原12次视角梯度，不是等总计算量对照。原bf全局参考、边界、采样、冻结a78、锚图U0及检测合同不变。S2128 SHA=ed38689ca417f458ccf87227f9699fa58b29591e7a2b0096c63295c39bfef6dc；S1636 SHA=6aee3dde957a3187d0054830bae7f70240ac12edf51a64f4b09b9b3369f5f5de。块RMS×255=.444/.867、最大3/4，全局最大8，未补剂量。

服务器run=`/data/zhurunze/TACO_Reproduction/experiments/single_view_20261030/run_20261030_152339_UTC`。全部18图按三轮I/J/S→J/S/I→S/I/J及交错视角采齐，无重试/加图；2次新实际编码。8项合同测试通过，原36,120文件身份及关键SHA复核通过，旧失败结论不改写。协调器PID3770205仅作历史来源，已结束，不重启。`python project.py status`及阶段completion_status.json为入口，无待运行实验。最终6继续封存；不自动训练PRN、60步、扩幅、搜索均衡权重或增加正则。

## 最新完成目标：D组合跨视角更新分配

本阶段已完成D实际梯度诊断、唯一有界尺度均衡J/N对照、全部27张UE及三次重复、全视角主指标/来源/边界/旧资源审计。**实验完成；该均衡规则未获支持；新增车辆抑制/区域清除0/3，攻击成功未证明；泛化未检验。** 不进入攻击强度实验，不扩步、扩幅、搜索其他权重或切换单视角分支，最终6封存。旧2128 loss重复失败不改写。

权威入口：[最终报告](docs/results/VIEW_ALLOCATION_FINAL_REPORT_20261030.md)、[六项目标完成审计](experiments/view_allocation_20261030/evidence/goal_completion_audit.json)、[全重复主指标图](experiments/view_allocation_20261030/evidence/confidence_repeats.png)、[阶段说明](experiments/view_allocation_20261030/README.md)、[D实际梯度诊断](experiments/view_allocation_20261030/docs/D_GRADIENT_DIAGNOSTIC_RESULT.md)、[分支决策及分析修订](experiments/view_allocation_20261030/docs/BRANCH_DECISION.md)、[UE冻结协议](experiments/view_allocation_20261030/docs/UE_PROTOCOL.md)。

已完成D组合的6个有效梯度、24探针-视角诊断；起点/旧D近景联合投影87.49%/94.91%，并非原loss的99%；方向近乎正交，中远独立量化方向有效，投影保留约99%以上。原诊断内部“起点范数比≥3”未触发（2.744），但末D为4.413；已公开记录在新UE前依据两个状态连续证据修订，选择唯一有界尺度均衡分支，不执行单视角UE分支。首个技术算子结合顺序错误的6梯度/12探针保留，不参与选择；修正及身份断言见TECHNICAL_CORRECTION.md。

服务器run=`/data/zhurunze/TACO_Reproduction/experiments/view_allocation_20261030/run_20261030_133110_UTC`，历史独立协调器PID3631614已结束。J原D等权，N按每步梯度RMS中位数缩放、下限1e-6、放大≤8、衰减≤64；各4步/12视角梯度，共24；N实际最大放大6.48，三视角联合投影各约1/3。两PNG在任何新UE前冻结；共同初始化仍C3、全局参考bf不重置。11项机制/验收单测通过。

完整27图按三轮I→J→N、每纹理3365→2128→1636固定次序完成，无采集重试；两个新实际编码请求。U0仍复用原锚图，新I只估当前波动，不重选候选。中景N相对I/J的V/S保守下降仅.023615/.004714，远景.010948/.009122，均未达到事前实质门槛.03。近景J/N主指标重复极差.045681/.024348>e=.01，且N最坏重复相对J退化.026528>.01；不能用近景均值改善覆盖失败。正式车辆/全类检测仍存在，近景N还出现额外区域框，全部列出。

本轮L0在新UE前明确为辅助，所有重复及波动单列，不追认旧协议通过。当前4步有界规则未获支持；不能唯一归因为权重，也未执行单视角UE方向，因此不宣称真实单视角方向无效。两组实际块RMS×255=.450/.675，最大4、全局最大8不变，未按结果补剂量。

`experiments/view_allocation_20261030/completion_status.json`和`python project.py status`为完成入口。所有采集/整理/协调器均结束，无待运行实验，旧PID只作来源，不重启。更新算术重放到相同PNG、原编辑区外像素身份、27图/2编码/36,120原保护文件及六项目标审计均通过。元数据审核曾遇NPY内存布局导致约1e-15归约舍入，失败源及差异记录保留；修正仅用于元数据浮点比较，不改科学阈值/数据/决策。初稿报告及新增具体结论的修订哈希亦保留。

## 最新完成阶段：存活检测目标 × 真实UE图像锚定四组实验

本阶段已完成缓存诊断、四组固定预算真实UE对照、预声明A+D确认、全24图画质与来源核验及六项目标完成审计。**实验完成；观察到实质强置信度下降，但完整重复稳定性门槛失败，可靠优化未验收；攻击成功未证明；泛化未检验。** 按冻结停止分支结束，不自动扩大预算、不换组补确认，最终6封存。

入口：[本阶段最终报告](docs/results/SURVIVAL_ANCHOR_FACTORIAL_FINAL_REPORT_20261030.md)、[六项目标完成审计](experiments/survival_anchor_20261030/evidence/goal_completion_audit.json)、[缓存诊断](experiments/survival_anchor_20261030/docs/CACHE_DIAG_RESULT.md)、[冻结协议](experiments/survival_anchor_20261030/docs/FACTORIAL_PROTOCOL.md)。不重启任何旧run。

缓存42图损失分配与三个末纹理梯度已完成，无新UE/PRN训练/最终6读取。弱候选主导下降假设不成立：约10个强重叠候选承载主要loss，最大存活置信度只小降。近景在初始/末状态贡献约99.11%/99.19%联合梯度投影，视角间近乎正交，不是强冲突主导；不加入均衡或其他正则。

四组A原P/原loss，B原P+存活项，C真实UE锚定+原loss，D组合。共同起点固定旧末接受C3（SHA230469...），全局约束仍相对原bf PNG，不放宽幅度。每组4步/12次视角前后向；S0固定完整代理起点IoP>.6网格、全80类smooth-max NLL存活项权重10、安全p=.20，不改正式阈值。协议/代码/集合/初始化已在新UE图前冻结于服务器`experiments/survival_anchor_20261030/frozen/`，6项方法单测通过。

首次相对A的平均最强车辆／全类置信度下降：B单独存活项0.003823；C单独锚定0.031782（未确认）；D组合0.179548，确认0.174755，主要来自近景。D近景最强概率首次/确认约.426/.435，仍有truck检测，首次还多出.251的truck区域框；新增车辆抑制及全类清除均0/3。不能把置信度下降等同攻击成功。

唯一完整门槛失败项：D的2128同PNG原loss从21.218847变为20.397701，绝对重复差0.821146>eL=0.341314。虽朝改善方向变化，仍按事前对称重复限制判失败，不因其他均值或视角通过而豁免。所有强置信度重复、收益及退化限制通过，但不足以覆盖该失败。不另确认C、不重标波动或追采。

权威run=`/data/zhurunze/TACO_Reproduction/experiments/survival_anchor_20261030/run_20261030_121534_UTC`，基线`baseline_20261030_120247_UTC`。共6基线/重复+12候选+6确认=24 UE图、4真实新编码请求；四组各4步/12视角梯度（总48），共同初始化与边界未变。C/D起点浮点与RGB8身份、最终非编辑区域身份检查均通过，a78 state未变。四张PNG在任何候选UE图前同时冻结；确认对象/PNG在确认图前冻结。服务器完成状态`experiments/survival_anchor_20261030/completion_status.json`和`python project.py status`为入口。全部采集、整理和协调器已结束，无待运行实验；历史PID3501964/3504620/3521798仅用于溯源，禁止据此重启。36,120个原保护文件身份及关键原模型/划分/313灰图SHA复核通过，旧失败结论未改写。

## 已完成的上一阶段：UE反馈辅助纹理优化

已完成缓存诊断、固定预算优化与对照、全部24张UE图及末图重复确认，按预声明停止分支结束。**实验完成；按开发均值/退化/重复规则，loss优化有效；攻击成功未证明；跨视角泛化未验证。**

- 确认真实平均loss下降1.530856（6.041%），超过固定E=.771725；近3365下降4.075683，中2128下降.526741，远1636上升.009854但在退化限额内，收益主要由近景贡献。
- 新增车辆类别抑制0/3、新增全类区域清除0/3；仅代理控制单次末图也是0/3，平均loss下降6.813%，本次未证明反馈方法比控制有明确优势。
- 两方法各16梯度步/48次视角前后向，4点决定为接受/拒绝/接受/拒绝；最后接受第3候选，在控制/确认前冻结，不按结果重选。UE联合24图，反馈单独计21、控制6、共享初始3；新真实编码8请求，初始编码复用。额外一次前置namespace启动错误0图保留，未改变科学阈值/图预算。
- 未达到最终6开启条件，1377/4010/0437/4904/3043/4161保持封存，最终图0张。未新增PRN训练、剂量搜索、相机或攻击步数；旧失败结论不改写。

[本阶段最终报告](docs/results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md)、[逐项目标完成审计](experiments/ue_feedback_20261030/evidence/goal_completion_audit.json)、[冻结协议](experiments/ue_feedback_20261030/docs/UE_FEEDBACK_PROTOCOL.md)和[文档索引](docs/INDEX.md)为当前入口。服务器run：`/data/zhurunze/TACO_Reproduction/experiments/ue_feedback_20261030/run_20261030_080549_UTC`。`completion_status.json`和`project.py status`可查结论；全部原采集/协调器均结束，没有本阶段待运行任务。旧PID/pending/进度文字仅为历史，不得据此重启。

第三候选PNG SHA256=`230469dada0fea1b92ecf3a9867c3561b5afb2bbd7fda0484ba5dae391b95dbe`；本地可查看[冻结末PNG](experiments/ue_feedback_20261030/evidence/final_textures/ue_feedback_selected.png)，它未达到攻击成功，不能标作已验证对抗纹理。

缓存诊断40条旧CPU损失精确复现，完成28份候选分解与16张固定互换。2128主要是保留候选的车辆分数反向，支持初始外观影响检测器局部敏感性的解释，不能唯一归因为PRN。诊断已收束，不扩大图像一致性排查。原36,120个输入/模型/几何文件（70.89GB）身份及元数据保持，7项关键旧基线SHA已保留。

## 上一阶段结论（原失败保留）

采样响应阶段已按预声明的失败条件结束，**实验流程完成，响应修复未获接受，攻击迁移未验证**。

- a78 PRN冻结；比例100、repeat UV、可编辑材质槽0/3、原几何和UE生产画质保持。
- 实际发现中远景纹理最高驻留mip与代理mip0存在差异；单因素驻留mip匹配改善了图像响应。
- 用户批准的一次1/255分阶段补充已完成：开发0007通过，再完成独立3365／2128／1636验证。
- 19张新MRQ图（3诊断＋16响应／重复）、40场景同CPU检测、128响应指标、完整视觉与来源核验均已完成。
- 独立六项图像门槛通过，联合门槛5/6；2128下降方向失败：代理lossΔ−0.331839，UE观测Δ+0.194536，未达到超过重复余量0.332457的下降。
- 不启动60步攻击、不追加训练／剂量／相机。最终6（1377、4010、0437、4904、3043、4161）未打开。

[最终报告](docs/results/SAMPLING_RESPONSE_STAGE_FINAL_REPORT_20261030.md)及[文档索引](docs/INDEX.md)为当前入口。下一项仍缺的证据是2128损失方向偏差的因果分解；逐片元隐式mip、各向异性与时间重建未直接测量，不能认定主要由PRN引入。下一轮须另立目标和固定协议，不从历史脚本自动续跑。

## 本机目录已整理

本机已整理 `E:\TACO_Reproduction`；随后服务器也按相同分类整理，详见[服务器整理记录](docs/SERVER_CLEANUP_20261030.md)。原始数据、模型和封存证据内容保留，部分服务器实验路径已迁移。

| 位置 | 用途 |
|---|---|
| `code/` | 保留的模块、训练／渲染入口与手动对比脚本 |
| `docs/` | 当前及前序最终报告、协议和论文 |
| `experiments/sampling_response_20261030/` | 本轮隔离代码、3份核心说明和本地证据 |
| `archive/legacy_source_20261030.zip` | 整理前源码、旧说明、完整旧交接及失败版本原文 |
| `archive/legacy_evidence_20261030.zip` | 前序实验结果原文与原图 |
| `archive/cleanup_20261030/` | 原路径→新位置、SHA256清单、操作与验证记录 |

两份归档经逐文件SHA256核验后才清理原散落文件，历史负结果没有丢弃。旧文档的路径属于当时现场；用 `python project.py locate <原文件名或路径>` 查询，用 `show` 阅读历史文本。完整说明见 [README](README.md)和[整理记录](docs/PROJECT_CLEANUP_20261030.md)。

本地原目录 `MovieRenders/`、`images/`、`Truck/`、`material_alignment/`、`ue_transfer/`、`prn_region_adapt/`、`prn_weights_paperloss100_tmux/` 及 `yolov8x.pt` 保留。新入口为 `python project.py list`、`status`、`doctor`、`run <脚本> -- <参数>`；不自动运行实验。

## 服务器权威现场

- SSH：`ssh taco-train`；项目ROOT：`/data/zhurunze/TACO_Reproduction`。
- Python：`/data/zhurunze/miniforge3-taco/envs/taco/bin/python`。
- UE：`/data/zhurunze/ue-gray-migration/UE_5.5.4_e20acd77e6ca`，5.5.4。
- 当前a78权重：ROOT下 `experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt`，SHA256 `a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea`；不声称本地已有该权重。
- 上一采样响应阶段原生结果：ROOT下 `experiments/sampling_response_20261030/evidence/supplement_stage2/20261030_051454_UTC/native/`。
- 封存 `supplement_response_final_review.json`：SHA256 `22fc959d8d92d8fc3727ee6a67a3787dfa792065af05f229aa096e52b4f9d831`。
- 上一采样响应阶段完整审查：ROOT下 `experiments/legacy_runs/sampling_response_goal_audit/20261030_061417_UTC/review.json`，SHA256 `acf8fc347cf6dd56cf9963fe776421502200bce4ebbd042a3f16b0d8e7c1ebc1`。
- 旧采样响应、旧UE反馈与本页开头survival_anchor阶段均已结束，没有待运行实验。历史日志中的旧PID不代表当前任务，禁止据此重启。

## 后续执行边界

使用GPU前重新核实占用，0–3均获授权，优先空闲卡；启动后不因其他进程出现而主动退让，不干预他人、不制造占位负载。长任务需独立于SSH和本机关机。不要操控本机桌面或UE界面。

原249训练／61验证／3监测划分、313灰图、模型、纹理、失败结果须保留来源。不要重复模型转换、UV核验或100轮训练。即使未来响应通过，60步启动前也必须另冻结与已验证有限范围协调的更新、检查与停止规则；方法和最终PNG冻结后才可打开最终6。
