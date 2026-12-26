
## 训练入口实现前的交接进度快照
# 当前活动目标：跨视角共享残差校正器（2026-11-02）

新阶段入口：[shared_corrector_20261102](experiments/shared_corrector_20261102/README.md)。旧广覆盖实验已结束，新目标不复跑旧实验。先盘点已有真实UE多纹理配对，严格以原249训练角色拟合，61验证及3监测不拟合；纹理开发角色与新模型角色分别记录。原已公开16视角仅历史，不再用作新独立测试。

首次只读盘点PID2196372已正常结束（历史PID，不重启），脚本`experiments/shared_corrector_20261102/code/inventory_pairs.py`，输出`data/pair_inventory.json`，日志`data/inventory.log`。盘点及编码/生产配置/绘制原点来源闭合已完成，见data/source_review_and_split.json和docs/SOURCE_CLOSURE_PROGRESS.md：27原训练相机×4拟合纹理共99配对；双重留出14原验证相机×2纹理共28配对。4707参数共享模块及CPU结构检查已通过，但未训练。下一步完成编辑区域/几何及实际画面对照缓存，冻结训练与全成本协议后启动。无新UE图或攻击更新；实际输入缓存已启动，见下一段。不可把来源通过当作全部训练准入。

后续冻结一种小型共享模块、一次初始化与训练预算，跨相机及跨纹理开发验证一次选模，然后一次≤2560步共享攻击；完整新增原生图规划≤200，至少16全新最终相机，所有基线/候选/确认/灰图计入预算。不建立测试或新相机专属UE攻击残差，不覆盖a78，不新增权重/结构/种子搜索。GPU实际计算启动前查占用，运行中不主动让卡；不制造占位负载、不操作桌面。当前GPU1空闲，CPU库存检查不占GPU。

当前实际后台任务：GPU3上的a78/实际BC1输入缓存，PID2200940（已核实实际命令和GPU UUID），输出服务器`experiments/shared_corrector_20261102/input_cache_20261102_023042_UTC/`，日志`data/input_cache.log`。最近实查70个相机×纹理配对、8个QA面板，进程仍活；不是训练或新UE采集。GPU1准入时被占用，GPU3空闲，未干预其他任务。后续必须先核实此PID/状态，不重启副本；完整模型训练/攻击预算仍待冻结。执行记录见`docs/INPUT_CACHE_EXECUTION.md`。
最新核实：41相机/271配对缓存已全部完成，a78不变，仍待其余40个QA面板实际查看。本机data/cache_QA已解包。当前实际后台任务转为原249训练纹理的固定249次UE/Oodle编码：协调器2204132、UE子进程2204599，输出original_codec_20261102_023434_UTC，实查waiting_actual_UE_codec_ready，physical_gpu=1（重新稳定准入后选择，不是沿用GPU3）。日志data/original_codec.log。旧缓存PID2200940已完成不重启。无训练更新或新原生图。详见docs/CACHE_COMPLETE_AND_ORIGINAL_CODEC.md；后续先核实此任务终态，不重复编码。
当前最新进程：249/249原训练纹理编码已完成，不重启2204132/2204599。原数据锚定缓存PID2206158已实际在GPU3运行，输出original_anchor_cache_20261102_023638_UTC，最近12/249；日志data/original_anchor_cache.log。历史多纹理QA累计实际9/41，证据data/actual_QA_prefix9.json，余32未查看。原锚定使用实际编码base mip0作原监督域锚定，不称测得历史原生驻留；细节docs/ORIGINAL_ANCHOR_CACHE_EXECUTION.md。仍无训练更新或新增场景图。
最新质量发现：历史配对已实际查看13/41，证据data/actual_QA_prefix13.json；1162真实树木严重遮挡不在几何编辑mask中，暂技术隔离其校正器拟合/攻击梯度及原数据锚定通路，非按检测成败剔除。统一规则docs/TECHNICAL_QA_POLICY.md已在任何训练/新攻击结果前记录并绑定SHA，不冒称早于所有历史图像查看。后续28面板及原249锚定继续同规则核验，不得把初步27相机99配对直接当最终准入。GPU3原锚定缓存2206158仍活，最新48/249，未训练/未采新图。
最新进展：历史41个多纹理面板全部实际看完，data/actual_QA_complete41.json绑定SHA；隔离1162后拟合候选26相机/95独立配对/4纹理，3个单纹理相机不伪造响应对。已实现corrector_losses.py，固定训练规则docs/CORRECTOR_TRAINING_RULES.md（6000步/单种子/三个损失/四检查点一次选择）；尚未封存执行源、尚未启动训练。独立缓存复核PID2210508，日志data/input_cache_review.log；GPU3原249锚定缓存2206158继续，最近121/249。先核实两个实际进程及终态，不重启副本；后续原锚定QA和训练入口仍须完成。

## 正式单次训练启动前交接快照
# 当前活动目标：跨视角共享残差校正器（2026-11-02）

入口：[阶段说明](experiments/shared_corrector_20261102/README.md)、[训练规则](experiments/shared_corrector_20261102/docs/CORRECTOR_TRAINING_RULES.md)、[实现与待检查](experiments/shared_corrector_20261102/docs/TRAINING_ENTRY_IMPLEMENTATION.md)。目标仍活动，尚未训练共享模块、运行新攻击或采新原生图，不复跑旧实验。

- 历史652观测/435独立配对已盘点；271实际编码缓存、41面板实际查看与来源/张量独立核验均完成。1162因真实树遮挡未被编辑mask表达技术隔离（不按检测效果），源和旧结果保留。最终原锚定质量准入尚未完成，不能直接训练。
- 拟合候选26原训练相机/95独立配对/4纹理；14原验证相机×2留出纹理28配对用于双重留出。3365/2128/1636仅一种有编码来源纹理，不用重复图伪造响应。原61验证/3监测不拟合，原249/61/3划分及313灰图不变。
- 249种原训练纹理实际UE/Oodle编码已完成，original_codec_20261102_023434_UTC；旧2204132/2204599不重启。原锚定缓存GPU3 PID2206158（已核实命令），输出original_anchor_cache_20261102_023638_UTC，已249/249完成且a78不变，PID2206158已结束，不重启；日志data/original_anchor_cache.log。
- CPU QA整理PID2213537已正常完成32张覆盖249相机汇总并退出（历史PID），输出data/original_anchor_QA_package；完成后供实际查看，不自动通过/训练。先核实PID与终态，不因观察超时启动副本。
- 4707参数单一共享模块及结构检查通过；run_shared_training.py已实现、语法检查通过，未做正式初始化/更新。固定6000步，外观＋同相机变化响应＋.25原数据锚定，四检查点一次选模；GPU FP32统一量化640的置信度偏差仅选模诊断，正式CPU FP32/conf=.25合同不变。
- 下一步：原锚定质量审查、最终准入/源码冻结及训练数值核验；随后固定预算训练、冻结模型、唯一≤2560步攻击、至少16新最终相机真实UE验收。起点为上阶段2d58dc3a…PNG，不是8c06e28e…。准确渲染清单render_budget_freeze.json已冻结160新增+24基线复用；16全新测试几何名单new_test_ids_freeze.json已冻结，未打开新RGB/灰/深度；详见docs/FINAL_VIEW_AND_COST_FREEZE.md。原锚定QA已看sheet00/01共16相机，0097信号遮挡需近看，余30张未看。原249/mip独立CPU复核日志data/original_anchor_review.log，先核实实际进程。

不输入相机ID或每相机残差；a78/scale100/repeat/材质0与3/生产配置不改；原数据监督锚定采用实际编码base mip0，不冒称历史原生驻留实测。实际启动先查卡，优先空闲，运行中不因外部PID主动让卡、不干预他人，不造占位负载。长任务脱离SSH，不操控桌面。此前新阶段进度快照见阶段docs/HANDOFF_PROGRESS_ARCHIVE.md。


## 6000训练结束后的旧进度头归档

**当前GPU3正式单次6000步训练已实际运行。** PID2220380，run=`experiments/shared_corrector_20261102/training_20261102_025516_UTC`，日志data/training_worker.log；已核实命令/GPU及4125/6000更新，三损失有限。先读当前run/status.json、updates.jsonl并核实PID，不重启/不另初始化。evaluation_0000基线已齐；前1000步独立CPU复核已通过data/training_checkpoint1000_independent_review.json，Adam1000且模型参数确有更新，PID2224843已结束不重启；1000/2000/4000/6000检查点后一次选择，不能将基线或50步说成选模完成。

- training_source_freeze SHA cec25f15404013ab865fb52055660692e2a902313539bdbe0d09425666575115，所有bindings不得修改。冻结的run_shared_training.py/shared_residual.py/corrector_losses.py及训练规则/质量政策/准入清单等保持原样，运维记录另写。正式模块4707参数、单种子20261102，无相机ID/每相机残差。
- 配对271缓存/41实际QA及原249锚定/32实际QA、249编码链/2490mip已全部复核。1162树遮挡、0708邮箱严重前景遮挡按技术规则隔离（不按检测效果）；0097原图近看不达严重门槛，保留。原249/61/3角色、313灰图/a78/旧失败不变，拟合候选26相机95配对+247原训练锚定；验证14相机与两纹理双重留出，不拟合原61验证/3监测。
- 三项训练目标：外观＋同相机不同纹理变化响应＋.25原数据锚定。3365/2128/1636单纹理只作外观，不用重复图伪造响应。原锚定使用实际编码base mip0作原监督域锚定，不称历史UE驻留实测。选模置信度诊断GPU FP32/统一量化640，正式CPU FP32/conf=.25合同仍不变。
- 几何已冻结全新16，new_test_ids_freeze.json；从未打开新RGB/灰图/深度或检测。方法、选中校正器、选择规则及唯一最终PNG冻结后才可测试；已公开旧16只作历史。
- render_budget_freeze.json准确冻结160新增+24已有基线复用：开发缺失8、四检查点32、唯一确认8、测试灰16、bf/I/F各两轮96。开发8名单在清单内；无新渲染消耗。唯一攻击起点为上阶段2d58dc3a…PNG，不是8c06e28e…。
- attack_design_freeze.json已在模型选择前冻结26相机/2560更新/2560行固定变换、四检查点/唯一选择/确认与工程目标，详见docs/ATTACK_DESIGN_AND_PROXY_IMPLEMENTATION.md。共享代理/实际编码640块优化器/正式CPU评价入口已实现，块优化器仅语法检查；CPU正式入口实际在两张旧图上与旧合同逐字段一致，新测试门禁关闭。640修正提升到全分辨率后再裁剪编辑mask并量化，直接640模型验证不等同部署表现，须最终模型实际梯度/投影核验；新测试接口/codec协调器仍待完成。见docs/DEPLOYMENT_AND_EVALUATION_PROGRESS.md。训练后完整复核/模型封存队列PID2230113已核实实际等待2220380终态，data/training_completion_review_queue_status.json；缺失PID/观察超时不重启训练。见docs/POST_TRAINING_QUEUE_AND_CODEC_PROGRESS.md。选模后单次共享数值/VJP队列2233601已实查等待封存模型，data/shared_gradient_preflight_queue_status.json；旧CPU等待2232996已停止并保留旧源/状态以修正单纹理相机重放假设，不重启它，不影响训练GPU。见docs/SHARED_GRADIENT_PREFLIGHT_QUEUE.md。641实际编码服务及新测试代理门禁接口已补齐，仅语法检查未执行；shared_native_capture.py/prepare_shared_test_assets_editor.py/prepare_shared_test_context.py已实现，仅语法检查未执行；复用既有逐图底层生产采集与合同检查，测试新资产仅最终方法/PNG冻结后准备，灰图上下文先数值核验再实际视觉门禁，任一失败不替换。完整协调器与相机独立读回仍待连通。见docs/NATIVE_AND_TEST_CONTEXT_IMPLEMENTATION.md。后续仍须完整6000训练与一次选模、绑定最终模型并冻结完整攻击执行源、完整攻击及新16真实UE验收、报告审计。不得把训练启动当目标完成。

原缓存2206158、编码2204132/2204599、QA整理2213537均已正常结束，历史PID不重启。GPU运行不因外部PID主动退让、不干预他人、不制造占位负载；长任务脱离SSH/本机关机，不操作桌面。以前的新阶段进度见docs/HANDOFF_PROGRESS_ARCHIVE.md。


## 7张成功与0434 OOM前头部归档

**当前：6000训练完成，唯一选中1000步模型70f666c6…；34缓存实际编码共享前向、208冻结候选及固定区域零梯度/VJP通过。** 训练2220380、复核2230113、数值核验2416869均已完成，不重启。当前完整协调器PID2426075/run=`attack_20261102_070923_UTC`已实际启动（初始0纹理更新/0新UE图）；前run首张回放命名空间守卫在MRQ之前停止，技术修复和原记录见docs/NATIVE_NAMESPACE_RECOVERY_20261102.md，stage_status.json及data/attack_stage_worker.log为当前入口。代码/模型/预算已另行冻结；不得编辑attack_source_freeze绑定文件。首次布尔检查类型错误和首次协调器导入路径错误完整归档，仅技术修复，不新训练/初始化/预算分支。基线实际QA门禁为baseline_native_actual_QA.json，新16实际门禁为test_correspondence_gate.json，必须实际看图后写入，不自动通过。长任务脱离SSH；最终原生验收和审计尚未完成。



## 8基线完整QA前恢复头部归档

**当前：6000训练完成，唯一校正器1000步70f666c6…，34视角共享前向/VJP通过；基线已成功新增7/8，0434因准入后其他PID增长14.5GB导致Vulkan OOM而缺失。** 前7原图/receipts已实际严格核验保留，不重采。当前恢复协调器PID2443145、run=`attack_resume_20261102_072821_UTC`、log=data/attack_resume_modulepath_worker.log，脱离SSH，阶段0/2560更新。只补冻结schedule索引7的0434_I_r2，接续原160成功图总预算；恢复源另封存，原攻击/训练/科学配置不改。先核实同PID及子目录状态，不重启旧2426075/2426739/2438280/2442356。恢复依据见[7张保留与显存争用续接](experiments/shared_corrector_20261102/docs/BASELINE7_PRESERVATION_AND_GPU_CONTENTION_RECOVERY.md)。基线32图实际QA门禁、一次完整攻击、新16独立UE验收和最终审计均仍待完成；新16输入尚未打开。基线门禁baseline_native_actual_QA.json不可自动通过。



## 首640实际更新前头部归档

**当前：6000训练完成，唯一1000步校正器70f666c6…；34缓存共享前向/VJP通过；8/8新增基线及全部32张实际QA完成，门禁baseline_native_actual_QA.json已通过。** 前7图保留，仅补0434（GPU3准入后外部进程增长14.5GB曾导致Vulkan OOM，旧失败完整保留）。当前协调器PID2443145/run=`attack_resume_20261102_072821_UTC`，日志data/attack_resume_modulepath_worker.log；实际0/2560更新，正在等20GB空闲/稳定20秒准入以做26训练＋8开发的BF/I初始代理评价，再接唯一完整攻击。2444161/2444590原生已正常结束，不重启。独立session/断SSH和本机关机仍运行，无需用户手动续接；不降低准入门槛或干预他人。原执行源与恢复源分别封存，不修改绑定文件。最新依据：[基线QA完成及准入](experiments/shared_corrector_20261102/docs/BASELINE_QA_COMPLETE_AND_ATTACK_ADMISSION.md)。后续2560攻击、四固定开发检查点与唯一确认、新16独立真实UE验收/实际QA及最终审计仍未完成；新16输入未打开。



## C640开发原生完成前头部归档

**当前：6000训练/唯一1000步校正器、8新增基线/32实际QA已完成；物理GPU3已完成首640纹理更新与34视角代理，641实际编码链/Adam/68代理图已独立核验，正在采集C640固定8开发UE图。** 同一协调器2443145/run=`attack_resume_20261102_072821_UTC`、日志data/attack_resume_modulepath_worker.log；旧优化worker2462545/编码2457505已结束不重启，当前C640原生监督2468719（逐张UE PID变化，以实时快照为准），CPU四检查点审查队列2467198已通过首640继续等待下一块。主steps已登记640，实时须读子worker进度/analysis/runtime_snapshot.py，不按旧阶段名称或历史PID重启。首100更新与真实100×10mip及唯一I2d58…起点已独立复核。26训练＋8开发BF/I完整初始代理已完成；跨纹理/跨相机/双留出全部视角和247锚定、同PNG8开发32原生部署诊断均已报告，包含全部退化，不重选模型或调权重。最新入口：[首640及验证记录](experiments/shared_corrector_20261102/docs/ATTACK_FIRST640_AND_VALIDATION_PROGRESS.md)。原7图保留只补0434，8基线已全部通过；原冻结源/恢复源均不可改。总目标仍活动，完整2560/四开发检查点原生/唯一确认/新16独立UE/实际QA和最终审计尚未完成；新16输入未打开，160新增成功图上限不变。



## C1280开发完成前头部归档

**当前：6000训练/唯一1000步共享校正器、8基线/32实际QA及C640开发8原生/3面板实际QA均完成；同一次攻击已在GPU3连续接续第二块。** 协调器2443145/run=`attack_resume_20261102_072821_UTC`、log=data/attack_resume_modulepath_worker.log；第二块worker2482439，08:25 UTC实际1280/2560更新，正在完成C1280代理/检查点产物（主状态640只登记完整块），CPU审查2467198已通过首640继续等待后续。第641步前PNG/10级编码与C640字节一致、前Adam文件绑定核实，不是四次重新初始化。累计完整新增原生16。C640单次开发新增车辆/区域均0/3，共享代理均0/2，4项原始分数退化；旧失败和全部视角保留，不调权重/剂量/模型，尚无最终确认/泛化结论。最新入口：[C640实际QA及连续第二块](experiments/shared_corrector_20261102/docs/DEVELOPMENT_C640_QA_AND_CONTINUOUS_BLOCK2.md)。实时用analysis/runtime_snapshot.py核实同PID，不重启历史worker/UE。后续三检查点/完整2560/唯一选择确认/新16独立UE/全部实际QA与审计未完成；新16仍封存。原执行/恢复源不可改，160成功原生上限不变。最终12面板构图门禁、确认3面板及184原生/57面板覆盖审计入口已准备未执行，见docs/FINAL_ACTUAL_QA_GATES_AND_COVERAGE.md。



## C1920检查点完整结束前头部归档

**当前：同一次共享纹理攻击在GPU3连续第三块，08:55 UTC实际1756/2560；C640/C1280均完成8开发原生、3面板实际QA和完整代理/编码/Adam独立审查。** 协调器2443145/run=`attack_resume_20261102_072821_UTC`，日志data/attack_resume_modulepath_worker.log；第三块worker2506211，CPU审查队列2467198继续等待1920。主状态1280只登记完整块，以analysis/runtime_snapshot.py核实实际子步数/PID，不重启历史worker。原生完整新增24。C1280单次开发车辆/区域新增0/3，共享代理0/2，5项原始分数退化，保持负结果及全部视角；不调权重/剂量/初始化、不提前选择F。连续跨块PNG/10mip/前Adam绑定核实，非另初始化。最新：[C1280实际QA与角色审计](experiments/shared_corrector_20261102/docs/DEVELOPMENT_C1280_QA_AND_ROLE_AUDIT.md)。角色旁表652观测已显式分开原PRN/历史纹理/当前校正角色；实际拟合95配对26相机均原train，原247锚定另计，不改冻结数据/选择。新16与历史/313不交叠，仅查ID未开新图。6000校正训练、唯一1000步模型、8基线/32实际QA仍完成。剩余2560预算、后两检查点/唯一确认/新16独立UE/完整QA与审计尚未完成；原执行/恢复源不可改，160成功原生上限不变。



## 完整2560结束前头部归档

**当前：同一次共享纹理攻击1920/2560更新、前三检查点的代理/编码/Adam完整独立审查已通过；GPU3正在采集C1920固定8开发UE图（09:09 UTC已2张）。** 协调器2443145/run=`attack_resume_20261102_072821_UTC`、log=data/attack_resume_modulepath_worker.log；当前原生监督2522468，CPU审查2467198等待2560。旧worker2506211已结束不重启。原生完整组新增24，当前C1920逐张产物另读native子状态，不提前计已合同通过。C640/C1280开发单轮车辆/区域均0/3、共享代理0/2，全部失败保留，不提前选F或调权重。1920 PNG=bec1ccfb…（与旧阶段训练验证留出的c39b5b97…不同，不能只看同名步号）。新16仍封存，剩余2560完整预算/后两候选原生实际QA/唯一确认/独立UE及完整审计待做。project.py status已修正为当前阶段优先；服务器读取实际PID/worker，本机明确为本地快照，旧CLI源码在archive/shared_corrector_status_20261102留存；原冻结实验源未改。最新进展续记于docs/DEVELOPMENT_C1280_QA_AND_ROLE_AUDIT.md。



## 唯一F封存前头部归档

**当前：同一次2560纹理更新和四检查点完整独立审查已全部结束，禁止再优化/重初始化；C640/C1280/C1920各8开发原生及3面板实际QA完成，C2560原生在GPU3进行中。** 同一协调器2443145/run=`attack_resume_20261102_072821_UTC`、日志data/attack_resume_modulepath_worker.log；当前原生监督2546494。旧worker2538092/编码2537150及四块审查2467198已正常结束不重启。独立选择/唯一确认审查2551229已实查等待F冻结与唯一确认，不自动通过QA。四候选PNG已同SHA本机保存，尚未选唯一F。C1920单次UE车辆/区域新增均0/3、共享代理0/2；0434车辆和区域重新检出形成2保护失败，8项原始分数退化，全部保留不换参数。新16仍封存。最新入口：[完整优化结束及原生验收待做](experiments/shared_corrector_20261102/docs/OPTIMIZATION_2560_COMPLETE_NATIVE_EVALUATION_PENDING.md)。09:34成本快照35成功PNG/32整组合同通过＋2技术失败＋1在途启动，不把截图生成当全部验收。仍待C2560/唯一选择确认/16灰实际构图门禁/最终96原生/全部QA及七项审计；目标未完成，160成功图预算不变。python3 project.py status已指向当前实际进程，本机仅快照。

