

## 2026-11-01T15:09:11.656171+00:00：更新前的活动阶段交接快照

原根交接SHA 7d5b2126343f179a9654ae774a18ece321af5628b94c558a5ff151e1f1518706。以下为原活动段，历史进度不代表当前状态。

# 项目交接入口

## 当前目标（active）：广覆盖共享纹理泛化实验

更新：2026-11-01T14:03:32.552318+00:00。先读[阶段入口](experiments/ue_generalization_20261101/README.md)、[冻结协议](experiments/ue_generalization_20261101/docs/PROTOCOL.md)、[执行记录](experiments/ue_generalization_20261101/docs/EXECUTION_RECORD.md)与服务器实时状态。旧阶段完成不等于本目标完成。

**全部2560次优化及四块代理指标已完成并审计，正在独立16输入核验与测试流程。** 92新基线+36复用=128原生来源已逐项核验，28规范QA已全部实际查看（早期22+6与规范PNG及原始源映射逐字节相同）；1162严重已有树遮挡在旧参考/313灰/新UE中一致，正式bf/I两轮均初始漏检，保留但不计新增。40训练/验证几何IoU>=.9、96校准点UE输入逐像素还原、256冻结S0集合已真实预检通过；旧12 identity S0逐位一致。预检GPU峰值1811.96MiB（不冒称UE场景渲染峰值）。

**唯一当前完整入口：optimization_launch.json；协调器PID1376867，run_20261101_072013_UTC。** 四块共2560新梯度（每训练视角80访问、8变换各10次）、2564实际编码、Adam2560及四块1024正式训练代理记录（完整384＋校准640）已独立核验。C2560候选PNG SHA19ca3695…，RMS×255=33.797509/max202，不称不可察觉；实际selected为C1280 SHA2d58dc3a…，RMS×255=28.488901/max173。四检查点各40图及各14实际QA齐；C640验证0/6车辆/0/7区域且3项raw失败，C1280/C1920均1/6与1/7、3589两项退化，均未获接受，负结果保留。四检查点及验证代理均已完成。唯一selected=C1280，已完成8验证反序确认但整体验收失败（4957两类1/6和1/7确认；3589退化仍在），不换PNG。当前阶段为rendering_test16_I_r1，主1376867/当前监督器1755325须以/proc实时复核；旧1651966已结束，只作历史。

- 首次完整优化源冻结SHA `1ecc8ceb0ad880f25d5c4ebe9ff8727c2408b2beff0378c31eab47b007ffb5ac`。**code/config/协议/划分/日程/已绑定输入已冻结，禁止修改或从旧本机快照覆盖。** 运维/只读后验核验放verification，保留全部原失败和来源。
- 旧采集1193828、预检队列1200069/实际worker1368799、QA整理1219807、实际查看收据接续1376696均已正常退出，仅历史，不能凭其launch文件重启。当前1376867及其即时子进程必须以/proc真实命令核实，不凭PID文件推断存活。完整后台任务脱离SSH，本机关机不影响运行。
- 唯一初始化是上一阶段C960 SHA8c06e28e…，不是原bf；a78、249/61/3、313灰图、100/repeat、槽0/3、UE生产画质及正式conf=.25不变，无PRN训练。
- 32训练（原12+20）/8验证/16新测试已按几何与Mask冻结，训练/验证灰复用313混合平台源；5000相机轨道中心同一2250/-12970/-20cm，与UE车辆盘点一致，不把10个position_index当10个车辆世界位置，本轮只声称同场景跨相机泛化。[覆盖图](experiments/ue_generalization_20261101/evidence/coverage/coverage.png)。
- 2560新梯度=32×80，4×640；2564编码；8冻结变换每相机各10次；latest2训练残差max条件3/3/2/2；验证/测试无残差、无梯度。372新UE预算及逐作业顺序在config/expected_native_schedule中冻结，92基线及四次40检查齐，唯一确认8齐；累计276新增整批已提交，独立16灰输入及实际对应审查已完成，正在独立I首轮。全部4块已完成，不按代理/UE走势追加更新或回滚Adam。
- 已按8验证冻结排序唯一选C1280，并完成8张唯一反序确认，整体失败不换候选；方法/最终PNG冻结后才开新16灰图，实际对应审查gate后执行I1/BF1/F1/F2/BF2/I2两轮96图及无残差完整代理48。最终PNG已冻结后才开始新16灰输入；攻击成对评价须等实际对应gate，不拟合测试残差、不再选参或追加轮数。

尚未完成：独立16的I/BF/F成对正式评价及完整代理几何gate、分组结果/最终实际画面QA/逐项审计及交付；整个目标仍active。工程目标是独立相对本轮I两轮确认车辆抑制与区域清除各>=50%，各>=12合格初始，成功各覆盖>=4方向与2距离；不是保证、AP/ADR、跨位置或论文级普遍结论。原bf整链与本轮增益分开报告，零分母保持率N/A。

实时命令：`ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"`。入口显示actual_global_steps与actual_completed_images；steps_at_last_complete_checkpoint/native_frames_in_completed_batches是协调器整块/整批提交值。已结束准备队列只显示历史终态，不误当当前活任务。本机是校验后的进度快照，原始完整数据留服务器。

最新运维复核（2026-11-01T14:03:32.552318+00:00）：四块2560更新/2564编码、四检查点160图及56规范QA、唯一确认8图及3规范QA均已完成并审查。PNG冻结C1280 SHA2d58dc3a…；4957两轮车辆1/6和区域1/7确认，但3589退化使整体确认失败，保留不换候选。当前rendering_test16_gray，灰14/16，批计260/372，主1376867/当前子1727969为实时核验对象；攻击成对评价须等待实际对应gate，全目标继续。

最新接续（2026-11-01T14:10:28.808788+00:00）：灰16/16完成、累计276/372；全部12实际面板及16数值合同核验通过，test_correspondence_gate.json已写入，主1376867恢复独立16固定I/BF/F成对流程。alpha-IoU仍待冻结代理自动检查；2560优化和selected=C1280及验证确认失败不变。GPU1优先准入且不主动退让，实际卡号以即时launch为准。

最新审计（2026-11-01T14:21:15.663198+00:00）：verification/review_coverage_role_separation.py已实际独立重算5000条元数据，最大中心误差0.000337374cm；10个名义position_index各500条均对应同一实际车辆位置。63份历史plan内容哈希一致；32/8/16名单按几何/Mask/固定SHA和最大距离填补重放完全一致，RGB/模型/UE调用0，证据evidence/coverage_and_role_selection_independent_review.json。README已清除“第一块640、尚余1920、测试RGB未打开”等旧当前态，旧README原文保存在verification/history。此刻独立I首轮已成功6/16；主1376867、渲染监督器1755325和缓存后处理1760444以/proc复核，整个目标仍active。

最新里程碑（2026-11-01T14:42:48.522722+00:00）：独立I16与48完整代理已齐，alpha/Mask记录IoU全16为0.974–0.996通过.9冻结门槛；32原生来源及48代理/114绑定/30mip正式独立核验通过。当前rendering_test16_BF_r1，累计292/372整批提交、BF首轮1/16成功。完整代理I→F仅车辆1/14/区域0/14，不是UE结论；bf整链与I增益分别记录。仍需余80原生图、实际QA和最终验收，不据此变更预算/名单/PNG。

最新运维（2026-11-01T14:52:06.328747+00:00）：bf首轮7/16，独立CPU QA整理1794611已脱离SSH等待已完成批次，入口independent_QA_queue_launch.json，生成至run/qa_early_independent；全部actual review标志false，不能把自动整理当实际查看。主1376867与渲染监督1783366、缓存后处理1760444照常推进，科学源不改。



## 完整预算结束前的根交接快照

# 项目交接入口

## 当前目标（active）：广覆盖共享纹理泛化实验

更新时间：2026-11-01T16:15:29.867636+00:00。先读[阶段入口](experiments/ue_generalization_20261101/README.md)、[冻结协议](experiments/ue_generalization_20261101/docs/PROTOCOL.md)、[执行记录](experiments/ue_generalization_20261101/docs/EXECUTION_RECORD.md)，再核实服务器实际进程。旧阶段完成不代表本目标完成；完整历史聊天不必重读。

**2560优化已全部完成；当前独立测试反序BF2正在采集，F两轮已齐。** run=`experiments/ue_generalization_20261101/run_20261101_072013_UTC`，入口optimization_launch.json，主协调器1376867。当前rendering_test16_BF_r2，BF2 10/16；累计完整批次340/372（含16测试灰、I/BF首轮及F两轮各16），实时部分张数看status.results及project.py，不能将整批计数未变误判停滞。当前监督器1854902；所有PID须以/proc实际命令核实，历史PID不可据文件重启。

- 四块各640，合计2560梯度、32训练视角各80访问、8冻结变换各10次；连续Adam、2564实际UE/Oodle编码/25640mip、1024正式训练代理记录已独立核验。完整运行2560与选中PNG训练步数要区分：**唯一selected=C1280，每训练视角40访问**。不再优化、不重新训练PRN/UV/模型转换或旧100轮。
- 科学源冻结SHA `1ecc8ceb0ad880f25d5c4ebe9ff8727c2408b2beff0378c31eab47b007ffb5ac`；code/config/协议/名单/日程/已绑定输入不得修改，也不得从旧本机快照覆盖服务器。运维及只读后验核验放verification。
- 最终PNG `experiments/ue_generalization_20261101/frozen/selected.png` SHA `2d58dc3a8adabdb8161b1d99705cbf979906523e2d7dc3e411ef86b06ca15b04`；selected_png_freeze SHA `8227d61dcd53120f487529e5a68eb78178b2e906b7766081d3b3acf51a51c9c2`。相对本轮I RMS×255=28.488901、最大173，不称不可察觉。唯一I是上一阶段C960 SHA8c06e28e…，原bf SHA bef1e7e2…单列整链参考。
- 92新增基线+36复用=128原生来源及28规范QA已完成核验。验证1162在旧参考/313灰/新UE均有严重已有树遮挡，起点两轮漏检，保留但不计新增成功。
- 四检查点各40真实UE及各14规范QA、唯一8验证反序确认及3规范QA齐。所有候选接受均失败；最终仅按冻结验证字典序选C1280，**选择不等于接受**。4957车辆1/6、区域1/7两轮确认，但3589两项raw退化仍使整体验证确认失败，不换PNG、不改旧结论。
- 32训练（原12+20）/8验证/16独立测试，训练/验证40灰复用原313混合Windows/Linux来源；249/61/3保持。a78 PRN、比例100、repeat UV、槽0/3、UE生产画质及正式conf=.25均不变。latest2仅训练残差，条件3/3/2/2；验证/测试无残差、无梯度、无选参。
- 独立重算5000元数据、核验63历史plan并精确重放32/8/16选择已通过：轨道中心最大误差.000337374cm，车辆世界位置仅(2250,-12970,-20)cm。position_index不是车辆位置；本轮只声称同CityStreets场景跨相机。[覆盖图](experiments/ue_generalization_20261101/evidence/coverage/coverage.png)，证据coverage_and_role_selection_independent_review.json。
- 方法/PNG冻结后才打开独立16。灰16及6参考/灰+6Mask/Depth面板均实际查看，保存相机位置/旋转/FOV90及生产last10 draw原点核验通过；实际draw旋转矩阵未直接测量。test_correspondence_gate SHA073abed0…；完整代理记录的16几何IoU=.974–.996，原>=.9门槛已通过，不换相机。
- 测试完整代理BF/I/F共48完成：114输入绑定、30实际mip和48正式记录通过独立缓存复核，PRN/纹理更新0、残差false。**仅代理域** I→F车辆1/14、区域0/14；bf→F车辆2/15、区域1/15，不称真实UE确认或泛化成功。初始漏检排除，3903车辆抑制不等于区域清除。
- 实际采集前缀340成功/356已物化计划，严格匹配372冻结清单；灰/I1/BF1/F1/F2共80测试原生图源与已完成64正式记录通过核验（evidence/independent_test_prefix_20261101_155958_UTC.json；acquisition_prefix_20261101_155950_UTC/review.json）。36复用不计新增。当前BF2/I2继续，第二轮反序，不据结果追加/重选。

后台缓存后处理1760444（cached_postprocessing_launch.json）等待主终态后做缓存结果分析、372顺序来源、1640正式记录导出/独立标量核验、原36,120身份和313灰图/模型/旧报告保护复查。独立CPU QA整理1794611（independent_QA_queue_launch.json）只从已完成批次生成run/qa_early_independent固定对照，实际查看标志false；后续必须实际查看及与主规范PNG/原始源映射核验身份，不能将自动整理当QA通过。两队列均脱离SSH/本机关机，失败停止无重试。实际当前卡号看逐次launch，优先空闲卡、当前GPU1，运行中不因外部PID主动退让、不干预别人；每视角进程切换自然释放上下文，准入不等于独占预约，不制造占位负载。

**尚未完成：**独立BF2/I2初始参照第二轮及完整成对确认、第二轮12对照实际审查及最终24规范PNG/源映射身份核验（首轮12已实际查看）、bf整链与I增益/代理保持率及全部连续指标/方向距离成像大小场景分组、最终8项与来源/预算/旧资源审计、最终报告、本机校验交付和完成入口更新。原始stage终态为pending_actual_visual_and_requirement_audit也不等于目标完成。到预算结束不再训练或搜索。

工程目标相对I两轮合格初始：车辆抑制/区域清除各>=50%，各>=12合格，成功各>=4方向箱及2距离组；这不是保证、AP/ADR或跨位置/论文级结论。先完整评价再分开表述实验完成、优化收益、攻击成功和泛化成功，初始漏检不算新增，零分母保持率N/A。

实时命令：`ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"`。命令已实际验证，与实际进程/部分图计数一致；setup_queue带historical_phase_record只作历史，不重启。服务器为原始产物权威源，本机是校验后的进度镜像。旧活动交接快照见[归档](experiments/ue_generalization_20261101/docs/HANDOFF_PROGRESS_ARCHIVE_20261101.md)。

局部测试实际QA（2026-11-01T15:14:43.446794+00:00）：固定前三3945/4782/0720的I1/F1及BF1/F1两面板已实际查看，run/qa_early_independent_prefix3/actual_review.json。构图/光照/材质正常，无新增遮挡或空白；F可见变化，不作检测成功判断。只覆盖2面板，须后续与规范PNG/源映射身份核验后才复用，不称24测试QA完成。F1当前5/16，主流程不变。

状态入口已补证明校验（2026-11-01T15:24:04.807749+00:00）：仅修改未冻结根project.py并保留原源，SHA6ae6d2ec…；live命令实际通过、隔离负例拒绝无证明/QA未完的完成标记。最终报告固定docs/results/GENERALIZATION_FULL_BUDGET_FINAL_REPORT_20261101.md；完成文件所需字段/八项与实际QA契约见EXECUTION_RECORD最新段，证据status_entry_completion_validation_change.json与_smoke.json。尚未创建completion_status，仍active；当前F1 11/16。

最新首轮完成（2026-11-01T15:38:47.934604+00:00）：F1全16及48测试正式指标来源已核验；累计324成功/340物化与冻结顺序一致。首轮I/F和BF/F共12对照已全部实际审查（直接10+精确身份复用已实际看过2），证据run/qa_early_independent/first_round_actual_review.json；第二轮12及最终规范身份仍待。首轮UE仅描述I→F车辆1/14（3903，仍误分bench故非区域清除）、区域1/15（4638，I车辆本已漏检）；bf整链车辆2/15、区域1/15；4974起始漏检排除。尚未重复确认，不宣称工程泛化达标。F2已成功3/16，主1376867和即时监督器1830595继续，余F2/BF2/I2及最终报告/审计/交付。

最终连续表准备（2026-11-01T15:49:52.221225+00:00）：新增标准库缓存导出verification/export_paired_continuous_results.py（SHA81c5f9d…），32行=16视角×I/bf两基线，含全部连续指标、两轮波动/检测签名、资格/保持率/工程判定独立复核。只完成首轮真实缓存核心测试，完整最终导出未执行。接续队列1844992（paired_continuous_export_launch.json）已/proc核实，待原后处理1760444成功后自动执行，输出run/paired_continuous_results/{summary.json,independent16_BF_and_I_to_F_continuous.csv}；最终必须检查实际结果，不将入队视为完成。

最新F两轮完成（2026-11-01T16:03:36.176542+00:00）：340整批/80测试原生来源及64正式记录通过，当前BF2 3/16。F两轮车辆/区域检测有无均无翻转，但连续波动最大在2100：loss差1.481287、strongV/S差.038364，evidence/test16_final_texture_repeat_snapshot.json，不能说指标完全稳定，也不添加新波动门槛。仍缺I/BF两轮初始资格及第二轮实际QA/最终规范身份/完整报告审计交付。QA入口索引与117规范（主89+baseline28、额外context另列）在EXEC最新段；队列groups按组名对应，BF2对照可能先于I2生成。

旧来源有限核验（2026-11-01T16:15:29.867636+00:00）：evidence/legacy_preservation_20261101_161328_UTC.json实际通过447归档原成员/整包SHA、55清理前status身份或原SHA、16旧报告、19冻结依赖、3旧审计钉住失败status及20成功PNG；另38失败状态只作当前SHA快照，不夸大为全部历史全文比对。原36120/313/PRN独立保护核验仍须最终闭合。verification/review_legacy_preservation.py可终态后复核；当前BF2 10/16。

