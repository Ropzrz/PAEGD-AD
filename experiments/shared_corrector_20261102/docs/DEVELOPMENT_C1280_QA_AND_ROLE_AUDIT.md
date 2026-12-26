# C1280原生QA、连续第三块与角色审计

2026-11-02。权威run `attack_resume_20261102_072821_UTC`、协调器2443145保持同一任务。08:45 UTC实际子worker2506211在物理GPU3完成1480/2560更新，PRN与校正器更新数0；主状态1280只登记已完成块。新增原生完整确认24＝8基线＋C640/C1280各8。

## 第二固定候选

C1280实际8开发UE图、材质/生产profile/最后draw相机及驻留合同已完成；本机实际查看全部3面板/16比较图，车辆姿态、固定部件、背景阴影与I对应，2616原有局部遮挡保持，不按检测删除。source SHA、全部8视角与实际观察核对后，记录run/actual_QA_records/development_C1280.json。不是自动通过，也没有重新渲染以获得有利结果。

DEVELOPMENT_C1280_DESCRIPTIVE_REPORT.md及run/development_C1280_descriptive_report.json完整报告：单次真实UE新增车辆/全类区域清除均0/3，共享代理均0/2，各自初始漏检均不计新增成功。冻结单候选规则accepted=false；稳定漏检保护失败0，逐视角原始分数退化失败5。每视角原总损失、强车辆/强全类置信度变化全部保留，不以损失均值掩盖强检测未抑制。

纹理相对唯一I：RMS×255=23.745159，最大通道差205，改变像素比例.999973。不称不可察觉。此为相同8开发相机的第二纹理候选，不是另8个独立相机或新测试；只有一轮原生候选，未重复确认，不提前选择F。C640与C1280的负结果不用于搜索新权重、剂量、初始化或模块。

独立CPU队列2467198已通过第二块1280全局Adam、640更新、641编码链/6410mip和68代理图。checkpoint.json SHA `80ad8069071389961cf94df3d4622f5930f48bb288125b9f6f54b4cd467a93a1`，PNG SHA `35660ddee43031cb36956301dfdb3d1c5bebdb78cb601c67cefb744316561dc8`。本机已同SHA保存阶段checkpoints/step_1280。

第三块入口连续性也已真实核验：第1281步前PNG及10级重编码与C1280逐字节一致，绑定同一前Adam文件；run/block_3/entry_continuity_review.json保留证据。不是另一次初始化。第三块完整Adam/日志审查仍须待1920检查点终态，不能提前声称通过。

## 独立的三套角色

发现训练前pair_inventory虽逐行保存了原PRN角色、历史阶段/variant/source plan，但没有单独展开历史相机角色。本次新增data/separate_role_ledger.json和SEPARATE_ROLE_LEDGER.md旁表，依据原有冻结config/split/protocol显式重建652观测的历史角色，不改写旧清单，不冒称新旁表在训练前已存在。

全部652观测均成功映射，角色未明0；保持原PRN角色、历史纹理优化/选择/独立响应/最终测试角色和当前共享校正数据角色分别记录。实际拟合131次多纹理原生观测、95配对、26相机全为原PRN train，配对集合与实际训练缓存一致。原61验证和3监测不会因历史纹理训练角色而获得拟合许可；历史测试不重新声称未见测试。

上述131仅多纹理真实UE数据；另有247原训练域监督锚定，依据原training_quality_admission、原锚定manifest/独立复核及冻结训练代码单独计数，不冒充新增生产UE或独立纹理相机。0708/1162技术隔离、来源缺失/不符和所有旧失败仍保留。旁表未改变训练/选模/数据准入，也未调用模型或检测器。

还按纯ID集合核验：新16与所有历史原生相机以及原313均不交叠。没有读取其RGB/灰/深度或攻击结果。

## 未完成范围

完整2560剩余更新、C1920/C2560原生及实际QA、唯一选择/确认、新16灰图构图门禁和BF/I/F独立双轮、全部57面板/184原生覆盖与预算/来源/七项审计仍待完成。保持原160成功原生图、一次训练/攻击、检测conf=.25与原选择/停止规则，当前无独立攻击、迁移或泛化成功结论。

## 原生成本实际账及当前进度

08:55 UTC同一worker2506211实际1756/2560，协调器2443145和独立审查2467198均存活；没有重启/新增分支。

analysis/native_cost_ledger.py已实际遍历本阶段所有带冻结schedule的原生plan、逐图launch/显存日志/成功PNG及合同审查：26次实际UE原生启动，24张成功且合同可用，2次技术失败（namespace守卫在MRQ前停止、0434 Vulkan OOM）。相同冻结目标没有被成功重采，旧7图只复用，失败启动不伪装成功图，也不从成本中删去。源24旧基线复用不算本阶段新增。数据见data/native_cost_ledger_snapshot.json。

账目同时逐会话列出实际Oodle requests/responses，明确它们是Entry纹理导入而非CityStreets原生图；原249训练锚定编码另列，不计新原生。当前活跃日志哈希仅是快照，不能当最终封存；全部结束后仍须重新核算并封存终态账。成功新图上限160保持，既有2失败启动额外披露；若不再故障则最终实际原生启动162而成功图160，未以失败为由扩增实验。

## C1920完整检查点与状态入口

09:09 UTC：同一次攻击已完成1920/2560，独立队列2467198核实第三块Adam step1920、640更新、641真实编码链/6410mip和68完整代理图。checkpoint SHA1806937aef6b0dfdc4cbba959a5e1cbc6801f45837b11396bee31ce720b572a6，PNG SHA bec1ccfbbf700099482001e43adb9414a56172bb6405fb54eab3d77ab855aa59；已同SHA下载本机step_1920。当前原生监督2522468在GPU3采集C1920组8图，已2张；整组合同/实际QA未完成，不能提前认定第三候选结果。旧worker2506211已结束不重启，主协调2443145仍存活。

校正训练文档中的留出纹理C1920=c39b5b97…、C2560=19ca3695…均来自上一ue_generalization阶段；当前共享攻击同名C1920=bec1ccfb…是新轨迹产物，不能按步号误认为同一纹理或训练泄漏。留出两纹理同属历史优化轨迹，不等同跨独立纹理家族的普遍验证；当前模型和划分不再调整。

根project.py status此前仍显示上阶段完成，现已增加共享阶段优先的只读入口：服务器调用实际PID/worker/nvidia快照，本机明确仅本地快照并校验小模型SHA；不启动模型/GPU计算、SSH或新任务。运行本机python project.py status与服务器python3 project.py status均实际验证通过。修改前CLI保存在archive/shared_corrector_status_20261102，旧报告/结论未改；已核对7份相关冻结源及当前C1920原生plan均未绑定project.py，实验源码不受修改。实际child匹配完整命令，UE PID另核对当前abslog，避免把已结束逐图PID冒称仍活。

将来共享阶段发布completion_status.json时，CLI要求all_seven_requirements_verified=true、至少5份verified_completion_evidence相对路径SHA逐项匹配及frozen/selected.png与selected_texture_freeze SHA相符；未发布前始终活动，不把上阶段完成当本阶段完成。该机制不替代最终七项目标实证审计，不自动认定攻击成功。
