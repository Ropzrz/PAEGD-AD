# 项目交接入口

## 当前目标（active）：广覆盖共享纹理泛化实验

2026-11-01已建立独立阶段experiments/ue_generalization_20261101。先读[阶段入口](experiments/ue_generalization_20261101/README.md)、[完整冻结协议](experiments/ue_generalization_20261101/docs/PROTOCOL.md)、[执行记录](experiments/ue_generalization_20261101/docs/EXECUTION_RECORD.md)与实时stage_status.json，再继续；旧阶段完成不等于本目标完成。

- 唯一初始化为上一阶段最终C960，SHA8c06e28e…，继续而非原bf初始化。a78、原检测合同、100/repeat、槽0/3及生产画质不变。
- 32训练（原12+20）、8独立开发验证、16新测试已按几何/Mask冻结；测试排除313及历史原生/测试，未打开RGB。不依据新攻击效果选人。
- 5000相机记录的球面轨道中心全部同一(2250,-12970,-20)cm，与UE车辆盘点一致，10个position_index不是10个车辆位置；本轮仅同场景跨相机泛化。
- 冻结2560新梯度=32×80，4×640检查点，实际编码2564请求；8固定变换每相机各10次。训练专属残差latest2、最差条件，验证/测试无残差或梯度。最大372新原生图，详见config/协议；不自动追加。
- 已启动独立后台92基线采集，baseline_launch.json/PID1193828、baselines_20261101_043500_UTC；已生成28专用资产，物理GPU1真实渲染，首张1541已成功并实际查看。数字是本记录时快照，继续前必须核实实时/proc、raw status及当前子UE，不能凭历史PID重启。
- 独立预检队列preflight_queue_launch.json/PID1200069等待同一采集真实完成，然后运行32训练几何、96校准点输入还原及256个S0集合冻结；无额外UE、无纹理更新。任一技术失败停止、不自动重试。两个后台任务均脱离SSH。
- 完整4×640执行、无残差验证/测试代理、唯一确认、I1/BF1/F1/F2/BF2/I2测试顺序及分组统计入口已准备；源冻结仍需真实预检与28规范面板实际QA。新增后台QA整理PID1219807只在预检正常结束后生成28面板，不自动通过。几何覆盖图在阶段evidence/coverage，无RGB或攻击指标选择。
- 尚未启动梯度优化，完整目标仍active。下一步需全部92输入实际QA、执行预检核验、核验已准备的完整优化/验证/最终测试入口，再冻结所有优化源后启动2560；不能把已准备optimize_block.py当已运行。最终测试须方法+PNG冻结后gray16实际审查门禁，随后bf/I/F各两轮，不拟合测试残差。

运行 `python project.py status` 查看新阶段状态；本机是同步快照，实时命令：`ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"`。当前主目标是独立新16在正式conf=.25下两轮重复的车辆及区域清除各>=50%，且各>=12合格初始、成功覆盖>=4方向箱与2距离组；不是保证或论文AP/ADR。本轮本阶段I→F与原bf→F分开报告。全部旧基线、失败及来源保留。

