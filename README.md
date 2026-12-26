# 基于对抗学习的自动驾驶物理对抗样本生成与防御系统

**PAEGD-AD** · Physical Adversarial Example Generation and Defense for Autonomous Driving via Adversarial Learning

[实验报告](experiments/ue_surface_gradient_20261105/docs/T02_EVALUATION.md) · [逐图数据](experiments/ue_surface_gradient_20261105/independent_T02/attempt_01/final_evaluation/per_observation.tsv) · [共享纹理](experiments/ue_surface_gradient_20261105/selected_F/F.png) · [核心代码](code/)

同一辆卡车换上同一张纹理后，从不同角度看，检测器还能认出它吗？本项目用三维卡车、神经渲染器（PRN）和 Unreal Engine 5（UE5）研究这个问题。当前版本已完成**共享纹理生成与独立视角评估**，防御模块尚无可报告的独立评测结果。

## 同一视角下的三种纹理

![视角 2862 的 UE 第二轮画面，基准纹理、本轮初始纹理、优化后纹理的车辆候选分数分别为 0.810、0.267、0.225](experiments/ue_surface_gradient_20261105/docs/view-2862.png)

视角 **2862** 中，车辆在三张画面里都清晰可见。换上优化后的纹理，YOLOv8x 的最高车辆候选分数从本轮起点的 **0.267** 降至 **0.225**，低于 0.25 的置信度阈值。两轮 UE 渲染和 PRN 渲染中都未检出匹配车辆。这是本轮新增的成功案例。

## 独立评估

测试覆盖同一仿真场景的 **8 个方位、近远两档距离，共 16 个新视角**。每个视角分别使用三张纹理，各生成一张 PRN 图和两张 UE 图，合计 **144 张**。测试时所有视角共用同一张最终纹理。

| UE 两轮评估 | 基准纹理 BF | 本轮初始纹理 I | 最终纹理 F |
| :--- | ---: | ---: | ---: |
| 最高车辆候选分数的均值 ↓ | 0.8797 | 0.5587 | **0.5237** |
| 两轮均未检出匹配车辆的视角 ↑ | 0/16 | 5/16 | **6/16** |
| 两轮目标区域均无任何类别检测框的视角 ↑ | 0/16 | 3/16 | **4/16** |

最终纹理在 **14/16** 个视角的两轮平均候选分数低于基准，整体均值相对基准下降 **40.5%**。本轮从上一阶段选出的纹理 I 继续优化，相对 I 的降幅为 **6.3%**。两轮 UE 对车辆是否检出、区域是否清空的判定分别在 **48/48** 对观测中一致。

### 同时要求 PRN 和 UE 通过时，结果怎样？

基准纹理在一个视角的 PRN 画面中已漏检，因此跨渲染器比较使用剩余的 15 个视角。每项成功都要求同一视角的 PRN 和两轮 UE 同时满足条件。

| 验证条件 | 初始纹理 I | 最终纹理 F | 本轮变化 |
| :--- | ---: | ---: | :--- |
| 未检出匹配车辆 | 2/15 | 2/15（13.3%） | 新增 2862，失去 3397 |
| 目标区域内无任何类别检测框 | 1/15 | 1/15（6.7%） | 新增 2862，失去 3397 |

视角 3397 中，UE 两轮仍未检出车辆，但 PRN 重新检出了车辆。这个变化抵消了 2862 的收益。**本轮在 UE 中新增了一个成功视角，跨渲染器的成功总数持平。** 独立测试尚未达到两项各 50% 且净增益为正的预设目标。

## 从纹理到评估

| 环节 | 实现与产物 |
| :--- | :--- |
| 三维建模与纹理映射 | [可微渲染](code/renderer.py)和 [UV 采样](code/uv_sampling.py)将二维纹理映射到车身可编辑区域。 |
| 神经渲染 | [PRN](code/prn_network.py)模拟场景中的光照与阴影，并与 UE 原生渲染交叉验证。 |
| 共享纹理生成 | 在 16 个优化视角上完成 960 步优化，用 8 个开发视角选择检查点。第 320 步的 [512 × 512 纹理](experiments/ue_surface_gradient_20261105/selected_F/F.png)用于全部独立测试。 |
| 检测与评估 | 依据[评测协议](experiments/ue_surface_gradient_20261105/docs/PROTOCOL.md)分别统计车辆匹配和区域内全类别检测，保留[实验记录](experiments/ue_surface_gradient_20261105/docs/EXECUTION_RECORD.md)。 |
| 防御验证 | 后续工作将比较防御前后的检测表现，并单独检查正常样本上的性能变化。 |

## 在本地核对结果

在仓库根目录运行以下命令。只需 Python 3.8 或更高版本，无需 GPU、UE 或模型权重。

```bash
python experiments/ue_surface_gradient_20261105/code/summarize_t02.py
```

[统计脚本](experiments/ue_surface_gradient_20261105/code/summarize_t02.py)读取 [144 条原始观测](experiments/ue_surface_gradient_20261105/independent_T02/attempt_01/final_evaluation/per_observation.tsv)，检查视角与纹理是否齐全，计算均值、重复渲染的一致性以及新增和失去的成功视角。候选分数取自 `max_vehicle_candidate`，先在每个视角内平均两轮 UE 分数，再对 16 个视角等权平均。车辆是否匹配和区域内是否有检测框分别依据 `vehicle_match_confidence` 与 `region_count` 判定。

仓库收录了[核心模块](code/)、[各阶段实验](experiments/)及本轮评估数据。重新训练或渲染还需要本地三维资产、UE 工程、数据集和模型权重，这些大文件未随仓库发布。历史文档保留了当时的运行记录和本地路径，最新结论以[独立评估报告](experiments/ue_surface_gradient_20261105/docs/T02_EVALUATION.md)为准。

## 论文参考与适用范围

本项目参考 Dimitriu、Michaletzky 和 Remeli 的 [TACO: Adversarial Camouflage Optimization on Trucks to Fool Object Detectors](https://doi.org/10.3390/bdcc9030072)（2025）。论文报告 AP@0.5 和 ADR。本页报告车辆候选分数和固定视角下的检测结果，统计口径不同，不能据此推断已达到论文性能。当前结论限于同场景仿真，尚未验证跨场景或实车效果。
