# 基于对抗学习的自动驾驶物理对抗样本生成与防御系统

**PAEGD-AD** · Physical Adversarial Example Generation and Defense for Autonomous Driving via Adversarial Learning

[25 个视角对比图集](experiments/full_texture_multiposition/results/mvsc/visuals/) · [最终纹理](experiments/full_texture_multiposition/results/mvsc/visuals/mvsc-texture.png) · [逐帧结果](experiments/full_texture_multiposition/results/mvsc/scores.csv) · [指标复算](experiments/full_texture_multiposition/code/summarize_mvsc.py) · [评测代码](experiments/full_texture_multiposition/code/evaluate_pairs.py)

## MVSC · 多视角共享伪装

**MVSC（Multi-View Shared Camouflage）** 是 PAEGD-AD 的对抗样本生成方法。它为三维卡车生成一张共享纹理。移动车辆或改变观察角度时，车身始终使用同一张纹理。我们分别用 Unreal Engine 5（UE）和神经渲染网络（PRN）生成画面，观察 YOLOv8x 的检测结果能否在两种渲染环境中保持一致。

当前已完成仿真样本生成与多位置测试。防御模块尚无独立评测结果。

## 可视化实验成果

在同一机位下，YOLOv8x 对这辆卡车的最高匹配置信度从 **66.93%** 降至 **13.86%**，低于 25% 的检出阈值。右图中卡车仍清晰可见，检测器没有给出匹配的车辆框。

![UE5 位置 2 视角 2473，原始纹理下检出卡车，换上 MVSC 后未检出](experiments/full_texture_multiposition/results/mvsc/visuals/ue-comparison.jpg)

**青框**标出卡车的真实位置，**红框**表示模型检出的匹配车辆。图上方的百分比是该帧的最高匹配置信度。图中保留了背景物体的检测框。

### 二维纹理与 UE5 车身渲染

![同一机位下的原始卡车、MVSC 二维纹理和应用纹理后的 UE5 渲染画面](experiments/full_texture_multiposition/results/mvsc/visuals/ue-render.jpg)

中间是[最终生成的 512 × 512 纹理](experiments/full_texture_multiposition/results/mvsc/visuals/mvsc-texture.png)。左右两侧是同一机位下的 UE5 渲染画面，未叠加检测框。下面的不同视角共用这张纹理。

<details>
<summary>展开查看车尾、车头斜上方和正面三个视角的检测对比</summary>

![前两个视角换上 MVSC 后未检出车辆，第三个正面视角仍以 38.45% 的置信度检出车辆](experiments/full_texture_multiposition/results/mvsc/visuals/ue-examples.jpg)

前两行中，车辆从检出变为未检出。第三行的正面视角中，置信度从 94.14% 降至 38.45%，仍高于阈值。横线表示在保存的候选框中没有匹配车辆。

</details>

**[查看全部 25 个视角的配对结果 →](experiments/full_texture_multiposition/results/mvsc/visuals/)**　原始纹理下能检出车辆的 21 个视角中，换上 MVSC 后有 18 个未检出、3 个仍检出。其余 4 个视角在两种纹理下都未检出。两轮 UE 渲染的逐视角判定一致。

## 多位置独立测试

在两个车辆位置的 **25 个独立视角** 上，YOLOv8x 在 50 帧 UE 画面中检出车辆的次数从原始纹理的 **42 次** 降至 MVSC 的 **6 次**。与前期方案相比，车辆检出率从 28% 降至 12%，目标区域 AP@0.5 从 0.4839 降至 0.4830。

![原始纹理、前期方案与 MVSC 在 50 帧 UE 画面上的车辆检出率和 AP@0.5](experiments/full_texture_multiposition/results/mvsc/ue_detection_comparison.png)

| 评估指标 | 原始纹理 | 前期方案 | MVSC | 相对前期方案的变化 |
| :--- | ---: | ---: | ---: | ---: |
| UE 车辆检出率 ↓ | 84% | 28% | **12%** | −16 个百分点 |
| UE AP@0.5 ↓ | 0.8752 | 0.4839 | **0.4830** | −0.0009 |
| PRN 车辆检出率 ↓ | 84% | 12% | **8%** | −4 个百分点 |
| PRN AP@0.5 ↓ | 0.8783 | 0.3538 | **0.2124** | −0.1414 |
| 两种渲染下均未检出车辆的视角 ↑ | — | 12/19 | **15/19（78.95%）** | +15.79 个百分点 |
| 两种渲染下目标区域均无检测框的视角 ↑ | — | 4/23 | **13/23（56.52%）** | +39.13 个百分点 |

**如何解读这两项指标？** 车辆检出率（ADR）只统计置信度达到 0.25 的匹配车辆。AP@0.5 还考虑低至 0.001 的候选框及其排序。把分数下限降到 0.001 后，前期方案和 MVSC 都有 26/50 帧能匹配到车辆。因此，固定阈值下检出次数减少，AP@0.5 却只下降了 0.0009。

**四项验收指标中有两项达标。** UE 检出率达到 ≤15% 的目标，跨渲染器的区域清除率达到 ≥50% 的目标。车辆抑制率距 80% 的目标还差 1.05 个百分点，UE AP@0.5 仍高于 0.15 的目标。

## 与已发表方法的数值对照

下表列出本项目实测值和 [TACO 论文](https://doi.org/10.3390/bdcc9030072)第 16 页表 2、表 3 的 YOLOv8 列。两项指标越低，表示检测器越难识别目标。**各自测试集不同，不能据此给方法排名。**

| 来源 | 方法与评估环境 | AP@0.5 ↓ | 车辆检出率 ADR ↓ |
| :--- | :--- | ---: | ---: |
| 论文 | DTA（针对论文场景重新优化） | 0.2865 | 29.06% |
| 本项目 | MVSC，UE 原生渲染 | 0.4830 | 12.00% |
| 本项目 | MVSC，PRN 神经渲染 | 0.2124 | 8.00% |
| 论文 | TACO | 0.0099 | 0.97% |

MVSC 的两项 PRN 数值均介于论文的 DTA 与 TACO 之间。UE 的检出率也在两者之间，但 AP@0.5 高于 DTA。论文把汽车和卡车合并计分，本项目还计入巴士，并按目标区域计算 AP。目前没有在同一批视角下重测 DTA 或 TACO。

## 实验过程

**单场景验证。** 我们先在 16 个独立视角下验证共享纹理。与该阶段的初始纹理相比，优化后在两轮 UE 中都未检出车辆的视角从 5 个增加到 6 个。若同时要求 PRN 也未检出，成功视角数保持在 2 个。这一差异促使我们在后续测试中分别报告两种渲染环境的表现。

<details>
<summary>查看早期实验的三组纹理、原始数据与复算入口</summary>

![早期实验中同一视角下的基准纹理、初始纹理和优化后纹理](experiments/ue_surface_gradient_20261105/docs/view-2862.png)

该阶段使用单独的纹理和测试集，144 帧结果不计入 MVSC 的多位置评估。图中的 BF、I、F 分别表示该次实验的基准纹理、初始纹理和优化后纹理。

[阶段报告](experiments/ue_surface_gradient_20261105/docs/T02_EVALUATION.md) · [逐图数据](experiments/ue_surface_gradient_20261105/independent_T02/attempt_01/final_evaluation/per_observation.tsv) · [当时的纹理](experiments/ue_surface_gradient_20261105/selected_F/F.png)

在仓库根目录运行 `python experiments/ue_surface_gradient_20261105/code/summarize_t02.py` 可复算这一阶段的指标。

</details>

**多位置验证。** 我们在同一批留出视角下对比原始纹理、前期方案生成的纹理和 MVSC 生成的纹理。两个位置分别有 12 和 13 个视角，共 16 个近景、9 个远景，覆盖 8 个方位组中的 7 个。三个条件均在 UE 与 PRN 各渲染两轮，共 300 帧。UE 每张纹理合并两轮统计 50 帧，PRN 两轮指标一致，表中报告单轮 25 帧。重复渲染不增加独立视角数。

| UE 分位置结果 | 视角数 | ADR（前期方案 → MVSC） | AP@0.5（前期方案 → MVSC） |
| :--- | ---: | ---: | ---: |
| 位置 1 | 12 | 16.67% → 8.33% | 0.2083 → 0.1667 |
| 位置 2 | 13 | 38.46% → 15.38% | 0.7622 → 0.7880 |

两个位置的 ADR 均下降，但位置 2 的 AP@0.5 有所上升。测试限于仿真，尚未验证实车表现。

## 复核结果

在仓库根目录执行以下命令。只需 Python 标准库，无需模型权重或 GPU。

```bash
python experiments/full_texture_multiposition/code/summarize_mvsc.py
```

脚本读取[保存的检测框和分数](experiments/full_texture_multiposition/results/mvsc/observations.json.gz)，逐帧核对 [CSV](experiments/full_texture_multiposition/results/mvsc/scores.csv) 中的车辆和区域判定，调用[评测函数](experiments/full_texture_multiposition/code/evaluate_pairs.py)重新计算结果。原始数据字段 `BF`、`prior`、`new` 分别对应原始纹理、前期方案和 MVSC。复算不重新运行检测器。

<details>
<summary>查看检测规则与跨渲染器指标的分母</summary>

车辆匹配要求 IoU ≥ 0.5。区域指标统计预测框与目标框的交集占预测框面积比例大于 0.6 的所有类别。跨渲染器指标只纳入原始纹理在四帧中都检出相应目标的视角，车辆指标有 19 个，区域指标有 23 个。替换纹理后，PRN 两轮与 UE 两轮共四帧都不再检出才计为成功。

</details>

## 工程入口

- [核心代码](code/)包括[可微渲染](code/renderer.py)、[UV 采样](code/uv_sampling.py)和 [PRN](code/prn_network.py)。
- [多位置实验](experiments/full_texture_multiposition/)收录评测代码和 MVSC 结果。完整训练与渲染还需本地三维资产、UE 工程、数据集和模型权重。
- [历史实验](experiments/)保留各阶段记录。部分历史文档引用了未随仓库发布的本地文件。
