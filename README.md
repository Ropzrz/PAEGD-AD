# TACO Reproduction

**先读 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md)。** 当前[广覆盖泛化阶段](experiments/ue_generalization_20261101/README.md)已完成92新基线/28实际QA/真实预检并启动完整2560步后台任务；首块640步通过独立核验，正于物理GPU1采第一40视角检查。新16测试RGB未打开，尚无独立泛化结论。本轮32训练/8验证/16测试、372新UE上限，只检验同场景跨相机；旧阶段与全部失败保留。

项目根目录已从369项精简为17项。原始数据、模型与几何合同路径保留；历史源码、文档和结果合并为两份经过逐文件SHA256核验的归档。

| 入口 | 内容 |
|---|---|
| [code/](code/) | 49个保留的代码模块／入口、2个手动对比脚本 |
| [docs/INDEX.md](docs/INDEX.md) | 当前结果、协议和论文索引 |
| [experiments/](experiments/) | 最新采样响应实验：代码、说明、证据分开存放 |
| [archive/](archive/) | 历史源码／说明、历史实验结果、整理清单 |
| MovieRenders/、images/、Truck/ | 原始图像、纹理与几何，路径保留 |
| material_alignment/、ue_transfer/ | 材质映射、UE交换与灰图资料，路径保留 |
| prn_region_adapt/、prn_weights_paperloss100_tmux/、yolov8x.pt | 原有计划、模型和检测器，路径保留 |

## 常用入口

在项目根目录执行，不会自动启动任何实验：

```powershell
python project.py status
python project.py list
python project.py doctor
python project.py locate renderer.py
python project.py locate PROJECT_HISTORY.md
```

主动运行保留代码时，用当前实验环境的Python：

```powershell
python project.py run render -- --help
python project.py run train -- --help
```

`run`会将工作目录固定为项目根目录，并设置 `code/` 导入路径；也可直接执行 `python code/<脚本名>.py`。没有自动安装依赖或自动训练。`doctor`仅检查布局、内部依赖及资源路径，不做UV核验、训练或渲染；当前工具自带Python缺少Torch/PyTorch3D时，应使用已有实验环境。

原手动对比入口现在位于：

```powershell
.\code\Compare-CurrentPRN.ps1 -Id 4386 -Gpu auto
.\code\Compare-AttackDetection.ps1 -Id 1397 -Optimizer ordinary
```

这些命令只有主动运行时才连接服务器；下载结果集中到 `experiments/manual_comparisons/`。服务器现已按相同分类整理，手动入口已适配 `code/` 和新权重位置，见[服务器整理记录](docs/SERVER_CLEANUP_20261030.md)。

## 查找历史文件

```powershell
python project.py locate prepare_coarse_delta_native_control.py
python project.py show PROJECT_HISTORY.md
# 恢复单个历史文件到你指定的新位置，拒绝覆盖已有文件：
python project.py extract PROJECT_HISTORY.md restored/PROJECT_HISTORY.md
```

历史文件的原始内容保存在ZIP中；源脚本、失败结果与旧协议不作改写。旧文档中的绝对路径属于当时现场，查新位置请用 `locate`。完整整理记录见 [docs/PROJECT_CLEANUP_20261030.md](docs/PROJECT_CLEANUP_20261030.md)。
