# 当前已结束的采样响应实验

- `code/`：本轮隔离脚本原文，主要供服务器现场复核；其中Linux绝对路径保持原样。
- `docs/`：方法、分阶段协议、执行记录与负结果说明。执行时写成的“运行中”等描述是历史记录。
- `evidence/`：本地保存的编码／驻留诊断、候选预筛及最终16张UE原图和代理对照。
- [最终报告](../../docs/results/SAMPLING_RESPONSE_STAGE_FINAL_REPORT_20261030.md)为本轮结论。

最终原生图与封存JSON位于 `evidence/supplement_native_evidence_20261030/`，ROI对照在其 `panels/` 下。其他证据目录保留原名称，便于用整理清单从旧路径定位。

本目录是已完成实验的可复核现场，不是自动运行入口。响应联合门槛失败，不应从历史脚本继续追加剂量、训练或攻击。服务器原 `sampling_response_branch/` 已按同样方式归入 `experiments/sampling_response_20261030/`；原文中的路径为历史路径，可用服务器 `project.py locate` 查询。
