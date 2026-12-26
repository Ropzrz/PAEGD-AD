# UE反馈残差校准与多视角鲁棒完整预算（已完成）

[最终报告](../../docs/results/UE_CALIBRATED_ROBUST_FULL_BUDGET_FINAL_REPORT_20261031.md)为主要阅读入口。完整960新梯度、964实际编码、90新UE图、26实际QA面板和528缓存正式记录复核均完成；[八项独立审查](evidence/all_eight_requirements_review.json)及[目标完成审计](evidence/goal_completion_audit.json)通过。

| 评价 | 新增车辆抑制 | 新增全类别区域清除 |
|---|---:|---:|
| 开发12，两轮共同确认 | 7/8 | 8/9 |
| 独立新6，完整代理 | 0/5 | 0/5 |
| 独立新6，真实UE两轮 | 0/5 | 0/5 |

2890初始漏检，保留图像，不计新增成功。独立新6为2458/4858/1224/4099/2392/2890，已打开，今后只称历史测试。实验完成、开发改善、独立泛化分别表述：开发优化有效，独立泛化未获支持；代理本身新视角也无成功，不把全部失败归因为迁移。无同预算无校准对照，不作机制因果或普遍优越性结论。

最终纹理[frozen/selected.png](frozen/selected.png)，SHA256 `8c06e28e104b767e28bdb119f6c7624fa5c5654c6c354a97a9f614a3298ef4cf`。初始为上阶段960步PNG（2cff53a9…），原bf仅次要参考。相对本阶段初始RMS×255=16.2211/max188，不称不可察觉。冻结a78、原划分/313灰图、scale100/repeat、槽0/3、生产画质及正式检测合同。18科学源未变，不追加训练、步数、搜索或测试。

## 可复查入口

- [协议](docs/PROTOCOL.md)、[数值修订001](docs/NUMERICAL_EXECUTION_REVISION_001.md)、config.json、NUMERICAL_EXECUTION_RULES.json、execution_source_freeze.json。
- [执行记录](docs/EXECUTION_RECORD.md)、[交接进度归档](docs/HANDOFF_PROGRESS_ARCHIVE_20261101.md)、[旧阶段说明归档](docs/README_PROGRESS_ARCHIVE_20261101.md)。所有故障、失败及缺失图续接来源保留。
- [完成状态](completion_status.json)、[进程退出核验](evidence/owned_process_exit_review.json)。所有关联协调器/UE已退出；active_launch仅历史，不得凭其重启。
- run_20261031_120829_UTC保存完整服务器运行；final_completion.json是最终状态，status.json是人工审计前控制器历史快照，保留不改。
- 本机交付：local_delivery_manifest.json列出范围、哈希及留在服务器的内容；evidence/local_delivery_review.json是下载后实际校验收据。服务器全部原始产物不移动、不删除。

在项目根目录执行 `python project.py status` 仅核验报告、两份审计和选定PNG并读完成状态，不分配GPU。严禁直接重跑冻结控制器；本阶段预算已耗尽。
