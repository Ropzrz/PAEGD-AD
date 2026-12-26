# 7张保留、仅补0434的技术续接

2026-11-02，目标仍活动。当前入口以stage_launch.json/stage_status及实际PID为准，不重启历史PID。

## 已核实故障

run `attack_20261102_070923_UTC` 的监督2426739完成前7张后，最后0434_I_r2的UE2438280发生 `Out of memory on Vulkan; MemoryTypeIndex=5, AllocSize=1.000MB`，不是前一run的命名空间问题。原stage2426075和该UE/监督均已终止。驱动的`gpu_error:false`只因旧字符串分类未覆盖此措辞，不能据此声称无显存故障；原状态不修改，解释单列。

该卡为物理GPU3，准入时空闲24114MiB且无外部PID。原始memory.jsonl显示新外部PID2439064出现，增长14522MiB；2026-11-02T07:23:10.896063+00:00时UE占9589MiB、全卡占24125MiB、仅余2MiB。UE因分配失败自然终止，并非我们按外部进程主动让出。未干预外部任务。0434无原生PNG输出；7张完成图保留原路径，旧失败日志/plan/receipts不覆盖。

## 严格复用7张

`recovery/recover_baseline_prefix.py`已实际执行CPU核验，输出 `data/baseline7_partial_recovery_review.json`：验证原失败plan的确切前7 jobs、原生完成result和原plan SHA、生产profile/cvars、实际PNG/材质绑定/0和3槽/sRGB/repeat/不保存资产、最后10 draw的1920×1080姿态与纹理驻留、post-draw格式和几何来源。7张原始PNG及各原始receipt保持原文，明确为失败8-job计划的成功前缀，未伪装原计划完成。

新恢复只请求冻结schedule索引7的0434_I_r2，并使用相同I PNG及原生产配置。成功后将7条原始证据与1条新证据在独立aggregate JSON汇总，整体同阶段新增8，不将7张计成旧阶段24基线或新重复采集。后续游标从8继续，完整160目标、2560攻击与所有科学设置均不变。

原攻击执行冻结 `attack_source_freeze.json` SHA `ebd1c2f0d35b11d942ac9902b60b336782ed9e13eed6d0e2c189718ea65a3937` 保持原样。恢复协调器由冻结父源码明确派生，只改变基线函数和增加恢复源核验；派生关系及逐文件绑定另存recovery/controller_derivation.json、baseline_resume_source_freeze.json（SHA `a6c46268f95a005270305d00418e28576c57d61ea7f4f44b02323510fb54eb84`）。不改变PRN/校正器、唯一纹理起点、Adam、损失、STE、四检查点、唯一选择/确认、新16名单与验收规则。

恢复首次启动2442356在main之前因缺少B/code模块路径退出，零新图/零更新。源码冻结不变，仅为新进程明确设置PYTHONPATH=B/code；原启动/日志保存data/history/recovery_import_environment_failure_20261102。当前恢复协调器PID2443145，run `attack_resume_20261102_072821_UTC`，日志data/attack_resume_modulepath_worker.log，独立session/断stdin，不依赖SSH或本机开机。使用原同一准入守卫等待空闲卡；无空闲时不会盲目启动UE、不占位计算、不干预他人。

## 下一步和成本口径

完成缺失1张后须实际审查全部32张BF/I重复基线（24此前已有＋本阶段8），门禁通过后才启动唯一2560更新。原6000共享训练与模型选择均已完成，绝不重启。最终16仍未打开。

本阶段当前成功新增原生PNG为7；还有1张基线和后续152张目标待完成。新增成功图上限仍160；另明确计入两次原生技术失败启动（首namespace守卫、此次0434 OOM），不能把失败启动成本隐藏或称162张成功图。若不再发生技术故障，完整原生启动次数为162、成功图160，仍低于用户200规划上限；入口Python导入失败单独记CPU启动失败，不冒充UE图。
