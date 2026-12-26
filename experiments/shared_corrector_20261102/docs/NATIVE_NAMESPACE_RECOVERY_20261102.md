# 原生回放命名空间技术修复

## 原因与保存范围

上一协调器2421643及原生监督2422351均已终止；唯一UE2422950在4354_BF_r2发生Python回放守卫错误，随后ScriptErrorsAreFatal呈现SIGSEGV/-11。原始engine.log第1613–1618行指出：`Replay import must use a dedicated new namespace`。此时GPU3准入空闲约24GB，无GPU错误证据；没有进入原生MRQ，没有生成场景PNG，0纹理更新，不能解释为UE显存故障或一次失败攻击结果。

失败run `attack_20261102_070519_UTC`完整保留；其plan/status/request/launch/engine/stdout/memory等证据不覆盖。失败冻结源、launch、stage_status和修改前源码另存 `data/history/native_namespace_failure_20261102`。此前导入故障及布尔检查故障的历史同样保留。科学训练、模型选择、代理前向/STE/损失/纹理起点/变换清单不变；不重新初始化、重训或重做VJP。

## 最小修复与实际检查

未修改旧生产原生驱动及其守卫。共享包装器瞬态纹理namespace改为原守卫要求的 `/Game/TACOReplay/LitAttackTransient_SharedCorrector_...`。尚未创建的新16隔离序列/材质namespace改为 `/Game/TACOReplay/LitGrayNativeSharedCorrector_20261102_Test`，继续符合原专用灰材质范围，只保存新资产，不保存原地图或车辆。

CPU合同复核真实导入共享及旧原生模块，并从实际旧replay源码AST取出命名空间和材质守卫表达式，求值检查新瞬态路径、新测试两个材质以及8开发源材质全部通过；没有放宽守卫或只依靠语法编译。160准确图清单顺序、2560更新、24旧基线SHA、8源manifest/材质槽、20起始编码mip再次核验通过。此检查没有UE场景图、模型调用或测试RGB/灰/深度读取，不能替代真实原生运行。

## 接续

在确定旧所有进程已终止、无场景PNG/无纹理更新后，重新封存执行代码绑定。当前脱离SSH协调器PID2426075，run `attack_20261102_070923_UTC`，相同8缺失基线清单起步；首次失败请求计入技术启动失败账，不伪装成新增图、不额外扩充160预算。当前训练仍累计同一次6000，攻击仍累计0/2560，新测试门禁关闭。

后续读取当前stage_status和子原生status并核实实际PID，不依据本文快照重启。基线原生返回合同通过后，还须实际审查32张BF/I重复图才写入baseline_native_actual_QA；该门禁不自动通过，也不按检测效果筛除视角。完整目标仍未完成。
