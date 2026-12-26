# 驻留mip修正：开发图像响应改善，有限下降前置条件失败

本分支按事前SAMPLING_DRAW_RESPONSE_PROTOCOL_20261030.md停止，未生成F16真实UE图、未运行60步、未打开最终6。不能将该结果说成UE有限方向一致/不一致已测，也不能说攻击迁移已验证。完整目标中的独立真实UE有限响应证据仍缺失；这里只完成开发定位、单因素实现和有限方向前置拒绝。

## 实际完成

D3已在GPU1完成，三张原1920×1080逐一查看、最后32视图origin与原相机metadata逐项<1e-5。近4386实际最高驻留mip0/RHI512/10级，中0007、远1532是mip2/RHI128/8级；均view bias约−.3。不能把平台10级或Entry64×64当作车辆实际使用证据。逐片元选mip仍未测。

冻结a78的独立驻留分支只改输入基础mip，不叠加颜色/implicit footprint LOD/aniso/bias/纹理模糊/网络/损失。3开发相机4既有变化对×两路径×PRN前后×四频带=64行实际完成，ROOT/sampling_response_branch/resident_runs/20261030_044544_UTC/review.json。原v1因observed变量覆盖失败保留；v2仅映射变量改名，未改方法。自由变化的PRN后完整图像响应：

| 相机 | 原cos / relL2 | 驻留mip cos / relL2 |
|---|---|---|
| 4386近 | .8502 / .5535 | .8502 / .5535 |
| 0007中 | .1881 / 1.1076 | .8482 / .5692 |
| 1532远 | .2836 / 1.3377 | .8955 / .4859 |

据此在独立响应计算前冻结规则：<1000用mip0，其他用mip2。它是开发集尺度假设，尚不能证明对其他相机或所有PNG流送驻留正确。RESIDENT_METHOD_FREEZE_20261030.md完整记录。旧sigma8拒绝保留，不重新放行旧方案。

## 固定有限方向结果

GPU1单次梯度生成2950823完成四相机8个PNG，迭代优化0步。backward为area池化STE，不是真实UE编码器导数。实际量化RMS8/255且最大32/255，未改剂量或重选方向。后续2954156/2954588/2954589实际完成9个PNG的UE Oodle完整10级编码与24张冻结PRN场景，所有进程自然结束。anchor全部10级编码载荷与原缓存相同。

ROOT/sampling_response_branch/finite_response/20261030_044848_UTC/codec_proxy_status.json实际为rejected_proxy_finite_direction_stop_no_native_or_attack。predictions.json SHA35d936cdf15cfa91a7f59990a7de28d9afd46851a2f68f031a2fd8e9b4a9a2c5。

| 相机 | 用途 | 下降PNG实际代理loss变化 | 上升PNG实际代理loss变化 | 双向前置门槛 |
|---|---|---:|---:|---|
| 0007 | 开发 | +3.045742 | +8.257183 | 失败 |
| 0491 | 独立响应近 | +13.140121 | +4.669159 | 失败 |
| 3146 | 独立响应中 | +0.698351 | −0.790310 | 失败 |
| 1272 | 独立响应远 | +1.221106 | +0.799938 | 失败 |

这里loss是相同实际编码PNG经冻结修正代理生成、再量化至场景PNG后的GPU1检测loss；不是UE图的loss，不是CPU最终成对检测。固定门槛要求下降<−.1、上升>+.1，各相机均失败。因此按原协议不进入F，不新做真实UE重复图，也不扩大纹理/预算或更新PRN。

## 拒绝来源核查与局限

finite_rejection_audit_v2.json实际完成，SHA27ec34d50b5ba64e3e9898e88ef2d0c5fd3c91550da20da6e87632ef72c5b856。v1含未生效的reserved检查，原源码/输出保留；v2明确检查保留视角状态、原split/灰manifest/a78哈希、24个scene/input/mask文件以及无F目录，不沿用无效检查。此次核查0新图/0GPU。

8个PNG的gradient dot PNG delta均符合设计正负；将实际编码mip变化经声明STE提升回512后，gradient dot仍保留相同正负。因此现有证据**不支持简单归因于编码把方向符号翻转**。但实际有限loss全部下降失败，说明当前有限步与局部STE导数不能保证该预算下的损失方向；可能含非线性、分支/候选变化和STE偏差，不能据这些内积唯一归因PRN。anchor连续场景到量化PNG的loss差约−.0954/−.0597/+.3187/−.0056，也显式保留，不能当所有场景量化损失完全相同。

原249/61/3计划SHA d5fba4cb581303ae89cb9f7400cba5d129b723912776f6be2689fd5645448567、313灰manifest SHA6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470、a78及旧sigma8拒绝SHA52ced9fd12d0514bc355547a2dc1a1e0fe93db60ae4f4b7b2f53e5da6c2def24均实际核对未变。codecs/PNG/方法/权重/源码SHA完整保留。

预算实际D3/F0，共3新MRQ；其余16不因前置失败而擅自消耗。prepare_finite_native.py和evaluate_finite_response.py是未执行入口，不能当真实验证结果。没有新的UE有限响应、同PNG重复波动、真实UE有限loss方向或独立攻击泛化数据。下一项缺少的关键证据是合法的代理有限下降变化及其真实UE配对响应；当前固定剂量/方向分支已停止，不允许事后改步长/阈值重新放行。完整目标没有据此标记达成。
