"""Build an evidence-bound final report only after a successful completion audit."""
from pathlib import Path
import sys
from datetime import datetime,timezone
from feedback_common import B,R,CAMERAS,PRN,PRN_SHA,sha,load,rgb,metrics,save
RUN=Path(sys.argv[1])
def f(x):return f'{x:.6f}'
def yes(x):return '是' if x else '否'
def table(headers,rows):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|',*['|'+'|'.join(str(x) for x in row)+'|' for row in rows]])
def main():
 audit=load(RUN/'development_audit.json');result=load(RUN/'development_result.json');state=load(RUN/'status.json');freeze=load(RUN/'final_texture_freeze.json');manifest=load(RUN/'run_manifest.json');gate=result['gate']
 assert audit['status']=='passed_development_requirement_audit' and audit['stop_branch_goal_completion_eligible'] and not gate['final6_gate_passed']
 assert audit['development_result_sha256']==sha(RUN/'development_result.json') and audit['run_manifest_sha256']==sha(RUN/'run_manifest.json')
 baseline=Path(manifest['baseline']);cal={x['sample_id']:x for x in load(baseline/'official_evaluation.json')['calibration']};E=state['E'];K=freeze['K']
 initial={sid:[x for x in result['initial_rows'] if x['sample_id']==sid] for sid in CAMERAS}
 first={x['sample_id']:x for x in result['feedback_first_rows']};repeat={x['sample_id']:x for x in result['feedback_confirm_rows']};control={x['sample_id']:x for x in result['control_rows']}
 initial_proxy={x['sample_id']:x for x in result['initial_proxy_rows']};proxy={x['sample_id']:x for x in result['feedback_proxy_rows']};control_proxy={x['sample_id']:x for x in result['control_proxy_rows']}
 costs=result['query_cost'];diagnostic=load(Path(load(B/'cached_diagnostic_launch.json')['output'])/'status.json')
 lines=['# UE反馈辅助纹理优化阶段最终报告','', '生成时间：'+datetime.now(timezone.utc).isoformat()+'。仅描述本独立阶段；旧8/255、粗尺度及补充响应失败结论不变。','', '## 验收结论','']
 lines.append(table(['问题','本阶段结论'],[
  ['实验流程是否完成','完成：缓存诊断、固定预算优化/控制和末图确认均完成；开发未满足最终6门槛，按停止分支结束'],
  ['真实优化是否有效',yes(gate['optimization_effective'])+'（必须通过末PNG重复确认，不能由单次接受推断）'],
  ['新增车辆类别抑制',str(gate['new_vehicle_suppression_count'])+'/3（初始两次均有车辆，末PNG两次均无匹配车辆）'],
  ['新增全类别区域清除',str(gate['new_all_class_clearance_count'])+'/3（全类区域检测消失，严格区别于误分类）'],
  ['攻击导致检测消失是否证明',yes(audit['attack_detection_disappearance_proven'])+'；损失下降本身不算攻击成功'],
  ['跨视角泛化是否验证','未验证：最终6保持封存，0张最终图；不能将开发三视角称独立验收']]))
 lines += ['',f"反馈方法共接受{state['accepted_checkpoints']}个检查点。末PNG首次/确认真实平均收益分别为{f(gate['mean_first_gain'])}/{f(gate['mean_repeat_gain'])}，固定余量E={f(E)}；确认相对初始平均下降{gate['repeat_relative_improvement']*100:.3f}%。本方法明确是**UE反馈辅助优化**，不能称不使用UE反馈的纯代理迁移。",'', '## 冻结设置与来源','', '- a78 PRN权重冻结，比例100、repeat UV、Body0/Box3材质可编辑区、几何、原生产1920×1080 MRQ/Lumen画质及检测器不变。驻留代理仅按既定距离规则选mip0或mip2，不解释为完整逐片元隐式mip/各向异性/时间重建一致。','- 开发相机固定3365/2128/1636（近/中/远），此前已检查其可见性，本阶段明确允许用于开发；最终6为1377/4010/0437/4904/3043/4161，未读取图像或评估。','- 原249训练/61验证/3监测划分及313灰图不变。新输入读取器只打开这三个开发图像集，验证原manifest及来源计划哈希；没有训练PRN、重做100轮、模型转换或UV核验。','- 两方法同一512×512 RGB PNG初始化、同K×4梯度步（每步三个开发相机等权均值）。每步归一化更新RMS≤.25/255、分量≤1/255；块内RMS≤1/255、L∞≤4/255；全程相对初始化RMS≤2/255、L∞≤8/255。无动量、随机增强、剂量或方向搜索。','- 块开始使用真实UE/Oodle BC1 mip链锚定forward，块内固定压缩残差及area下采样STE；该STE不是编码器真实导数。块末PNG重新实际编码，并对量化代理PNG和真实UE PNG使用同CPU正式评估。','- 正式loss=IoP>.6所选候选80类负log(1−p)之和+.01×IoU>.45定位项；CPU FP32/4线程，640方形letterbox，Ultralytics8.4.183；NMS conf=.25/IoU=.45。匹配车辆类truck/car/bus，区域全类IoP>.6。','- 实际执行源、配置、权重、PNG、编码mip、检测和决策哈希都在run_manifest、各worker/status、codec entry、native plan及decision中；所有已绑定方法文件审计时仍匹配原SHA。','', '## 缓存诊断与决策意义','', f"复用16张真实UE及24张对应代理图，40条旧CPU损失最大复现差={diagnostic['max_replication_abs_error']}，完成28份候选分解和16张预先固定变化互换反事实。诊断不增加UE图、不更新PRN、不打开最终6。", '', '2128下降的UE损失变化+0.194537，分类项+0.196491（其中truck +0.193745），加权定位−0.001954；候选进入/退出分类净贡献约+0.000048，固定anchor候选仍+0.194487。修正代理总变化−0.331837，truck项−0.365854。因此反向主要是保留候选类别分数连续响应，不是定位或硬选择边界主导。','', '变化互换中，UE初始基底+代理变化仍使损失上升，代理初始基底+UE变化仍使损失下降。支持初始外观差异影响检测器局部敏感性的解释；空间对应、饱和及非线性交互仍不可唯一分离，不能唯一归因于PRN或某种采样项。反事实只用于诊断，不替代真实结果或攻击成功证据。诊断到此结束，没有扩展图像一致性搜索。','']
 rows=[]
 for sid in ('0007',*CAMERAS):
  for variant in ('descent','ascent'):
   de={x['method']:x['total_delta'] for x in diagnostic['decompositions'] if x['sample_id']==sid and x['variant']==variant}
   cf={x['mode']:x['delta_from_base'] for x in diagnostic['counterfactuals'] if x['sample_id']==sid and x['variant']==variant}
   rows.append([sid,variant,f(de['actual_ue']),f(de['corrected']),f(cf['ue_base_proxy_delta']),f(cf['proxy_base_ue_delta'])])
 lines+=[table(['相机','方向','UE变化','修正代理变化','UE基底+代理变化','代理基底+UE变化'],rows),'', '## 初始化与重复余量','', '预声明B_i为两次真实初始损失平均；R_i为其一次绝对差，e_i=max(.10,3R_i)，E=max(.10,mean(e_i))。R只是一次观测重复差，不是方差或置信区间。均值真实收益必须严格大于E；每视角相对当前接受状态及初始均不得退化超过e_i，且不能让初始无检测视角新增失败。','']
 lines.append(table(['相机','初始','重复','B_i','R_i','e_i'],[[sid,*[f(x['loss']) for x in initial[sid]],f(cal[sid]['B']),f(cal[sid]['R']),f(cal[sid]['e'])] for sid in CAMERAS]))
 lines+=['', '## 所有检查点与真实UE决策','', '每个检查点均使用相同PNG得到三个开发UE图并完成正式检测、相机/驻留/材质来源检查和全景/ROI实际视觉复核；决策不使用代理分数。拒绝即保留上一接受纹理；连续两拒绝停止，最多四点。末PNG按最后接受规则在确认前冻结，不用确认结果另选纹理。','']
 rows=[]
 for d in result['all_checkpoints']:
  for x in d['rows']:
   rows.append([d['checkpoint'],x['sample_id'],f(x['A']),f(x['C']),f(x['gain_vs_current']),f(x['gain_vs_initial']),f(x['e']),'全部通过' if all(x['checks'].values()) else ','.join(k for k,v in x['checks'].items() if not v),yes(d['accepted'])])
 lines.append(table(['点','相机','当前接受A','候选C','相对A收益','相对B收益','退化限额','逐视角约束','该点接受'],rows))
 lines.append('')
 lines.append(table(['检查点','真实平均收益','固定E','接受','PNG SHA256'],[[d['checkpoint'],f(d['mean_real_gain_vs_current']),f(d['fixed_mean_margin_E']),yes(d['accepted']),d['texture_sha256']] for d in result['all_checkpoints']]))
 lines+=['','停止原因：'+('已达最多4个检查点。' if K==4 else '连续两次真实UE拒绝，按规则停止，不追加步数、剂量或训练。'),'', '## 真实收益、控制与代理差距','']
 lines.append(table(['相机','初始B','反馈首次','反馈确认','确认收益','仅代理末图','控制收益'],[[sid,f(cal[sid]['B']),f(first[sid]['loss']),f(repeat[sid]['loss']),f(cal[sid]['B']-repeat[sid]['loss']),f(control[sid]['loss']),f(cal[sid]['B']-control[sid]['loss'])] for sid in CAMERAS]))
 control_mean=sum(control[sid]['loss'] for sid in CAMERAS)/3;control_gain=gate['mean_initial_loss']-control_mean
 lines+=['',f"确认收益由近景主导：3365下降{f(cal['3365']['B']-repeat['3365']['loss'])}、2128下降{f(cal['2128']['B']-repeat['2128']['loss'])}，1636上升{f(repeat['1636']['loss']-cal['1636']['B'])}（仍在退化限额内）。不能称三个视角各自都有可靠改善。仅代理末图平均收益{f(control_gain)}，相对初始下降{100*control_gain/gate['mean_initial_loss']:.3f}%；反馈与控制的差异小于重复余量且控制没有末图重复，本次没有证明UE反馈方法相对控制有明确优势。"]
 lines+=['', '仅代理控制同初始化、同K×4梯度预算，不使用真实UE接受信息，不挑选中间纹理；其UE结果仅在最后查询一次/相机。控制未另做重复确认，因此反馈/控制小差异不能作为统计优越性证据。两者的UE查询成本不同，不能把反馈方法称零查询。','']
 lines.append(table(['相机','代理初始','反馈代理末图','代理变化','反馈真实初末平均变化','变化响应差(代理−UE)','控制代理变化','控制UE变化'],[[sid,f(initial_proxy[sid]['loss']),f(proxy[sid]['loss']),f(proxy[sid]['loss']-initial_proxy[sid]['loss']),f((first[sid]['loss']+repeat[sid]['loss'])/2-cal[sid]['B']),f((proxy[sid]['loss']-initial_proxy[sid]['loss'])-((first[sid]['loss']+repeat[sid]['loss'])/2-cal[sid]['B'])),f(control_proxy[sid]['loss']-initial_proxy[sid]['loss']),f(control[sid]['loss']-cal[sid]['B'])] for sid in CAMERAS]))
 lines+=['', '所有代理值均为对应PNG经过实际UE编码后的冻结PRN量化场景、同CPU正式检测，不使用梯度时连续近似loss替代。真实值来自该PNG的生产UE图。', '', '## 检测结果与新增成功','']
 gaterows={x['sample_id']:x for x in gate['rows']}
 lines.append(table(['相机','初始车辆匹配置信度(2次)','反馈首次/确认车辆置信度','控制车辆置信度','初始区域count','反馈首次/确认count','控制count','新增车辆抑制','新增全类清除'],[[sid,'/'.join(f(x['matched']['vehicle']) for x in initial[sid]),f(first[sid]['matched']['vehicle'])+'/'+f(repeat[sid]['matched']['vehicle']),f(control[sid]['matched']['vehicle']),'/'.join(str(x['region']['count']) for x in initial[sid]),str(first[sid]['region']['count'])+'/'+str(repeat[sid]['region']['count']),control[sid]['region']['count'],yes(gaterows[sid]['new_vehicle_suppression']),yes(gaterows[sid]['new_all_class_clearance'])] for sid in CAMERAS]))
 control_vehicle=sum(cal[sid]['initial_both_vehicle_detected'] and control[sid]['matched']['vehicle']==0 for sid in CAMERAS)
 control_clear=sum(cal[sid]['initial_both_region_nonempty'] and control[sid]['region']['count']==0 for sid in CAMERAS)
 lines+=['',f'仅代理控制的单次末图观测：新增车辆类别抑制{control_vehicle}/3，新增全类区域清除{control_clear}/3；由于没有末PNG重复，不能称重复确认的成功。','初始两次已漏检不计新增抑制；truck变car/bus仍为车辆，变其他类别而区域仍有框只能称类别变化，不能称全类检测消失。控制只报告单次末图观测，不伪造确认成功。loss下降但框仍存在只证明优化进展。逐框类别/位置/置信度、匹配及区域IoP均保留在原JSON。','', '## 计算和UE预算完整记账','']
 lines.append(table(['项目','预先上限','实际'],[['开发初始/重复图',6,6],['反馈候选图',12,3*K],['仅代理末图',3,3],['最后接受PNG确认图',3,3],['联合开发图',24,costs['joint_development_images']],['反馈方法单独计UE图',21,costs['feedback_standalone_images']],['控制单独计UE图',6,costs['control_standalone_images']],['两方法共享初始图',3,3],['新PNG实际UE编码请求',9,costs['codec_new_requests']],['每种方法梯度步数',16,4*K],['每种方法视角梯度计算',48,12*K],['最终6成对图（仅开发通过）',12,0]]))
 lines+=['',f'匹配的是优化梯度预算：各{4*K}步、{12*K}次视角前后向。反馈另有{3*(K+1)}张量化代理场景导出，控制单独计6张（初始化3+末图3），共享初始化3后联合导出{3*(K+2)}张；这些额外推理仅用于对应PNG记录和报告，不用于代理分数选纹理。不能声称两方法全部推理次数、总耗时或UE信息成本相同。','初始PNG的旧实际Oodle mip链经过逐文件校验后复用，新编码请求单列，不当作新UE图。第一次基线启动因新namespace前缀写错在导入/MRQ前失败，0图；旧现场保留，随后在读取任何新图之前另立一次技术勘误和隔离恢复计划，未改变科学阈值或交付图预算。额外失败UE启动尝试1次，未省略成本。','', '## 更新幅度与执行限制','']
 rows=[]
 for i in range(1,K+1):
  for method in ('feedback','control'):
   w=load(RUN/f'checkpoint_{i:02d}/{method}/output/status.json');q=w['quantization'];rows.append([i,method,f(q['relative_block']['rms_255']),f(q['relative_block']['max_255']),f(q['relative_initial']['rms_255']),f(q['relative_initial']['max_255']),w['physical_gpu'],f(w['cuda_peak_allocated_mib'])])
 lines.append(table(['块','方法','块内RMS(/255)','块内最大(/255)','初始RMS(/255)','初始最大(/255)','物理GPU','峰值allocated MiB'],rows))
 lines += ['', '独立GPU计算并不保证浮点/原子累加逐位一致。第一块反馈GPU3、控制GPU1有56个RGB分量的1级量化差（约.00712%分量，差异RMS .008438/255），来源记录在paired_compute_reproducibility.json；没有利用该差异搜索或选纹理。不能将所有反馈/控制末差异唯一归因为UE接受机制。','- 第二、三检查点按同一固定更新规则从相同接受基底重新计算，第三点收益.816214仅略高于E=.771725，第二点.690756未通过。两PNG并非逐位一致，不能把UE差异唯一归因于渲染波动；末PNG重复验证总体收益，不为边缘单步提供统计显著性证明。实际差异记录在checkpoint_03/paired_reproposal_comparison.json。','- 只有3个已知开发视角、一次轨迹，重复余量来自一次观测，不等于统计显著性或普适稳定性。','- 代理固定区域/背景合成和驻留尺度修正仍有外观、局部敏感性及未建模全局光照/时间重建误差，真实UE接受用于约束风险，未使这些误差消失。','- 最终6门槛未通过，保持封存；开发结果不能当作独立跨视角泛化。旧响应失败不被本结果重新解释为通过。','', '## 可复核文件','', '- 本阶段协议：`experiments/ue_feedback_20261030/docs/UE_FEEDBACK_PROTOCOL.md`与`protocol_config.json`，技术启动勘误单独保存。','- 服务器run：`'+str(RUN)+'`。','- `run_manifest.json`：冻结实际方法源码/配置/权重/几何/基线与SHA。','- `checkpoint_XX/{feedback,control}/output/`：梯度、四步记录、PNG、边界、运行环境及PRN逐tensor不变验证。','- `checkpoint_XX/*_codec/`：真实UE/Oodle请求响应、全部mip及SHA；初始复用来源在`initial_codec_entry.json`。','- 各`native/`、`control_native/`、`confirmation_native/`：每图计划/来源/纹理绑定/实际draw/显存/原图/同CPU检测/自动与实际视觉复核。','- `decision.json`：每个真实UE接受/拒绝决定；`final_texture_freeze.json`：确认前冻结的末PNG和选择链。','- `development_result.json`与`development_audit.json`：全开发结果和按目标要求逐项核验。','']
 sources={str(p):sha(p) for p in [Path(__file__),RUN/'run_manifest.json',RUN/'development_result.json',RUN/'development_audit.json',RUN/'final_texture_freeze.json',RUN/'original_baseline_preservation.json',RUN/'protected_resource_inventory_audit.json',B/'docs/UE_FEEDBACK_PROTOCOL.md',B/'docs/CACHED_LOSS_DECISION.md',PRN]}
 target=R/'docs/results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md';assert not target.exists(),'Do not overwrite a sealed report'
 target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 save(RUN/'report_provenance.json',{'report':str(target),'report_sha256':sha(target),'generator_sha256':sha(__file__),'source_bindings':sources,'final6_images_read':0,'prior_failures_preserved':True})
 print(target);print(sha(target))
if __name__=='__main__':main()
