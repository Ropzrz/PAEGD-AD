"""Complete per-target conclusions from audited18-frame evidence, no cross-view averaging."""
from pathlib import Path
import sys
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/single_view_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import load,save,sha,PRN
RUN=Path(sys.argv[1]);audit=load(RUN/'single_pair_audit.json');assert audit['status']=='passed_full_single_pair_evidence_audit';decision=load(RUN/'decision.json');groups=load(RUN/'all_native_evaluation.json')['targets'];proxy=load(RUN/'proxy_evaluation.json')['targets'];check=load(RUN/'candidate_check.json');pre=load(B/'feasibility_precheck.json');gen=load(RUN/'generate/status.json')
PAIR=('2128','1636');METRICS=('max_vehicle_candidate','max_all_candidate')
NAMES={'real_single_view_benefit_supports_joint_dilution_research':'可靠单视角真实收益，支持另立联合稀释/共享兼容性研究','evidence_insufficient_end_without_more_repeats':'证据不足，本轮结束，不补采','UE_own_progress_without_substantial_advantage_over_joint':'相对I有真实进展，未显示相对J的实质优势','proxy_primary_improvement_without_substantial_UE_gain_stop_allocation_route':'仅实际编码代理有实质强检测收益，UE未支持，停止分配路线','current_fixed_local_budget_not_supported_not_proof_of_unattackability':'当前固定局部预算未获支持，不能推出该视角不可攻击'}
def table(head,rows):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|',*['|'+'|'.join(map(str,r))+'|' for r in rows]])
def f(x):return f'{x:.6f}'
def detection(r):return str(r['region']['count'])+': '+', '.join(x['class_name']+' '+f(x['confidence']) for x in r['region']['detections'])
def main():
 text=['# 中远单视角D与冻结联合J：固定18图最终报告','',
 '本阶段实验流程完成：两个单视角候选、实际编码有限核查、全部18张真实UE及三次重复、全预算/来源/旧资源审计。每个新候选只在对应视角评价；两张PNG不能合称一张共享纹理成功，近景保持与泛化均未检验。','',
 f'权威run：`{RUN}`。S2128/S1636均从C3一次固定4步，各4次目标梯度（8新梯度）；J复用上一阶段原4步/12视角梯度的冻结PNG，**不是等总计算量对照**。原bf全局参考、单步/块/全局边界、量化、a78、U0/P0、S0/存活项权重10、mip2、比例100/repeat、编辑区、UE生产画质和正式检测合同保持。','',
 '## 逐目标结论与研究路线','']
 for sid,r in decision['targets'].items():
  v=r['metrics']['max_vehicle_candidate'];s=r['metrics']['max_all_candidate'];text += [f'**{sid}，纹理S{sid}：{NAMES[r["branch"]]}。** V/S相对I的保守收益={f(v["gains"]["I"]["lower"])}/{f(s["gains"]["I"]["lower"])}，相对J={f(v["gains"]["J"]["lower"])}/{f(s["gains"]["J"]["lower"])}；门槛T(V/S)={f(v["T"])}/{f(s["T"])}，全部主指标重复稳定={r["all_primary_repeat_stable"]}。正式新增车辆抑制={r["formal"]["new_vehicle_suppression"]}，全类区域清除={r["formal"]["new_region_suppression"]}。','']
 text += [('两个目标均无可靠单视角收益，结束当前局部更新分配实验系列，重新评估代理变化模型及局部搜索限制；不继续搜索均衡权重、堆叠正则或扩大强度。' if decision['end_current_local_allocation_series'] else '有可靠单视角证据的目标为'+','.join(decision['supported_targets_for_separate_future_protocol'])+'；仅支持为这些目标另立联合分配/共享纹理兼容性研究协议，本阶段不自动开展。'),'','上述分流不追认上一四组/均衡阶段通过。证据不足不等于证明代理方向无效；无达标收益也不能推出视角不可攻击。当前只检验固定4步及现有可行空间，不唯一识别物理根因。','',
 '## 缓存可行域核查（无新UE/反向）','',
 table(['目标','缓存D梯度RMS','L2','全局最大活动比例','投影改变分量比例','投影置零分量比例','投影步RMS×255','量化步RMS×255','投影/量化一阶导数','旧同RGB8量化代理组合下降'],[[r['sample_id'],f(r['gradient_RMS']),f(r['gradient_L2']),f(r['active_global_max_fraction']),f(r['projection_changed_fraction']),f(r['projection_zeroed_fraction']),f(r['projected_increment']['rms_255']),f(r['quantized_increment']['rms_255']),f(r['directional_derivative_projected'])+'/'+f(r['directional_derivative_quantized']),f(r['cached_RGB8_combo_drop'])] for r in pre['rows']]),'',
 '该一步只复用旧共同起点梯度/探针作核查，不是候选，不新增梯度或真实图。旧连续与量化残差STE响应保存在feasibility_precheck.json，不能称实际新PNG编码。真实新编码只对两个4步末PNG执行，编码请求另计2，MRQ前核查非零/有限与来源通过。','',
 '## 完整更新及实际纹理变化','',
 table(['目标','步','实际步RMS×255','实际步最大×255','块RMS×255','全局RMS×255','更新前组合目标'],[[r['target'],r['step'],f(r['actual_increment']['rms_255']),f(r['actual_increment']['max_255']),f(r['relative_block']['rms_255']),f(r['relative_global']['rms_255']),f(r['preupdate']['combination_objective'])] for r in audit['actual_update_rows']]),'',
 table(['纹理','块RMS×255','块最大×255','全局RMS×255','全局最大×255'],[['S'+sid,f(x['block']['rms_255']),x['block']['max_255'],f(x['global']['rms_255']),x['global']['max_255']] for sid,x in audit['dose'].items()]),'',
 '与J相同的是4步和原边界/规则，不是总梯度计算次数，也不保证实际量化RMS相等。各步实际梯度已按原内存布局及原投影/量化独立重放到相同最终PNG，未选择中间图或按UE结果补剂量。','',
 '## 连续代理、量化残差与实际编码PNG的有限变化','',
 '本表为冻结D的GPU FP32辅助前向。同RGB8场景的初始I/J和末状态分别比较；连续纹理、量化PNG残差STE、该相同PNG实际UE/Oodle mip2三层分开，不把连续导数或未编码增量当真实有效。原L0与新组合目标不同尺度，不能跨列比优劣；这些代理量不用于UE验收。','']
 response=[]
 for sid in PAIR:
  c=check['targets'][sid]
  for label,values in [('I实际编码RGB8',c['initial_RGB8']['RGB8_combination_metrics']),('4步连续场景',c['continuous_endpoint']['continuous_scene_metrics']),('4步连续纹理RGB8场景',c['continuous_endpoint']['RGB8_scene_metrics']),('同末PNG初始编码残差STE',c['quantized_initial_residual_endpoint']['RGB8_scene_metrics']),('同末PNG实际编码RGB8',c['actual_encoded_RGB8']['RGB8_combination_metrics'])]:response.append([sid,label,f(values['original_loss']),f(values['combination_objective']),f(values['V']),f(values['S'])])
 text += [table(['目标','前向层','原L0','D组合目标','V','S'],response),'',
 '下表代理和真实UE正式指标全部用同CPU FP32/4线程/640方形letterbox/YOLOv8x及Ultralytics8.4.183。V/S取所有当前IoP>.6 raw候选的车辆/全类最大概率，不限于训练S0；NMS conf=.25、IoU=.45，车辆匹配IoU≥.5，全部区域IoP>.6。匹配车辆列是置信度；区域列保留所有类别及其置信度，错分或框数变化不等于检测消失。','',
 '## 所有对应视角CPU观测（不平均两视角）','',
 '[全部18图重复主指标图](../../experiments/single_view_20261030/evidence/single_pair_repeats.png)：S2128和S1636是不同PNG，点/误差棒为全部观测与极差，不是置信区间。','']
 observations=[]
 for sid in PAIR:
  for group in ['I','J','S']:
   name='S'+sid if group=='S' else group
   for row in groups[sid][group]:observations.append([sid,name,'UE '+str(row['repeat']),f(row['loss']),f(row['max_vehicle_candidate']),f(row['max_all_candidate']),f(row['matched']['vehicle']),detection(row)])
   r=proxy[sid][group];observations.append([sid,name,'同PNG代理',f(r['loss']),f(r['max_vehicle_candidate']),f(r['max_all_candidate']),f(r['matched']['vehicle']),detection(r)])
 text += [table(['视角','纹理','观测','原L0','V','S','正式匹配车辆','全部区域检测'],observations),'',
 '## 事前主指标、保守比较与波动覆盖','',
 '每目标独立e=max(.01,3×本轮I极差)、T=max(.03,e)；I/J/S三次极差均≤e，V/S均满足相对I和J的保守收益>T才通过。收益下界=min(参考)−max(S)，上界=max(参考)−min(S)，均值辅助。收益区间与[−e,e]相交即该比较仍被波动覆盖；重复不稳或必需比较被覆盖时，证据不足，不补采。','',
 table(['目标','指标','e/T','I/J/S极差','全部稳定','对I下界/上界/均值','对J下界/上界/均值','实质收益通过'],[[sid,key,f(m['e'])+'/'+f(m['T']),'/'.join(f(m['ranges'][g]) for g in ['I','J','S']),m['all_stable'],'/'.join(f(m['gains']['I'][k]) for k in ['lower','upper','mean']),'/'.join(f(m['gains']['J'][k]) for k in ['lower','upper','mean']),m['substantial_vs_both']] for sid,r in decision['targets'].items() for key,m in r['metrics'].items()]),'',
 table(['目标','波动覆盖项','实际编码代理强检测实质收益','正式新增车辆/区域清除','实际分流'],[[sid,', '.join(r['comparisons_covered_by_margin']) or '无',r['proxy_encoded_primary_substantial_vs_I_and_J'],str(r['formal']['new_vehicle_suppression'])+'/'+str(r['formal']['new_region_suppression']),NAMES[r['branch']]] for sid,r in decision['targets'].items()]),'',
 '实际编码代理“实质收益”也按V/S相对I和J均下降>.03定义；组合loss下降单列，不能偷换成该强检测标准。连续代理若改善而真实编码代理减弱，只能提示量化/编码/有限近似链上的限制，不能单独证明真实梯度无效。','',
 '## 原总损失仅辅助','',
 table(['目标','纹理','三次L0','极差','均值','相对I均值下降','相对J均值下降'],[[sid,'S'+sid if group=='S' else group,', '.join(f(v) for v in m['values']),f(m['range']),f(sum(m['values'])/3),f(sum(r['loss_auxiliary']['I']['values'])/3-sum(m['values'])/3),f(sum(r['loss_auxiliary']['J']['values'])/3-sum(m['values'])/3)] for sid,r in decision['targets'].items() for group,m in r['loss_auxiliary'].items()]),'',
 '本轮L0为辅助在任何新UE前已冻结，不据此豁免新主指标，也不追认旧协议的loss重复失败通过。三次只是有限观测，极差不是方差/置信区间；不声称统计显著性或普遍优越性。','',
 '## 完成、成功与后续边界','',
 '实验完成：是。单视角优化有效：逐目标按上述完整主门槛判断。正式检测消失：逐目标列出，不用分类改变或总loss下降替代。共享纹理成功：未验证；近景保持：未验证；泛化成功：未检验。两个S是不同PNG，不合并成一个多视角攻击。','',
 '本阶段到此结束，没有自动60步、扩幅、PRN训练、其他均衡权重/算法或补确认。下一路线只按已冻结分流记录，任何共享兼容性或攻击强度实验必须另立协议。最终6（1377/4010/0437/4904/3043/4161）始终封存。','',
 f'原249训练/61验证/3监测、313灰图、模型、旧PNG和失败保留；{audit["protected_files_verified"]}个原保护文件设备/inode/字节数/mtime及关键SHA核验通过。全部18图实际全景/ROI视觉复核、生产profile、姿态、尾10帧mip2与材质绑定通过。完整原图/梯度/mip/引擎日志在服务器，机内副本不替代服务器权重。','',
 '## 来源SHA','',table(['对象','SHA256'],[[str(p),sha(p)] for p in [B/'docs/PROTOCOL.md',B/'experiment_freeze.json',B/'feasibility_precheck.json',RUN/'all_png_freeze.json',RUN/'generate/status.json',RUN/'candidate_check.json',RUN/'proxy_evaluation.json',RUN/'all_native_evaluation.json',RUN/'decision.json',RUN/'single_pair_audit.json',PRN,R/'yolov8x.pt']]+[['S'+sid,x['texture_sha256']] for sid,x in gen['targets'].items()]),'']
 report=R/'docs/results/SINGLE_VIEW_PAIR_FINAL_REPORT_20261030.md';assert not report.exists();report.write_text('\n'.join(text),encoding='utf-8')
 requirements=[(1,'Cached feasibility/finite response and actual encodedPNG checks before newMRQ',B/'feasibility_precheck.json',RUN/'candidate_check.json'),(2,'Two single4-step own-target candidates,4+4 vs historicalJ12; frozen bounds/global reference/no search',RUN/'generate/status.json',RUN/'all_png_freeze.json'),(3,'Exact18 balanced-order corresponding-only real images,3 repeats without extra sampling',RUN/'all_native_evaluation.json',RUN/'single_pair_audit.json'),(4,'Per-target primary conservative I/J comparisons, uncertainty/formal regional detection and explicit routing',RUN/'decision.json',report),(5,'Conditional future direction only, no automatic strength/training/weight search or retrospective approval',RUN/'decision.json',B/'docs/PROTOCOL.md'),(6,'No final6 or near/shared claims, original inputs/failures preserved with full source provenance',RUN/'single_pair_audit.json',B/'experiment_freeze.json')]
 goal={'status':'passed_full_six_requirement_single_pair_goal_audit','requirements':[{'id':i,'requirement':name,'status':'proven_complete','evidence_sha256':{str(a):sha(a),str(b):sha(b)}} for i,name,a,b in requirements],'source_sha256':sha(__file__),'report':str(report),'report_sha256':sha(report),'single_pair_audit_sha256':sha(RUN/'single_pair_audit.json'),'experiment_completed':True,'supported_targets':decision['supported_targets_for_separate_future_protocol'],'new_UE_images':18,'near_UE_images':0,'final6_images_read':0,'shared_texture_success_claim_allowed':False,'generalization_tested':False};(B/'evidence').mkdir(exist_ok=True);save(B/'evidence/goal_completion_audit.json',goal)
 completion={'status':'completed18_single_pair_experiment_and_full_audits','run_dir':str(RUN),'report':str(report),'report_sha256':sha(report),'goal_audit_sha256':sha(B/'evidence/goal_completion_audit.json'),'experiment_completed':True,'target_routes':{sid:r['branch'] for sid,r in decision['targets'].items()},'supported_targets':decision['supported_targets_for_separate_future_protocol'],'end_current_local_allocation_series':decision['end_current_local_allocation_series'],'new_UE_images':18,'new_target_gradients':8,'J_historical_joint_gradients':12,'shared_texture_success_claim_allowed':False,'near_preservation_claim_allowed':False,'generalization_tested':False,'automatic_expansion_allowed':False,'final6_allowed':False,'pending_tasks':[]};save(B/'completion_status.json',completion);save(RUN/'report_provenance.json',{'report':str(report),'report_sha256':sha(report),'source_sha256':sha(__file__),'single_pair_audit_sha256':sha(RUN/'single_pair_audit.json')});print(completion)
if __name__=='__main__':main()
