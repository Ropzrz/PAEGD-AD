"""Audit actual27 frames, frozen two-arm math and all views before final report/completion."""
import sys,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';PRE=R/'experiments/survival_anchor_20261030';B=R/'experiments/view_allocation_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import sha,load,save,rgb,metrics,projected_step,bounded_quantize,check_bounds,PRN,PRN_SHA,CAMERAS
from allocation_math import aggregate
from allocation_gates import evaluate
RUN=Path(sys.argv[1]);checks=[]
def require(name,condition,evidence):
 checks.append({'requirement':name,'passed':bool(condition),'evidence':str(evidence)});assert condition,name
def bindings(items):
 for p,h in items.items():assert sha(p)==h,p
def same_metadata(a,b):
 if isinstance(a,dict):return set(a)==set(b) and all(same_metadata(a[k],b[k]) for k in a)
 if isinstance(a,(int,float)):return bool(np.isclose(a,b,rtol=1e-12,atol=1e-15))
 return a==b
def visual(folder):
 p=load(folder/'plan.json');s=load(folder/'status.json');e=load(folder/'official_evaluation.json');c=load(folder/'contract_review.json');v=load(folder/'visual_review.json')
 assert s['status']=='completed_awaiting_quality_and_memory_review' and len(s['results'])==len(p['jobs'])==len(e['rows'])==len(c['rows'])==3
 assert e['plan_sha256']==s['plan_sha256']==c['plan_sha256']==v['plan_sha256']==sha(folder/'plan.json');assert v['status']=='passed' and v['panel_sha256']==c['panel_sha256']==sha(c['panel']) and v['reviewed_png_sha256']=={r['label']:r['png_sha256'] for r in c['rows']}
 assert p['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
 for r in e['rows']:
  assert r['sample_id'] in CAMERAS and sha(r['png'])==r['png_sha256'];j=next(j for j in p['jobs'] if j['label']==r['label']);assert r['texture_sha256']==j['texture_replay']['png_sha256']==sha(j['texture_replay']['png'])
 return e
def table(head,rows):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|',*['|'+'|'.join(map(str,r))+'|' for r in rows]])
def f(x):return f'{x:.6f}'
def main():
 s=load(RUN/'status.json');freeze=load(B/'experiment_freeze.json');pngs=load(RUN/'all_png_freeze.json');g=load(RUN/'generate/status.json');prediction=load(RUN/'predict/status.json');cfg=load(PRE/'frozen/config.json')
 require('Both fixed arms and all27 real UE frames reached terminal evaluation',s['status']=='completed27_primary_cross_distance_evaluation_pending_audit',RUN/'status.json');bindings(freeze['source_bindings']);bindings(g['source_bindings']);bindings(prediction['source_bindings'])
 require('D contracts, unchanged PRN state and before-UE source/method freeze',sha(PRN)==PRN_SHA and g['checkpoint_state_unchanged'] and prediction['checkpoint_state_unchanged'] and freeze['new_UE_images_at_freeze']==0 and freeze['branch']=='bounded_scale_normalization' and not freeze['single_view_UE_branch_allowed'],B/'experiment_freeze.json')
 tests=load(B/'tests.json');require('All10 relevant normalization and strict primary gate tests passed before newUE',sum(x['tests'] for x in tests)==10 and all(x['returncode']==0 and sha(B/'code'/x['name'])==x['source_sha256'] for x in tests),B/'tests.json')
 dpath=Path(load(B/'diagnostic_active_launch.json')['output']);d=load(dpath/'diagnostic/status.json');invalid=Path(load(B/'diagnostic_launch.json')['output']);bad=load(invalid/'diagnostic/status.json');bindings(load(dpath/'source_freeze.json')['source_bindings'])
 for path,h in load(invalid/'source_freeze.json')['source_bindings'].items():
  snapshot=invalid/'source_at_technical_stop'/Path(path).name;assert sha(snapshot if snapshot.exists() else path)==h
 require('Actual D combination diagnosis at2 fixed states, noUE; invalid technical attempt and branch revision disclosed',d['status']=='completed_bounded_d_combination_gradient_diagnosis' and d['fresh_gradients']==6 and d['finite_scene_probes']==24 and d['new_UE_images']==d['prn_updates']==d['final6_images_read']==0 and bad['fresh_gradients']==6 and bad['finite_scene_probes']==12 and (invalid/'source_at_technical_stop').is_dir() and freeze['diagnostic_internal_selector_override_disclosed'] and (B/'docs/BRANCH_DECISION.md').is_file(),dpath/'diagnostic/status.json')
 base=rgb(cfg['initial_png']).astype(float);origin=rgb(cfg['global_reference_png']).astype(float);dose={};gradrows=[]
 for group in ['J','N']:
  x=g['groups'][group];t=base.copy();assert len(x['steps'])==4 and x['gradient_view_evaluations']==12 and x['initial_sha256']==cfg['initial_sha256'] and set(x['initial_identity'])==set(CAMERAS) and all(x['initial_identity'].values())
  for step in x['steps']:
   gs={}
   for sid,row in step['views'].items():assert sha(row['gradient_file'])==row['gradient_sha256'];gs[sid]=np.load(row['gradient_file'])
   expected,meta=aggregate(gs,group=='N');assert same_metadata(meta,{k:v for k,v in step['aggregation'].items() if k!='fp32_aggregation_max_error_vs_float64'});assert sha(step['gradient_file'])==step['gradient_sha256'];actual=np.load(step['gradient_file'])
   # Bound FP32 scale/divide/add roundoff by sum of operand magnitudes, including cancellation.
   magnitude=sum(np.abs(gs[k].astype(float)*meta['scales'][k]) for k in CAMERAS)/3;bound=8*np.finfo(np.float32).eps*magnitude+1e-12;assert np.all(np.abs(expected-actual)<=bound)
   t,details=projected_step(t,actual,base,origin);assert all(abs(details['relative_initial'][k]-step['relative_initial'][k])<1e-7 for k in ['rms_255','max_255'])
   for sid in CAMERAS:gradrows.append([group,step['step'],sid,meta['view_RMS'][sid],meta['scales'][sid],meta['normalized_RMS'][sid],meta['aggregate_projection_shares'][sid]])
  a,q=bounded_quantize(t,base,origin);assert np.array_equal(a,rgb(x['texture_png'])) and check_bounds(a,base,origin) and sha(x['texture_png'])==x['texture_sha256']==pngs['groups'][group]['sha256'];dose[group]={'block':metrics(a,base),'global':metrics(a,origin),'quantization':q}
  for sid,ref in x['references'].items():assert sha(ref['file'])==ref['sha256'] and sid in CAMERAS
 require('Exactly4 steps/12 view gradients each, bounded normalization and actual feasible/quantized PNG independently reproduced',set(g['groups'])=={'J','N'} and set(prediction['groups'])=={'J','N'},RUN/'generate/status.json')
 order=freeze['sampling_order'];actualgroups={'I':[],'J':[],'N':[]};frames=[];folds=s['native_folders']
 for repeat in [1,2,3]:
  for group in ['I','J','N']:
   key=f'r{repeat}_{group}';folder=Path(folds[key]);e=visual(folder);assert (RUN/'all_png_freeze.json').stat().st_mtime_ns<(folder/'plan.json').stat().st_mtime_ns
   for row in e['rows']:
    assert row['texture_sha256']==pngs['groups'][group]['sha256'];frames.append(row);actualgroups[group].append({**row,'repeat':repeat,'method':group})
 require('All27 new images in exact predeclared3round I-J-N order; no unused extra scientific branch',len(folds)==9 and len(frames)==len(list(RUN.glob('native_*/images/**/*.png')))==s['new_UE_images']==27 and [[r['repeat'],r['method'],r['sample_id']] for repeat in [1,2,3] for group in ['I','J','N'] for r in actualgroups[group] if r['repeat']==repeat]==order,RUN/'all_native_evaluation.json')
 assert actualgroups==load(RUN/'all_native_evaluation.json')['groups'];decision=evaluate(actualgroups);require('All-view/texture primary repeats, conservative mid/far own+relative benefit and near regression rules recomputed',decision==load(RUN/'decision.json') and decision['loss_auxiliary_not_acceptance'],RUN/'decision.json')
 proxy=load(RUN/'proxy_evaluation.json')['groups']
 for group in ['J','N']:
  assert len(proxy[group])==3
  for row in proxy[group]:assert row['texture_sha256']==pngs['groups'][group]['sha256'] and sha(row['png'])==row['png_sha256'] and row['sample_id'] in CAMERAS
 previous=Path(load(PRE/'experiment_launch.json')['output']);oldgenerated=load(previous/'generate/status.json');oldbaseline=load(Path(load(PRE/'baseline_launch.json')['output'])/'status.json')
 for sid in CAMERAS:
  mask=oldgenerated['editable_masks'][sid];assert sha(mask['file'])==mask['sha256'];outside=~np.load(mask['file'])[0,0].astype(bool);native=oldbaseline['results'][sid+'_initial'];assert sha(native['png'])==native['sha256']
  with Image.open(native['png']) as im:u=np.array(im.convert('RGB'))
  for group in ['J','N']:
   row=next(x for x in proxy[group] if x['sample_id']==sid)
   with Image.open(row['png']) as im:pixels=np.array(im.convert('RGB'))
   assert np.array_equal(pixels[outside],u[outside])
 require('Both new anchored proxy PNGs retain original editable region and exact noneditable U0 RGB8 pixels',True,RUN/'proxy_evaluation.json')
 requests=0
 for file in set(load(RUN/'codec_entries.json')['entries'].values()):
  e=load(file);assert sha(e['response'])==e['response_sha256'] and len(e['mips'])==10 and e['encoder']=='UE5 Oodle Texture' and e['oodle_rdo']==0 and e['oodle_effort']==20
  for mip in e['mips']:assert sha(mip['file'])==mip['sha256']
  if Path(file).is_relative_to(RUN):requests+=e['actual_new_requests']
 require('SamePNG actual codec and official CPU proxy/UE results; <=2 new coding requests',requests==s['new_codec_requests']<=2,RUN/'codec_entries.json')
 oldrun=OLD/'run_20261030_080549_UTC';preserved=load(oldrun/'original_baseline_preservation.json');resources=load(oldrun/'protected_resource_inventory_audit.json');inventory=R/'archive/cleanup_20261030/original_inventory.json';assert sha(inventory)==resources['original_inventory_sha256'];count=0
 for name,row in preserved['files'].items():assert sha(R/name)==row['sha256']
 for row in load(inventory):
  if row['old'].split('/')[0] not in {'MovieRenders','images','Truck','material_alignment','ue_transfer','prn_region_adapt','prn_weights_paperloss100_tmux'}:continue
  stat=(R/row['old']).stat();assert (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)==(row['device'],row['inode'],row['bytes'],row['mtime_ns']);count+=1
 require('313gray/249-61-3, original weights/geometry/resources and prior failed conclusions unchanged',count==resources['files_checked'] and preserved['source_role_counts']=={'train':249,'validation':61,'monitored':3} and sha(R/'docs/results/SURVIVAL_ANCHOR_FACTORIAL_FINAL_REPORT_20261030.md')=='4d9ae75b50b3582897e9146e16d24517ec5fff0fd31e5a57872150228d517dec',inventory)
 require('No PRN training, final6 content or automatic attack-strength experiment',s['prn_updates']==s['final6_images_read']==g['prn_updates']==prediction['prn_updates']==0 and not decision['automatic_expansion_allowed'] and not decision['final6_allowed'],RUN/'status.json')
 for worker in [g,prediction]:
  for file in worker['source_bindings']:
   if str(R/'MovieRenders')+'/' in file:assert Path(file).relative_to(R/'MovieRenders').parts[0] in CAMERAS
 audit={'status':'passed_full_allocation_evidence_audit','created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(__file__),'checks':checks,'native_frames':frames,'decision':decision,'dose':dose,'gradient_allocation_rows':gradrows,'protected_files_verified':count,'new_UE_images':27,'codec_new_requests':requests,'valid_diagnostic_gradients':6,'technical_invalid_diagnostic_gradients':6,'single_view_UE_experiment_executed':False,'branch_revision_disclosed':True,'final6_images_read':0};save(RUN/'allocation_audit.json',audit)
 write_report(s,audit,actualgroups,proxy)
def write_report(s,audit,groups,proxy):
 decision=audit['decision'];text=['# D组合跨视角有界尺度均衡：固定预算最终报告','',
 '实验流程已完成，27张真实UE图及全部来源/更新/逐视角验收已审计。'+('有界均衡通过本轮中远主指标和全部重复/退化规则。' if decision['balance_supported'] else '有界均衡未通过本轮全部中远主指标、重复和退化规则，不扩步、不搜索权重或追加其他分支。')+'仅有置信度下降不能称攻击成功；最终泛化未检验。','',
 f'服务器权威run：`{RUN}`。原等权D为J、有界尺度均衡D为N，共同C3起点为I。两组各4步/12次视角梯度，全部最终PNG在任何本轮新UE图前封存。固定3轮I→J→N，每组依3365→2128→1636，27图；实际新编码{audit["codec_new_requests"]}次。未训练PRN、未扩纹理边界、未打开最终6。','',
 '## D组合诊断与唯一机制','',
 'D组合起点近景/中景/远景投影份额87.49%/11.86%/.65%；旧D处94.91%/4.95%/.14%，方向近乎正交。中远自身量化一步在两个状态均显著降低组合代理目标，梯度有限非零，投影保留约.99047–1；不能将旧原loss的99%贡献直接套用。完整范数、cos、导数及实际投影/量化见[D诊断](../../experiments/view_allocation_20261030/docs/D_GRADIENT_DIAGNOSTIC_RESULT.md)。','',
 '分析规则修订完整披露：初始内置共同起点范数比≥3条件未触发（实测2.744），其false/single_view字段原样保留；旧D处4.413倍。综合用户要求的两个状态连续证据，任何新UE前公开选定唯一均衡分支；不伪称该修订在诊断前预声明。没有执行中远单视角真实UE分支。技术算子结合顺序错误的6梯度/12探针保留，修正后6有效梯度/24探针独立执行，不参与候选选择。见[分支决策](../../experiments/view_allocation_20261030/docs/BRANCH_DECISION.md)及[技术修正](../../experiments/view_allocation_20261030/docs/TECHNICAL_CORRECTION.md)。','',
 'N每步以r*=median(RMS(g_i))为目标，scale=clip(r*/max(RMS(g_i),1e-6),1/64,8)，再三视角等权聚合；J保持原FP32等权求和。无PCGrad、最差视角loss、平滑、低频或其他正则。放大上限8、衰减上限64，异常停止，无搜索。a78、原S0/存活项权重10、原U0/P0锚定、mip0/2/2、比例100/repeat、可编辑区域、生产profile及检测合同不变。原全局参考仍bf，没有把C3或末D重置为全局参考。','',
 '本轮新UE前明确V/S为主、原L0为辅助，所有loss重复单独报告。这不追认上一四组阶段的2128原loss重复失败通过。协议与代码/权重/PNG来源见[本轮冻结协议](../../experiments/view_allocation_20261030/docs/UE_PROTOCOL.md)和experiment_freeze.json。','',
 '原等权J与旧D的首步联合梯度cos=.9999999999997469、相对RMS误差约7.14e-7；最终PNG仅1个颜色分量相差1/255，整图差异RMS约.001128/255。不能声称跨进程逐位数值相同；本轮J全3次都绑定同一新冻结PNG，不混用旧D图。来源见baseline_replication.json。','',
 '## 两组实际梯度分配','',table(['组','步','视角','原梯度RMS','缩放','缩放后RMS','联合投影份额'],[[g,step,sid,f(r),f(a),f(n),f(share)] for g,step,sid,r,a,n,share in audit['gradient_allocation_rows']]),'',
 '## 全部同PNG代理与真实UE指标','',
 '[全部重复主指标图](../../experiments/view_allocation_20261030/evidence/confidence_repeats.png)：点及误差棒显示全部三次观测与极差，不是置信区间；右图显示相对J的保守收益及门槛。','',
 'V/S为所有当前目标IoP>.6 raw候选最强车辆/全类概率，不限于训练S0；L0为原总损失。正式NMS conf=.25、IoU=.45，车辆匹配IoU≥.5，全部区域检测IoP>.6；同CPU FP32/4线程、640方形letterbox、原YOLOv8x/Ultralytics8.4.183。匹配列为置信度；区域列含全部类别，不把错分算清除。','']
 def rows_for(label,rs):return [[label,r.get('repeat','—'),r['sample_id'],f(r['loss']),f(r['max_vehicle_candidate']),f(r['max_all_candidate']),f(r['matched']['vehicle']),str(r['region']['count'])+': '+', '.join(x['class_name']+' '+f(x['confidence']) for x in r['region']['detections'])] for r in rs]
 text += [table(['图像','重复','视角','原L0','V','S','匹配车辆','全类区域检测'],sum([rows_for(g+' UE',rs) for g,rs in groups.items()],[])+sum([rows_for(g+' 同PNG代理',rs) for g,rs in proxy.items()],[])),'',
 '## 中远主指标：全重复保守收益与近景限制','',
 'e=max(.01,3×本轮起点极差)，T=max(.03,e)。保守收益G_NI=min(I)−max(N)，G_NJ=min(J)−max(N)，G_JI=min(I)−max(J)，全部重复参与；均值仅辅助。需要同一中景或远景在V/S两项同时G_NI>T且G_NJ>T，并满足全部视角/全部纹理的重复与逐视角退化规则。','',
 table(['视角','指标','e/T','I/J/N极差','全部重复稳定','G_NI','G_NJ','G_JI','N-I均值收益','N-J均值收益','N对I/J均无超限退化','中远实质项'],[[r['sample_id'],metric,f(m['e'])+'/'+f(m['T']),'/'.join(f(m['ranges'][g]) for g in ['I','J','N']),m['all_repeat_stable'],f(m['N_vs_I_conservative_gain']),f(m['N_vs_J_conservative_gain']),f(m['J_vs_I_conservative_gain']),f(m['N_vs_I_mean_gain']),f(m['N_vs_J_mean_gain']),m['N_no_degradation_vs_I'] and m['N_no_degradation_vs_J'],m['N_substantial_vs_I_and_J']] for r in decision['rows'] for metric,m in r['metrics'].items()]),'',
 table(['主验收项','结果'],[['全部视角/纹理主指标重复稳定',decision['all_view_all_texture_primary_repeat_stable']],['全部视角退化限制',decision['all_view_degradation_passed']],['符合中远收益门槛的视角',','.join(decision['qualifying_distant_views']) or '无'],['均衡得到支持',decision['balance_supported']],['具备另立攻击强度协议资格',decision['strength_research_eligible_only_with_separate_protocol']],['J自身有多距离收益（单列、不替换N验收）',decision['joint_multidistance_own_progress']]]),'',
 '失败项逐个列出，不用多数视角或均值掩盖。','',
 table(['视角','失败检查'],[[r['sample_id'],', '.join([metric+':'+g+'重复' for metric,m in r['metrics'].items() for g,v in m['repeat_stable'].items() if not v]+[metric+':N相对'+g+'退化' for metric,m in r['metrics'].items() for g,key in [('I','N_no_degradation_vs_I'),('J','N_no_degradation_vs_J')] if not m[key]]+[k for k,v in r['no_new_detection_checks'].items() if not v]+(['中远未达到相对I及J的两项实质收益'] if r['sample_id']!='3365' and not r['substantial_N_vs_I_and_J'] else [])) or '无'] for r in decision['rows']]),'',
 '## 原总loss辅助波动与实际纹理变化','',
 table(['视角','纹理','三次L0','均值','极差','相对I均值下降','相对J均值下降'],[[r['sample_id'],g,', '.join(f(v) for v in m['values']),f(sum(m['values'])/3),f(m['range']),f(sum(r['loss_auxiliary']['I']['values'])/3-sum(m['values'])/3),f(sum(r['loss_auxiliary']['J']['values'])/3-sum(m['values'])/3)] for r in decision['rows'] for g,m in r['loss_auxiliary'].items()]),'',
 table(['组','块RMS×255','块最大×255','全局RMS×255','全局最大×255'],[[group,f(v['block']['rms_255']),v['block']['max_255'],f(v['global']['rms_255']),v['global']['max_255']] for group,v in audit['dose'].items()]),'',
 '相同规则与梯度预算不意味着量化后实际RMS相同；不按UE结果补足或缩回剂量。所有PGD/可行域投影/量化已用保存梯度独立重放到相同最终PNG。','',
 '## 结论与停止','',
 f'实验完成：是。均衡优化有效（本轮完整验收）：{decision["balance_supported"]}。新增车辆抑制{decision["new_vehicle_suppression_count"]}/3、全类区域清除{decision["new_region_clearance_count"]}/3；'+('攻击成功未证明。' if decision['new_region_clearance_count']==0 else '仅有对应开发视角的正式检测清除证据，不宣称普遍攻击成功。')+'泛化成功：未检验。','',
 '只改变梯度份额而无中远真实收益时，不能称均衡有效；若中远改善伴随近景退化或任何重复失败，也按本轮完整门槛未通过处理。全部候选与负结果保留。没有执行单视角UE分支，因此本轮不能唯一判定中远自身真实方向是否无效，更不能把唯一根因固定为权重不足。','',
 '本阶段到此结束，不追加训练、机制、权重、步数、剂量或重复；不自动60步。若未来具备预声明多距离资格，也须另立冻结攻击强度协议，本阶段未启动。最终6（1377、4010、0437、4904、3043、4161）始终封存。','',
 f'全部{audit["protected_files_verified"]}个原保护文件设备/inode/字节数/mtime及原关键SHA核验通过，313灰图和249/61/3保持，旧失败报告未改写。三次重复是有限观测，不是统计显著性或普遍优越性证明。固定采集顺序、旧U0局部近似和诊断后分支规则修订均是解释范围的一部分。','',
 '## 来源','',table(['对象','SHA256'],[[str(p),sha(p)] for p in [B/'experiment_freeze.json',B/'docs/UE_PROTOCOL.md',B/'docs/BRANCH_DECISION.md',RUN/'all_png_freeze.json',RUN/'generate/status.json',RUN/'proxy_evaluation.json',RUN/'all_native_evaluation.json',RUN/'decision.json',RUN/'allocation_audit.json',PRN,R/'yolov8x.pt']]+[['PNG '+k,v['sha256']] for k,v in load(RUN/'all_png_freeze.json')['groups'].items()]),'']
 report=R/'docs/results/VIEW_ALLOCATION_FINAL_REPORT_20261030.md';assert not report.exists();report.write_text('\n'.join(text),encoding='utf-8')
 requirements=[{'id':i,'status':'proven_complete','requirement':name,'evidence':evidence} for i,name,evidence in [(1,'D actual gradients at common/oldD points, norms/cos/projection/finite quantized directions, noUE diagnosis',str(B/'docs/D_GRADIENT_DIAGNOSTIC_RESULT.md')),(2,'Only one diagnosed scalar-normalization mechanism, limits/exception stop and analysis revision before newUE',str(B/'docs/BRANCH_DECISION.md')),(3,'All remaining contracts and same4step/12gradient budgets, bothPNG freeze, exact27image order',str(RUN/'allocation_audit.json')),(4,'Primary across-distance rawconfidences and official detections, all repeats/regressions; originalloss separate',str(RUN/'decision.json')),(5,'Conditional strength eligibility without automatic expansion or additional branch/search',str(RUN/'decision.json')),(6,'All old resources/failures and final6 independence, source/weight/PNG/codec/detection provenance',str(RUN/'allocation_audit.json'))]]
 for r in requirements:r['evidence_sha256']=sha(r['evidence'])
 goal={'status':'passed_six_requirement_goal_completion_audit','requirements':requirements,'report':str(report),'report_sha256':sha(report),'allocation_audit_sha256':sha(RUN/'allocation_audit.json'),'new_UE_images':27,'final6_images_read':0,'source_sha256':sha(__file__),'experiment_completed':True,'optimization_effective':decision['balance_supported'],'attack_new_region_clearance_count':decision['new_region_clearance_count'],'generalization_tested':False};(B/'evidence').mkdir(exist_ok=True);save(B/'evidence/goal_completion_audit.json',goal)
 completion={'status':'completed27_allocation_experiment_and_audits','run_dir':str(RUN),'report':str(report),'report_sha256':sha(report),'goal_audit_sha256':sha(B/'evidence/goal_completion_audit.json'),'experiment_completed':True,'balance_supported':decision['balance_supported'],'qualifying_distant_views':decision['qualifying_distant_views'],'strength_research_eligible_only_with_separate_protocol':decision['strength_research_eligible_only_with_separate_protocol'],'new_vehicle_suppression_count':decision['new_vehicle_suppression_count'],'new_region_clearance_count':decision['new_region_clearance_count'],'generalization_tested':False,'automatic_expansion_allowed':False,'final6_allowed':False,'new_UE_images':27,'pending_tasks':[]};save(B/'completion_status.json',completion);print(json.dumps(completion,indent=2))
if __name__=='__main__':main()
