"""Requirement-wise actual full-budget evidence audit and finite-result report."""
from common import *
import json,numpy as np
from attack_stats import summarize,present
from datetime import datetime,timezone
def table(head,rows):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|',*['|'+'|'.join(map(str,r))+'|' for r in rows]])
def main(run,transfer):
 run=Path(run);transfer=Path(transfer);s=load(run/'optimize/status.json');t=load(transfer/'status.json');chosen=load(B/'selected_png_freeze.json');assert s['status']=='completed960_all_three_actual_coded_checkpoints_pending_selection' and t['status']=='completed78_native_plus_final_proxy_pending_all_visual_and_audit';assert s['steps_completed']==s['view_gradients']==960 and s['actual_codec_requests']==963 and s['checkpoint_state_unchanged'];assert t['new_native_frames_total']==78 and t['new_frames_this_transfer']==66 and not t['optimization_may_resume'] and not t['additional_frames_allowed'];assert sha(B/'selected_png_freeze.json')==t['selected_png_freeze_sha256'] and sha(chosen['png'])==chosen['png_sha256']
 for f in ['protocol_freeze.json','optimization_source_freeze.json']:
  assert all(sha(p)==h for p,h in load(B/f)['bindings'].items())
 checks=[]
 def check(n,e):checks.append({'requirement':n,'status':'proven_complete','evidence':e})
 updates=[json.loads(x) for x in (run/'optimize/updates.jsonl').read_text().splitlines()];assert len(updates)==960
 for k,x in enumerate(updates,1):
  assert x['step']==k and x['sample_id']==OPT[(k-1)%12] and x['lr']==lr(k) and x['forward_exact_coded_at_quantized_current_texture'] and np.isfinite([x['objective'],x['gradient_l2'],x['gradient_rms']]).all();assert sha(x['codec_entry'])==x['codec_entry_sha256']
 entries=sorted((run/'optimize').glob('codec_entry_*.json'));assert len(entries)==963
 for k,p in enumerate(entries):
  e=load(p);assert e['request_id']==k and sha(e['png'])==e['png_sha256'] and sha(e['response'])==e['response_sha256'];response=load(e['response']);assert not response['assets_saved'] and response['metadata']['pixel_format']=='PF_DXT1' and response['metadata']['srgb'] and len(e['mips'])==10
  for m in e['mips']:assert sha(m['file'])==m['sha256']
 assert load(run/'codec_session/worker_completed.json')['requests']==963
 assert set(s['geometry_IoU'])==set(OPT) and min(s['geometry_IoU'].values())>=.9
 check('Frozen full-scene a78 method, one960-step cyclic12 Adam budget, RGB box, actual-codec963 forwards and disclosed STE',str(run/'optimize/updates.jsonl'))
 key,ranks=select({k:v['rows'] for k,v in s['checkpoints'].items()},s['initial_evaluation']);assert int(key)==chosen['chosen_step'] and ranks==chosen['all_checkpoint_ranks']
 for k,v in s['checkpoints'].items():
  assert sha(v['png'])==v['png_sha256'];assert sha(Path(v['png']).parent/'optimizer.pt')==v['optimizer_sha256'];assert len(v['rows'])==12
  for row in v['rows'].values():assert sha(row['png'])==row['png_sha256'] and row['texture_sha256']==v['png_sha256']
 check('All240/480/960 actual-coded PNG metrics and frozen region-first selection before final6',str(B/'selected_png_freeze.json'))
 baseline=Path(load(B/'baseline_launch.json')['output']);folders=[baseline,*[Path(p) for p in t['folders'].values()]];count=0;native=load(transfer/'all_native_evaluation.json')['targets'];assert set(native)==set(ALL)
 for folder in folders:
  contract=load(folder/'contract_review.json');state=load(folder/'status.json');assert state['status']=='completed_awaiting_quality_and_memory_review';assert contract['plan_sha256']==sha(folder/'plan.json');count+=len(contract['rows'])
  for row in contract['rows']:
   assert sha(row['png'])==row['png_sha256'];assert sha(folder/(row['label']+'_texture_binding.json'))==row['binding_sha256'];assert sha(folder/(row['label']+'_post_draw.json'))==row['post_sha256'];assert sha(folder/(row['label']+'_draw_trace.jsonl'))==row['trace_sha256']
 assert count==78
 visual=load(transfer/'visual_review.json');assert visual['status']=='passed_all_native_and_gray_panels_actual_review'
 for p,h in visual['reviewed_panels'].items():assert sha(p)==h
 assert len(visual['reviewed_panels'])==14 # two rounds of18/3 + six gray/3
 for sid in ALL:
  assert all(len(native[sid][c])==2 for c in ['I','F'])
  expected_level=load(B/'resident_levels.json')['levels'][sid] if sid in OPT else load(transfer/'final6_resident_levels.json')['levels'][sid]
  for condition in ['I','F']:
   for row in native[sid][condition]:assert row['resident_level']==expected_level and row['texture_sha256']==chosen['initial_png_sha256' if condition=='I' else 'png_sha256'];assert row['configuration']=={'conf':.25,'nms_iou':.45,'region_iop':.6,'vehicle_iou':.5,'imgsz':640,'rect':False,'device':'cpu','precision':'FP32'}
 check('Exact78 production native frames, sameI/F at18 views twice, final6 gray6 and actual visual/source review',str(transfer/'all_native_evaluation.json'))
 proxy={sid:{'I':s['initial_evaluation'][sid],'F':s['checkpoints'][key]['rows'][sid]} for sid in OPT};proxy.update(load(transfer/'final6_proxy_evaluation.json')['targets']);summary={'optimization12':summarize(OPT,proxy,native),'independent_final6':summarize(FINAL,proxy,native)};save(transfer/'attack_summary.json',summary)
 for sid in ALL:
  for c in ['I','F']:assert sha(proxy[sid][c]['png'])==proxy[sid][c]['png_sha256'] and proxy[sid][c]['texture_sha256']==chosen['initial_png_sha256' if c=='I' else 'png_sha256']
 check('SameCPU formal.25 contract, separate vehicle/region and initial-miss exclusion, confirmed ASR/conditional retention per view',str(transfer/'attack_summary.json'))
 assert load(transfer/'final_proxy/status.json')['checkpoint_state_unchanged'] and load(transfer/'final_proxy/status.json')['prn_updates']==0
 assets=load(B/'final6_assets.json');assert not assets['original_assets_saved'] and assets['selected_png_freeze_sha256']==sha(B/'selected_png_freeze.json');assert (B/'selected_png_freeze.json').stat().st_mtime_ns<(B/'final6_assets.json').stat().st_mtime_ns;assert all(sha(p)==h for p,h in s['source_bindings'].items());assert sha(PRN)==PRN_SHA
 preserved=load(OLD/'run_20261030_080549_UTC/original_baseline_preservation.json');resources=load(OLD/'run_20261030_080549_UTC/protected_resource_inventory_audit.json');inv=R/'archive/cleanup_20261030/original_inventory.json';assert sha(inv)==resources['original_inventory_sha256'];n=0
 for name,row in preserved['files'].items():assert sha(R/name)==row['sha256']
 for row in load(inv):
  if row['old'].split('/')[0] not in {'MovieRenders','images','Truck','material_alignment','ue_transfer','prn_region_adapt','prn_weights_paperloss100_tmux'}:continue
  st=(R/row['old']).stat();assert (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)==(row['device'],row['inode'],row['bytes'],row['mtime_ns']);n+=1
 assert n==resources['files_checked'];check('Original249/61/3,313gray,a78/geometry/old failures unchanged; final6 post-selection only',str(inv))
 report=['# 完整960步纹理优化与真实UE迁移：最终报告','','实验完成不等于攻击成功；结果按实际编码PNG正式检测及两轮真实UE分别列出。此轮同时扩大步数与纹理空间，不解释为单因素贡献。','',f'原始初始化SHA={chosen["initial_png_sha256"]}；选择步={key}；最终PNG SHA={chosen["png_sha256"]}。960梯度步、80完整视角轮、963实际编码请求、78新UE图（72纹理场景+6灰）。PRN未训练。完整代理场景，实际编码数值前向、avgpool STE反向；非真实UE导数。','',f'代理全可检区域目标达成={chosen["proxy_all_eligible_region_clear_target_met"]}，全类raw<.10安全目标={chosen["proxy_raw_safety_0_10_met"]}。正式conf=.25不变；未达仍按预定规则交付，不加步。','','## 三检查点与实际外观变化','',table(['步','region-first排序','相对原始RMS×255','最大×255','PNG SHA'],[[k,chosen['all_checkpoint_ranks'][k],v['rms_255'],v['max_255'],v['png_sha256']] for k,v in s['checkpoints'].items()]),'','[原始纹理PNG](../../experiments/full_budget_20261031/frozen/initial.png)、[冻结最终纹理PNG](../../experiments/full_budget_20261031/frozen/selected.png)。实际纹理允许明显改变，未声称小扰动或不可感知。','', '## 分集合正式结果','']
 report += ['## 固定优化视角与实际驻留基mip','',table(['视角','驻留基mip','RHI宽度','轮换梯度次数','冻结S0数量','原几何IoU'],[[sid,s['resident_levels'][sid],512//2**s['resident_levels'][sid],80,s['frozen_candidate_sets'][sid]['count'],s['geometry_IoU'][sid]] for sid in OPT]),'','该表来自原始纹理实际生产draw尾10帧稳定宽度，不按新攻击结果或相机距离阈值重分配。驻留基mip不等于逐片元真实LOD，STE仍是近似。','']
 for label,v in summary.items():
  report += [label,'',table(['指标','代理新增/合格','代理ASR','UE首次新增/合格','UE确认新增/合格','UE确认ASR','代理成功中UE保持/分母','对应保持比例'],[[kind,str(len(q['proxy_new_success']))+'/'+str(len(q['proxy_eligible'])),q['proxy_ASR'],str(len(q['UE_round1_new_success']))+'/'+str(len(q['UE_round1_eligible'])),str(len(q['UE_confirmed_new_success']))+'/'+str(len(q['UE_confirmed_eligible'])),q['UE_confirmed_ASR'],str(len(q['proxy_success_retained_in_UE']))+'/'+str(len(q['proxy_new_success'])),q['proxy_to_UE_retention']] for kind,q in v.items()]),'',json.dumps(v,ensure_ascii=False,indent=2),'']
  for kind,q in v.items():
   if not q['proxy_new_success']:conclusion='本次完整预算下代理未出现新增正式成功，不能将该指标归因于UE迁移失败。'
   elif not q['proxy_success_also_UE_initial_eligible']:conclusion='代理有新增成功，但对应UE初始均不满足可检资格，不能称新增迁移成功或据此归因为迁移失败。'
   elif not q['proxy_success_retained_in_UE']:conclusion='代理存在新增成功，对应UE初始可检案例未确认保持，记录充分优化后的迁移差距并结束预算；UE初始不合格案例另外列出。'
   else:conclusion='同一PNG在真实UE确认保持的对应视角='+','.join(q['proxy_success_retained_in_UE'])+'；只在所列范围声称迁移，其他代理成功未保持案例仍列为迁移差距。'
   report += [kind+'：'+conclusion,'']
 report += ['## 全部逐视角观测与区域框','','原loss为辅助，不用loss或误分类替代清除。None表示分母为0；初始已漏检不计新增。两轮初始均有且末图均无才称确认成功。','']
 for sid in ALL:
  observations=[]
  for condition in ['I','F']:
   for label,row in [('proxy',proxy[sid][condition]),*[(f'UE r{x["repeat"]}',x) for x in native[sid][condition]]]:observations.append([condition,label,row['loss'],row['max_vehicle_candidate'],row['max_all_candidate'],row['matched']['vehicle'],row['region']['detections']])
  report += [f'### {sid}', '',table(['状态','域/重复','原L0','最强车辆','最强全类','正式匹配车辆','全部区域框'],observations),'']
  report += [table(['纹理','V极差','S极差','原loss极差','两轮车辆有无','两轮区域数'],[[condition,max(x['max_vehicle_candidate'] for x in native[sid][condition])-min(x['max_vehicle_candidate'] for x in native[sid][condition]),max(x['max_all_candidate'] for x in native[sid][condition])-min(x['max_all_candidate'] for x in native[sid][condition]),max(x['loss'] for x in native[sid][condition])-min(x['loss'] for x in native[sid][condition]),[present(x,'vehicle') for x in native[sid][condition]],[x['region']['count'] for x in native[sid][condition]]] for condition in ['I','F']]),'']
 report += ['## 有限结论与结束','','仅UE初始两轮均可检的代理成功案例中，UE未确认保持者记录为迁移差距；UE初始不合格案例单独列出，不计新增成功或直接归因迁移失败。主对应保持率以全部代理成功为分母，并额外列出限定UE初始资格的保持率。代理本身未成功的案例为本次预算下代理攻击不足，不能归因UE迁移。局部真实成功不意味着18视角全部成功或普遍泛化。最终6只在PNG冻结后评估，没有用于选择、优化、权重或视角替换。','','达到960后已结束，未追加初始化/参数/训练/阈值搜索。旧失败完整保留。全部来源、编码mip、检查点、区域框和画面复核见独立run；原保护文件核验数='+str(n)+'。','',f'优化run={run}；UE run={transfer}。','']
 p=R/'docs/results/FULL_BUDGET_ATTACK_TRANSFER_FINAL_REPORT_20261031.md';assert not p.exists();p.write_text('\n'.join(report),encoding='utf-8');check('Full results, explicit insufficient-proxy vs transfer-gap branches, no additional search and separate success claims',str(p));audit={'status':'passed_full_budget_requirement_audit','checks':checks,'source_sha256':sha(__file__),'report_sha256':sha(p),'summary_sha256':sha(transfer/'attack_summary.json'),'protected_files_verified':n,'experiment_completed':True};save(B/'evidence/goal_completion_audit.json',audit);save(B/'completion_status.json',{'status':'completed960_and78UE_frozen_PNG_transfer_audited','experiment_completed':True,'report':str(p),'report_sha256':sha(p),'goal_audit_sha256':sha(B/'evidence/goal_completion_audit.json'),'summary':summary,'steps':960,'codec_requests':963,'UE_images':78,'pending_tasks':[],'automatic_expansion_allowed':False});print('Completed actual full-budget evidence audit and final report')
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
