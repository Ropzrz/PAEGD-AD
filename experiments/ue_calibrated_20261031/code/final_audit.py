"""Full-budget/report audit after all actual visual reviews; no new model/UE work."""
from stage_common import *
import json
from datetime import datetime,timezone
import numpy as np
import torch
from PIL import Image
from decisions import choose,confirmation,judge,present
from attack_stats import summarize

def main():
 state=load(B/'stage_status.json');out=Path(state['output']);assert state['status']=='completed_fixed_protocol_pending_actual_visual_and_requirement_audit' and state['steps_completed']==960;verify_sources();assert sha(B/'frozen/initial.png')==CFG['initial_png_sha256'];pre=load(B/'preflight_canonical_anchors/status.json');assert pre['status']=='passed24_canonical_actual_coded_anchors_48_exact_UE_inputs' and not pre['legacy_exact_replay_claimed'];assert load(B/'preflight_actual_anchors/status.json')['status']=='failed_stopped_no_retry';assert load(B/'history/pre_numerical_revision/manifest.json')
 checks=[]
 def passed(number,description,evidence):checks.append({'item':number,'requirement':description,'status':'proven_complete','evidence':evidence})
 initial=load(B/'initial_calibration_sources.json')['anchors'];reference={sid:initial[1]['rows'][sid]['native'] for sid in OPT};candidates={};infos={};calibrated={};codec_count=0;all_updates=[]
 for block in [1,2,3,4]:
  folder=out/f'block_{block}';s=load(folder/'status.json');assert s['steps_completed_in_block']==240 and s['PRN_unchanged'] and s['codec_requests']==241;info=load(folder/'checkpoint.json');assert info['step']==block*240 and info['source_freeze_sha256']==sha(B/'execution_source_freeze.json');assert sha(info['png'])==info['png_sha256'] and sha(info['optimizer'])==info['optimizer_sha256'];payload=torch.load(info['optimizer'],map_location='cpu',weights_only=True);assert payload['global_step']==block*240 and payload['execution_source_freeze_sha256']==sha(B/'execution_source_freeze.json') and torch.isfinite(payload['texture']).all() and float(payload['texture'].min())>=0 and float(payload['texture'].max())<=1 and len(payload['optimizer']['state'])==1 and len(payload['optimizer']['param_groups'])==1;group=payload['optimizer']['param_groups'][0];assert len(group['params'])==1 and group['betas']==(.9,.999) and group['eps']==1e-8 and group['weight_decay']==0 and abs(group['lr']-lr(block*240))<1e-15;assert float(next(iter(payload['optimizer']['state'].values()))['step'])==block*240
  a=(payload['texture'][0].permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
  with Image.open(info['png']) as im:assert np.array_equal(a,np.array(im.convert('RGB')))
  updates=[json.loads(x) for x in (folder/'updates.jsonl').read_text().splitlines()];assert len(updates)==240
  for local,row in enumerate(updates,1):
   step=(block-1)*240+local;assert row['global_step']==step and row['sample_id']==OPT[(step-1)%12] and row['lr']==lr(step) and row['actual_coded_forward'] and row['max_single_branch_subgradient'];assert len(row['conditions'])==[4,3,2,2][block-1];values=[c['objective'] for c in row['conditions']];assert row['worst_index']==max(range(len(values)),key=lambda i:values[i]);assert np.isfinite([row['objective'],row['gradient_l2'],row['gradient_rms'],*values]).all() and sha(row['codec_entry'])==row['codec_entry_sha256']
  all_updates+=updates;entries=sorted(folder.glob('codec_entry_*.json'));assert len(entries)==241;codec_count+=len(entries)
  for number,p in enumerate(entries):
   entry=load(p);assert entry['request_id']==number and sha(entry['png'])==entry['png_sha256'] and sha(entry['response'])==entry['response_sha256'];response=load(entry['response']);m=response['metadata'];assert not response['assets_saved'] and m['pixel_format']=='PF_DXT1' and m['srgb'] and m['oodle_effort']==20 and m['oodle_rdo']==0 and len(entry['mips'])==10
   for mip in entry['mips']:assert sha(mip['file'])==mip['sha256']
  assert load(out/f'codec_{block}/worker_completed.json')['requests']==241;manifest=load(folder/'canonical_anchor_cache/manifest.json');assert manifest['status']=='passed_canonical_actual_coded_anchor_and_exact_UE_input_restoration' and not manifest['legacy_replay_exact_claimed'] and manifest['PRN_unchanged'];assert all(u['exact_UE_input'] for row in manifest['reviews'] for u in row['UE_inputs'])
  for anchor in manifest['anchors']:
   for row in anchor['rows'].values():assert sha(row['full_proxy']['png'])==row['full_proxy']['png_sha256'] and sha(row['legacy_full_proxy']['png'])==row['legacy_full_proxy']['png_sha256']
  bank=load(out/f'anchor_bank_{block}.json')['anchors'];expected=[initial[0]['anchor'],initial[1]['anchor']] if block==1 else ([initial[1]['anchor'],'C240'] if block==2 else ['C'+str((block-2)*240),'C'+str((block-1)*240)]);assert [x['anchor'] for x in bank]==expected
  for sid,row in info['full_proxy_rows'].items():assert sha(row['png'])==row['png_sha256'] and row['texture_sha256']==info['png_sha256'] and row['configuration']==CFG['formal']
  cp=load(info['calibrated_proxy_metrics'])['rows'];assert sha(info['calibrated_proxy_metrics'])==info['calibrated_proxy_metrics_sha256'];assert set(cp)==set(OPT)
  for sid,conditions in cp.items():
   for condition,pair in conditions.items():
    assert set(pair)=={'T0','candidate'}
    for label,row in pair.items():assert sha(row['png'])==row['png_sha256'] and row['configuration']==CFG['formal']
    assert pair['T0']['anchor_texture_sha256']==pair['candidate']['anchor_texture_sha256'] and pair['T0']['actual_png_sha256']==pair['candidate']['actual_png_sha256']
  infos[str(info['step'])]=info;candidates[str(info['step'])]=load(out/f'development_{block}/official_metrics.json')['rows'];calibrated[str(info['step'])]=cp;assert judge(reference,candidates[str(info['step'])])==load(out/f'development_{block}/decision.json')
 assert len(all_updates)==960 and codec_count==964
 passed(1,'Frozen a78/material/UE and explicit same-PNG calibration, exact canonical/UE-point restoration with historical replay failure retained',str(B/'NUMERICAL_EXECUTION_RULES.json'))
 passed(2,'One continuation initialization, continuous Adam960 with four exact240 checkpoints and no restart/parameter search',str(out/'block_4/checkpoint.json'))
 passed(3,'All chronological current/history conditions considered every update; max subgradient, no cherry-picked calibration frames',str(out/'anchor_bank_4.json'))
 actual_order=[];pngs=[];count=0
 for name,path in state['native_folders'].items():
  folder=Path(path);s=load(folder/'status.json');p=load(folder/'plan.json');review=load(folder/'contract_review.json');assert s['status']=='completed_awaiting_quality_and_memory_review' and s['plan_sha256']==review['plan_sha256']==sha(folder/'plan.json');assert p['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10';assert len(p['jobs'])==len(review['rows'])==len(s['results'])
  for job,row in zip(p['jobs'],review['rows']):
   assert job['label']==row['label'] and sha(row['png'])==row['png_sha256'];assert row['texture_sha256']==sha(job['texture_replay']['png']);count+=1;pngs.append(row['png']);actual_order.append((row['sample_id'],row['condition']))
   for suffix,key in [('texture_binding.json','binding_sha256'),('post_draw.json','post_sha256'),('draw_trace.jsonl','trace_sha256')]:assert sha(folder/(row['label']+'_'+suffix))==row[key]
   if row['sample_id'] in OPT:assert row['resident_level']==load(PARENT/'resident_levels.json')['levels'][row['sample_id']]
 assert count==state['new_UE_frames']==len(set(pngs)) and count<=90;assert sum(len(list(Path(p).glob('images/**/*.png'))) for p in state['native_folders'].values())==count
 for folder in state['native_folders'].values():
  for row in load(Path(folder)/'official_metrics.json')['rows'].values():
   assert row['configuration']==CFG['formal'] and sha(row['png'])==row['png_sha256'];assert row['region']['count']==len(row['region']['detections']);assert all(d['confidence']>=.25 and d['target_iop']>.6 for d in row['region']['detections'])
 expected=[(sid,'C'+str(step)) for step in [240,480,720,960] for sid in OPT];choice=choose(reference,candidates);assert choice==load(out/'choice.json');chosen=load(B/'selected_png_freeze.json');assert sha(chosen['png'])==chosen['png_sha256'] and chosen['choice_sha256']==sha(out/'choice.json') and chosen['selected_step']==choice['selected_step'] and chosen['optimization_steps_completed']==960
 confirmed=None;native_selected=None
 if choice['selected_step'] is not None:
  key=str(choice['selected_step']);again=load(out/'selected_confirmation/official_metrics.json')['rows'];native_selected={sid:{'I':reference[sid],'F':[candidates[key][sid],again[sid]]} for sid in OPT};confirmed=confirmation(reference,{sid:r['F'] for sid,r in native_selected.items()});assert confirmed==load(out/'confirmation.json');expected += [(sid,'selected_confirm') for sid in reversed(OPT)]
 else:assert chosen['fallback_to_T0'] and not (out/'selected_confirmation').exists()
 passed(4,'All four fixed development native candidates retained, uniform UE acceptance and one frozen choice',str(out/'choice.json'))
 if confirmed and confirmed['open_new_test_gate']:
  expected += [(sid,'gray') for sid in FINAL];gate=load(B/'new_test_correspondence_gate.json');assert gate['sample_ids']==list(FINAL) and gate['selected_png_freeze_sha256']==sha(B/'selected_png_freeze.json');assert (B/'selected_png_freeze.json').stat().st_mtime_ns<(out/'new6_gray/plan.json').stat().st_mtime_ns
  if gate['status']=='passed_all6_actual_correspondence_review' and state['branch']=='independent_input_geometry_invalid_after_initial_no_replacement':
   expected += [(sid,'I_test_r1') for sid in FINAL];assert count==72 and 'geometric IoU below existing contract' in load(out/'independent_proxy/status.json')['error'] and not (out/'new6_F_r1').exists()
  elif gate['status']=='passed_all6_actual_correspondence_review':
   for name,condition,ids in [('new6_I_r1','I_test_r1',FINAL),('new6_F_r1','F_test_r1',FINAL),('new6_F_r2','F_test_r2',tuple(reversed(FINAL))),('new6_I_r2','I_test_r2',tuple(reversed(FINAL)))]:expected += [(sid,condition) for sid in ids]
   assert count==90 and load(out/'independent_proxy/status.json')['PRN_unchanged'] and not load(out/'independent_proxy/metrics.json')['new_test_residual_calibration_used']
  else:assert count==66 and not (out/'new6_I_r1').exists()
 else:assert count in [48,60] and not (out/'new6_gray').exists()
 assert actual_order==expected
 visual=load(out/'visual_review.json');assert visual['status']=='passed_all_new_native_actual_visual_review';panels=load(out/'qa_manifest.json')['panels'];assert {p['panel']:p['sha256'] for p in panels}==visual['reviewed_panels']
 for p,h in visual['reviewed_panels'].items():assert sha(p)==h
 passed(5,'Whole native budget/order, reusable48 baseline frames and one final confirmation without candidate substitution',{'new_frames':count,'order':actual_order,'visual_review':str(out/'visual_review.json')})
 assert load(B/'new_test_ids_freeze.json')['detector_or_proxy_calls']==0 and load(B/'new_test_ids_freeze.json')['RGB_or_attack_image_reads']==0;assert not set(FINAL)&set(CFG['historical_test_ids']);assert load(B/'evidence/finite_4161_correspondence_review.json')['new_UE_frames']==0
 passed(6,'New6 selected only by frozen geometry, no residual calibration or texture choice using tests;4161 finite old-cache review',str(B/'new_test_ids_freeze.json'))
 summary={'development_checks':{key:judge(reference,rows) for key,rows in candidates.items()},'development_confirmed':None,'independent_new6':None,'calibrated_proxy':{},'calibrated_proxy_confirmed':{},'historical_full_proxy_preserved':str(PARENT/'run_20261031_022654_UTC/transfer/attack_summary.json')}
 for key,cp in calibrated.items():
  summary['calibrated_proxy'][key]={}
  for sid,conditions in cp.items():
   summary['calibrated_proxy'][key][sid]={condition:{kind:{'initial_present':present(pair['T0'],kind),'candidate_present':present(pair['candidate'],kind),'new_success':present(pair['T0'],kind) and not present(pair['candidate'],kind)} for kind in ['vehicle','region']} for condition,pair in conditions.items()}
 if native_selected:
  key=str(choice['selected_step']);proxy={sid:{'I':infos[key]['full_proxy_T0_rows'][sid],'F':infos[key]['full_proxy_rows'][sid]} for sid in OPT};summary['development_confirmed']=summarize(OPT,proxy,native_selected)
  for condition in calibrated[key][OPT[0]]:
   conditional_proxy={sid:{'I':calibrated[key][sid][condition]['T0'],'F':calibrated[key][sid][condition]['candidate']} for sid in OPT};summary['calibrated_proxy_confirmed'][condition]=summarize(OPT,conditional_proxy,native_selected)
 if (out/'new6_native_metrics.json').exists():summary['independent_new6']=summarize(FINAL,load(out/'independent_proxy/metrics.json')['targets'],load(out/'new6_native_metrics.json')['targets'])
 save(out/'attack_summary.json',summary);passed(7,'SameCPU FP32 conf.25/NMS.45 contract, separate domains and vehicle/region, initial misses excluded and conditional retention lists',str(out/'attack_summary.json'))
 # Recheck the same protected original resources and historical sources as parent.
 prior=load(OLD/'run_20261030_080549_UTC/protected_resource_inventory_audit.json');inventory=R/'archive/cleanup_20261030/original_inventory.json';assert sha(inventory)==prior['original_inventory_sha256'];n=0
 for row in load(inventory):
  if row['old'].split('/')[0] not in {'MovieRenders','images','Truck','material_alignment','ue_transfer','prn_region_adapt','prn_weights_paperloss100_tmux'}:continue
  st=(R/row['old']).stat();assert (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)==(row['device'],row['inode'],row['bytes'],row['mtime_ns']);n+=1
 assert n==prior['files_checked'] and sha(PRN)==PRN_SHA;passed(8,'Budget ended with explicit negative/generalization branch, no new training/search; original split/gray/data/weights/history protected',{'protected_files':n,'branch':state['branch']})
 report=['# UE反馈校准、多视角鲁棒完整预算：最终报告','','实验完成、开发攻击成功、独立泛化成功分别表述。唯一初始化为上一轮960PNG，不称原始bf实验。完整960新梯度、4×240、964实际编码；新原生图数='+str(count)+'，最大90。','', '分支：'+state['branch'],'','## 全部开发候选','','|步|接受|新增区域（单次）|新增车辆（单次）|拒绝原因|相对T0 RMS×255|最大×255|','|---|---|---|---|---|---|---|']
 for key in ['240','480','720','960']:
  d=summary['development_checks'][key];info=infos[key];report.append('|'+ '|'.join(map(str,[key,d['accepted'],d['new_success']['region'],d['new_success']['vehicle'],d['failures'],info['rms_from_stage_T0_255'],info['max_from_stage_T0_255']]))+'|')
 report += ['','最终选定步='+str(choice['selected_step'])+'；无接受者时T0不变。选择后只有一次确认，确认失败不换候选。','', '## 正式成功率与对应保持率','',json.dumps({k:v for k,v in summary.items() if k not in ['development_checks','calibrated_proxy']},ensure_ascii=False,indent=2),'','开发结果是UE反馈辅助优化，不称纯代理迁移。未开启新测试表示未检验独立泛化，不能写成测试成功率0；独立测试代理本身无新增成功时单列代理不足，不把它全部归因迁移失败。只出现代理改善或确认不足，按预声明结束本方案，不继续堆轮数/权重/初始化。','', '## 完整代理与各校准条件','', '完整代理与每个校准条件均成对比较相同T0/候选PNG。校准bank变化导致的目标值不可直接跨块比较；所有条件全部保存，未选最有利条件。新测试无残差拟合。','',json.dumps(summary['calibrated_proxy'],ensure_ascii=False,indent=2),'','## 全部开发逐视角原始指标','']
 for key in ['240','480','720','960']:
  report += ['### '+key,'',json.dumps({'T0_native_two_repeats':reference,'candidate_native':candidates[key],'full_proxy_T0':infos[key]['full_proxy_T0_rows'],'full_proxy_candidate':infos[key]['full_proxy_rows'],'calibrated_proxy_metrics':infos[key]['calibrated_proxy_metrics']},ensure_ascii=False,indent=2),'']
 report += ['## 数值执行与局限','','旧历史缓存精确重放失败完整保留；只把新阶段同一次实际编码PRN前向的RGB8作为内容寻址锚点，48个UE输入零误差还原，未声称旧GPU浮点重放逐像素一致。canonical/live STE、驻留基mip与残差图像模型都是近似，不称真实UE导数。非锚点近似是否有效由上列真实UE检验，不预设校准成功。数值修订在新梯度0/新UE0时完成；旧协议/源/失败均保留。','','旧6仅历史测试，不再称未见。4161仅有限缓存对应检查，不新渲染、不追删或重算旧结果；新6若可见性无效按规则停止，不换人。全部测试输入只在最终PNG冻结后打开。','','全部新原生画面已实际查看，来源visual_review.json；原保护文件核验数='+str(n)+'。预算已结束，不自动追加PRN训练/步数/权重/阈值搜索。有限12+6不证明统计显著性或普遍优越性。','', 'run='+str(out),'']
 p=R/'docs/results/UE_CALIBRATED_ROBUST_FULL_BUDGET_FINAL_REPORT_20261031.md';assert not p.exists();p.write_text('\n'.join(report),encoding='utf-8');audit={'status':'passed_all_eight_calibrated_stage_requirements','checks':checks,'report_sha256':sha(p),'summary_sha256':sha(out/'attack_summary.json'),'source_sha256':sha(__file__),'execution_freeze_sha256':sha(B/'execution_source_freeze.json'),'created_utc':datetime.now(timezone.utc).isoformat(),'protected_files_verified':n};save(B/'evidence/goal_completion_audit.json',audit);complete={'status':'completed_UE_calibrated_fixed960_audited','experiment_completed':True,'report':str(p),'report_sha256':sha(p),'goal_audit_sha256':sha(B/'evidence/goal_completion_audit.json'),'steps':960,'codec_requests':964,'new_native_frames':count,'branch':state['branch'],'selected_step':choice['selected_step'],'summary':{k:v for k,v in summary.items() if k in ['development_confirmed','independent_new6']},'pending_tasks':[],'automatic_expansion_allowed':False};save(B/'completion_status.json',complete);save(B/'stage_status.json',complete);print(complete['status'])
if __name__=='__main__':main()
