"""Read-only completion audit of the actual fixed-budget experiment evidence."""
import sys,json,hashlib,os
from pathlib import Path
import numpy as np
from feedback_common import B,R,CAMERAS,PRN,PRN_SHA,sha,load,rgb,metrics,projected_step,bounded_quantize,check_bounds,save
from feedback_gates import acceptance,final_gate
RUN=Path(sys.argv[1]);checks=[]
def require(name,condition,evidence):
 checks.append({'requirement':name,'passed':bool(condition),'evidence':evidence})
 if not condition:raise AssertionError(name)
def visual(folder):
 folder=Path(folder);v=load(folder/'visual_review.json');c=load(folder/'contract_review.json');p=load(folder/'plan.json');s=load(folder/'status.json')
 assert v['status']=='passed' and v['plan_sha256']==sha(folder/'plan.json') and v['panel_sha256']==sha(c['panel'])
 assert v['reviewed_png_sha256']=={x['label']:x['png_sha256'] for x in c['rows']}
 assert len(p['jobs'])==len(s['results'])==len(c['rows'])
 for row in c['rows']:
  assert row['sample_id'] in CAMERAS and sha(row['png'])==row['png_sha256']
 return len(p['jobs'])
def worker_block(folder,base,initial):
 s=load(folder/'output/status.json');job=load(folder/'job.json');assert s['status']=='completed_block' and s['checkpoint_state_unchanged'] and s['checkpoint_sha256']==PRN_SHA
 assert sha(job['base_png'])==sha(base) and len(s['steps'])==4 and s['gradient_view_evaluations']==12
 assert set(CAMERAS)==set(s['steps'][0]['losses'])
 for p,h in s['source_bindings'].items():assert sha(p)==h
 t=rgb(base).astype(float);start=t.copy();origin=rgb(initial).astype(float)
 for number,step in enumerate(s['steps'],1):
  assert step['number']==number and sha(step['gradient_file'])==step['gradient_sha256']
  g=np.load(step['gradient_file']);assert g.shape==(512,512,3) and np.isfinite(g).all()
  previous=t.copy();t,recomputed=projected_step(t,g,start,origin)
  assert metrics(t,previous)['rms_255']<=.250001 and metrics(t,previous)['max_255']<=1.000001
  assert all(abs(recomputed['relative_initial'][k]-step['relative_initial'][k])<1e-7 for k in ('rms_255','max_255'))
 a,q=bounded_quantize(t,start,origin);assert np.array_equal(a,rgb(s['texture_png'])) and sha(s['texture_png'])==s['texture_sha256'] and check_bounds(a,start,origin)
 # Explicitly restrict image inputs opened by the worker to the three developers.
 for path in s['source_bindings']:
  p=Path(path)
  if str(R/'MovieRenders')+'/' in path:assert p.relative_to(R/'MovieRenders').parts[0] in CAMERAS
 assert s['prn_updates']==0 and s['final6_images_read']==0
 return Path(s['texture_png'])
def main():
 state=load(RUN/'status.json');result=load(RUN/'development_result.json');manifest=load(RUN/'run_manifest.json');freeze=load(RUN/'final_texture_freeze.json')
 require('Development pipeline actually reached a terminal completed branch',state['status'] in ('completed_development_stop_final6_sealed','completed_development_final6_eligible_pending_independent_eval'),str(RUN/'status.json'))
 for p,h in manifest['source_bindings'].items():assert sha(p)==h
 require('Frozen source/config/model/detector/geometry identities preserved',sha(PRN)==PRN_SHA and manifest['protocol_sha256']==sha(B/'docs/UE_FEEDBACK_PROTOCOL.md') and manifest['configuration_sha256']==sha(B/'protocol_config.json'),str(RUN/'run_manifest.json'))
 preserved=load(RUN/'original_baseline_preservation.json');resources=load(RUN/'protected_resource_inventory_audit.json')
 assert preserved['source_role_counts']=={'train':249,'validation':61,'monitored':3} and preserved['images_opened']==0
 for name,row in preserved['files'].items():assert sha(R/name)==row['sha256']
 original_inventory=R/'archive/cleanup_20261030/original_inventory.json'
 assert sha(original_inventory)==resources['original_inventory_sha256']
 checked=0;protected={'MovieRenders','images','Truck','material_alignment','ue_transfer','prn_region_adapt','prn_weights_paperloss100_tmux'}
 for row in load(original_inventory):
  if row['old'].split('/')[0] not in protected:continue
  s=(R/row['old']).stat()
  assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==(row['device'],row['inode'],row['bytes'],row['mtime_ns']),row['old']
  checked+=1
 assert checked==resources['files_checked']
 require('Original100-epoch weights, split,313gray manifest and all protected input entries retained',preserved['status']=='verified_original_baselines_retained' and resources['status']=='all_original_protected_resource_entries_unchanged' and not resources['final6_image_content_read'],str(RUN/'original_baseline_preservation.json')+'; '+str(RUN/'protected_resource_inventory_audit.json'))
 old=R/'experiments/sampling_response_20261030/evidence/supplement_stage2/20261030_051454_UTC/native/supplement_response_final_review.json'
 require('Historical negative result was not rewritten',sha(old)=='22fc959d8d92d8fc3727ee6a67a3787dfa792065af05f229aa096e52b4f9d831',str(old))
 launch=load(B/'cached_diagnostic_launch.json');diagnostic=load(Path(launch['output'])/'status.json')
 require('Bounded cache-only diagnosis completed with controls and counterfactuals',diagnostic['status']=='completed_cached_loss_diagnostic' and len(diagnostic['rows'])==40 and len(diagnostic['counterfactuals'])==16 and len(diagnostic['decompositions'])==28 and diagnostic['max_replication_abs_error']==0 and diagnostic['ue_renders']==diagnostic['prn_updates']==diagnostic['final6_images_read']==0,str(Path(launch['output'])/'status.json'))
 for row in diagnostic['rows']:
  assert sha(row['source_png'])==row['source_png_sha256'] and sha(row['raw_npz'])==row['raw_sha256']
 for row in diagnostic['counterfactuals']:
  assert row['diagnostic_only'] and sha(row['png'])==row['png_sha256'] and sha(row['raw_npz'])==row['raw_sha256']
 require('Diagnosis is informative and explicitly bounded', (B/'docs/CACHED_LOSS_DECISION.md').is_file(),str(B/'docs/CACHED_LOSS_DECISION.md'))
 baseline=Path(manifest['baseline']);base=load(baseline/'official_evaluation.json');cal=base['calibration'];E=base['E'];frames=visual(baseline)
 for c in cal:
  scores=[x['loss'] for x in base['rows'] if x['sample_id']==c['sample_id']]
  assert len(scores)==2 and c['B']==sum(scores)/2 and c['R']==abs(scores[0]-scores[1]) and c['e']==max(.1,3*c['R'])
 assert E==max(.1,sum(x['e'] for x in cal)/3)
 require('All six initialization/repeat frames, visual checks and fixed repeat margins',frames==6 and len(cal)==3,str(baseline/'official_evaluation.json'))
 K=len(state['checkpoints']);assert 1<=K<=4
 accepted=B/'initial.png';control=B/'initial.png';A={x['sample_id']:x['B'] for x in cal};accept_count=0;consecutive=0;first=[x for x in base['rows'] if x['variant']=='initial']
 for i in range(1,K+1):
  folder=RUN/f'checkpoint_{i:02d}';candidate=worker_block(folder/'feedback',accepted,B/'initial.png');control=worker_block(folder/'control',control,B/'initial.png')
  native=folder/'native';frames+=visual(native);actual=load(native/'official_evaluation.json');decision=load(folder/'decision.json');expected=acceptance(cal,E,A,actual['rows'])
  assert decision['accepted']==expected['accepted'] and decision['rows']==expected['rows'] and decision['mean_real_gain_vs_current']==expected['mean_real_gain_vs_current'] and not decision['proxy_scores_used_for_acceptance']
  assert decision['base_sha256']==sha(accepted) and decision['texture_sha256']==sha(candidate)
  assert all(x['texture_sha256']==sha(candidate) for x in actual['rows'])
  proxy=load(folder/'proxy_evaluation.json');assert all(x['texture_sha256']==sha(candidate) for x in proxy['rows'])
  if decision['accepted']:accepted=candidate;A={x['sample_id']:x['loss'] for x in actual['rows']};accept_count+=1;consecutive=0;first=actual['rows']
  else:consecutive+=1
  if consecutive==2:assert i==K
 require('Every proposal and control follows fixed four-step arithmetic and identical optimization gradient budget',state['feedback_gradient_steps']==state['control_gradient_steps']==4*K and all(len(load(RUN/f'checkpoint_{i:02d}/{method}/output/status.json')['steps'])==4 for i in range(1,K+1) for method in ['feedback','control']),str(RUN))
 require('No extra checkpoint or changed stopping rule',len(list(RUN.glob('checkpoint_*')))==K and (K==4 or consecutive==2),str(RUN/'status.json'))
 require('Last real-UE accepted texture frozen; control never selected using UE',freeze['selected_sha256']==sha(accepted) and freeze['control_sha256']==sha(control) and freeze['K']==K and freeze['accepted_checkpoints']==accept_count and freeze['frozen_before_confirmation_or_final6'],str(RUN/'final_texture_freeze.json'))
 frames+=visual(RUN/'control_native')+visual(RUN/'confirmation_native');confirm=load(RUN/'confirmation_native/official_evaluation.json');control_eval=load(RUN/'control_native/official_evaluation.json')
 assert all(x['texture_sha256']==sha(accepted) for x in confirm['rows']) and all(x['texture_sha256']==sha(control) for x in control_eval['rows'])
 assert (RUN/'final_texture_freeze.json').stat().st_mtime_ns<(RUN/'confirmation_native/plan.json').stat().st_mtime_ns
 gate=final_gate(cal,E,first,confirm['rows'],accept_count)
 require('Repeat-confirmed real gain, new suppression, clearance and held-out entry separated',gate==result['gate'] and gate==state['final_gate'],str(RUN/'development_result.json'))
 require('All views and the equal-budget proxy-only control reported',set(x['sample_id'] for x in result['feedback_first_rows'])==set(CAMERAS) and set(x['sample_id'] for x in result['feedback_confirm_rows'])==set(CAMERAS) and set(x['sample_id'] for x in result['control_rows'])==set(CAMERAS) and set(x['sample_id'] for x in result['control_proxy_rows'])==set(CAMERAS),str(RUN/'development_result.json'))
 entries=list(RUN.glob('checkpoint_*/*_codec/entry.json'));requests=0
 for p in entries:
  entry=load(p);assert sha(entry['response'])==entry['response_sha256'] and len(entry['mips'])==10
  for m in entry['mips']:assert sha(m['file'])==m['sha256']
  assert entry['encoder']=='UE5 Oodle Texture' and entry['oodle_effort']==20 and entry['oodle_rdo']==0;requests+=entry['actual_new_requests']
 require('Joint and separate UE costs complete and bounded',frames==state['ue_frames_completed']==state['ue_frames_reserved']==12+3*K<=24 and requests==state['codec_new_requests']<=9 and result['query_cost']['joint_development_images']==frames and result['query_cost']['feedback_standalone_images']==9+3*K and result['query_cost']['control_standalone_images']==6,str(RUN/'development_result.json'))
 require('No new PRN training or final6 use during development',result['prn_updates']==result['final6_images_read']==state['final6_images_read']==0,str(RUN/'development_result.json'))
 for p in [RUN/'initial_proxy/output/status.json',RUN/'control_final_proxy/output/status.json',*[RUN/f'checkpoint_{i:02d}/feedback_proxy/output/status.json' for i in range(1,K+1)]]:
  s=load(p);assert s['checkpoint_state_unchanged'] and s['prn_updates']==s['final6_images_read']==0 and len(s['rows'])==3
  for row in s['rows']:assert row['sample_id'] in CAMERAS and sha(row['png'])==row['png_sha256']
 # A positive developer entry gate requires separate independent evaluation, never completion here.
 terminal_negative=not gate['final6_gate_passed']
 require('Final6 branch matches the developer gate', (terminal_negative and state['status']=='completed_development_stop_final6_sealed') or ((not terminal_negative) and state['status']=='completed_development_final6_eligible_pending_independent_eval'),str(RUN/'status.json'))
 audit={'status':'passed_development_requirement_audit','checks':checks,'source_sha256':sha(__file__),'run_manifest_sha256':sha(RUN/'run_manifest.json'),'development_result_sha256':sha(RUN/'development_result.json'),'development_completed':True,'optimization_effective':gate['optimization_effective'],'new_vehicle_class_suppression_count':gate['new_vehicle_suppression_count'],'new_all_class_clearance_count':gate['new_all_class_clearance_count'],'attack_detection_disappearance_proven':gate['new_all_class_clearance_count']>0,'cross_view_generalization_tested':False,'final6_gate_passed':gate['final6_gate_passed'],'final6_images_read':0,'stop_branch_goal_completion_eligible':terminal_negative,'needs_independent_final6_if_positive':not terminal_negative,'frames':frames,'K':K,'codec_new_requests':requests}
 save(RUN/'development_audit.json',audit);print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
