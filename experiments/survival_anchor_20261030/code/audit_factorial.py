"""Recompute fixed arithmetic, source bindings, every view, budget and decision from disk."""
from pathlib import Path
import sys,json
from datetime import datetime,timezone
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/survival_anchor_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import sha,load,save,rgb,metrics,projected_step,bounded_quantize,check_bounds,CAMERAS,PRN,PRN_SHA
from factorial_gates import select_confirmation,confirmation_gate
RUN=Path(sys.argv[1]);checks=[]
def require(name,truth,evidence):
 checks.append({'requirement':name,'passed':bool(truth),'evidence':str(evidence)});assert truth,name
def bindings(x):
 for p,h in x.items():assert sha(p)==h,p
def visual(folder):
 plan=load(folder/'plan.json');s=load(folder/'status.json');v=load(folder/'visual_review.json');c=load(folder/'contract_review.json');e=load(folder/'official_evaluation.json')
 assert s['status']=='completed_awaiting_quality_and_memory_review' and len(plan['jobs'])==len(s['results'])==len(e['rows'])==len(c['rows'])
 assert v['status']=='passed' and v['plan_sha256']==sha(folder/'plan.json')==c['plan_sha256']==e['plan_sha256']
 assert v['panel_sha256']==sha(c['panel'])==c['panel_sha256'] and v['reviewed_png_sha256']=={r['label']:r['png_sha256'] for r in c['rows']}
 assert plan['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
 for r in e['rows']:
  assert r['sample_id'] in CAMERAS and sha(r['png'])==r['png_sha256']
  j=next(j for j in plan['jobs'] if j['label']==r['label']);assert r['texture_sha256']==j['texture_replay']['png_sha256']==sha(j['texture_replay']['png'])
 return e
def main():
 state=load(RUN/'status.json');manifest=load(RUN/'generation_manifest.json');freeze=load(B/'frozen/freeze.json');cfg=load(B/'frozen/config.json');pngs=load(RUN/'all_png_freeze.json');g=load(RUN/'generate/status.json');p=load(RUN/'predict/status.json')
 require('Pipeline reached complete four-arm plus confirmation branch',state['status']=='completed_factorial_and_confirmation_pending_final_audit',RUN/'status.json')
 bindings(freeze['source_bindings']);bindings(manifest['source_bindings']);bindings(g['source_bindings']);bindings(p['source_bindings'])
 require('Frozen a78 PRN and all numerical contracts intact',sha(PRN)==PRN_SHA and g['checkpoint_state_unchanged'] and p['checkpoint_state_unchanged'] and sha(B/'frozen/config.json')==freeze['config_sha256'] and sha(B/'docs/FACTORIAL_PROTOCOL.md')==freeze['protocol_sha256'],B/'frozen/freeze.json')
 diag=load(B/'diagnostic_launch.json');alloc=load(Path(diag['output'])/'allocation/status.json');grad=load(Path(diag['gradient_output'])/'status.json')
 require('Bounded cache loss and three-view gradient diagnosis completed without new UE or PRN training',len(alloc['rows'])==42 and alloc['status']=='completed_cached_loss_allocation' and grad['status']=='completed_cross_view_gradient_diagnosis' and alloc['new_UE_images']==grad['new_UE_images']==alloc['prn_updates']==grad['prn_updates']==0,B/'diagnostic_result.json')
 baseline=Path(state['baseline']);cal=visual(baseline);frames=cal['rows'].copy();assert len(frames)==6
 for c in cal['calibration']:
  rows=[x for x in cal['rows'] if x['sample_id']==c['sample_id']]
  for metric,center,margin,floor in [('loss','B','eL',.1),('max_vehicle_candidate','V','eV',.01),('max_all_candidate','S','eS',.01)]:
   vals=[r[metric] for r in rows];assert c[center]==sum(vals)/2 and c[margin]==max(floor,3*abs(vals[0]-vals[1]))
 require('Six real initial/repeat images and predeclared per-view calibration verified',len(cal['calibration'])==3 and cal['GS']==max(.03,sum(c['eS'] for c in cal['calibration'])/3) and cal['GV']==max(.03,sum(c['eV'] for c in cal['calibration'])/3),baseline/'official_evaluation.json')
 start=rgb(cfg['initial_png']).astype(float);origin=rgb(cfg['global_reference_png']).astype(float);dose={}
 for group in ['A','B','C','D']:
  x=g['groups'][group];assert len(x['steps'])==4 and x['view_gradients']==12 and x['initial_png_sha256']==cfg['initial_sha256']
  t=start.copy()
  for n,step in enumerate(x['steps'],1):
   assert step['step']==n and set(step['views'])==set(CAMERAS) and sha(step['gradient_file'])==step['gradient_sha256']
   previous=t.copy();t,detail=projected_step(t,np.load(step['gradient_file']),start,origin)
   assert all(abs(detail['relative_initial'][k]-step['relative_initial'][k])<1e-7 for k in ['rms_255','max_255']) and metrics(t,previous)['rms_255']<=.250001 and metrics(t,previous)['max_255']<=1.000001
   for score in step['views'].values():assert abs(score['used_objective']-score['original_loss']-(10*score['survival_unweighted'] if group in ['B','D'] else 0))<1e-4
  array,q=bounded_quantize(t,start,origin);assert np.array_equal(array,rgb(x['texture_png'])) and check_bounds(array,start,origin) and sha(x['texture_png'])==x['texture_sha256']==pngs['groups'][group]['sha256']
  dose[group]={'relative_block':metrics(array,start),'relative_global_original':metrics(array,origin),'quantization':q,'texture_sha256':x['texture_sha256']}
  if group in ['C','D']:
   assert set(x['identity_checks'])==set(CAMERAS)
   for sid in CAMERAS:assert x['identity_checks'][sid]['float_max_error']==0 and x['identity_checks'][sid]['quantized_bytes_equal'] and sha(x['references'][sid]['file'])==x['references'][sid]['sha256']
 require('All4 fixed4-step/12-view-gradient blocks independently reproduce exact final PNG under unchanged bounds',g['status']=='completed_generate' and p['status']=='completed_predict',RUN/'generate/status.json')
 for sid in CAMERAS:
  mask=np.load(g['editable_masks'][sid]['file']);assert g['editable_masks'][sid]['binary'] and sha(g['editable_masks'][sid]['file'])==g['editable_masks'][sid]['sha256'] and np.array_equal(mask,np.load(p['editable_masks'][sid]['file']))
  actual=next(x for x in cal['rows'] if x['sample_id']==sid and x['variant']=='initial')
  with Image.open(actual['png']) as im:u=np.array(im.convert('RGB'))
  outside=~mask[0,0].astype(bool)
  for group in ['C','D']:
   row=next(r for r in p['groups'][group]['rows'] if r['sample_id']==sid)
   with Image.open(row['png']) as im:a=np.array(im.convert('RGB'))
   assert np.array_equal(a[outside],u[outside])
 require('Anchored groups reproduce actual UE at start and keep noneditable image pixels unchanged',True,RUN/'generate/status.json')
 proxy=load(RUN/'proxy_evaluation.json');actualgroups={};folders=state['native_folders']
 for group in ['A','B','C','D']:
  folder=Path(folders[group]);report=visual(folder);actualgroups[group]=report['rows'];frames+=report['rows']
  assert (RUN/'all_png_freeze.json').stat().st_mtime_ns<(folder/'plan.json').stat().st_mtime_ns
  for r in proxy['groups'][group]+report['rows']:assert r['texture_sha256']==g['groups'][group]['texture_sha256'] and r['sample_id'] in CAMERAS and sha(r['png'])==r['png_sha256']
  for r in p['groups'][group]['rows']:assert sha(r['full_proxy_png'])==r['full_proxy_sha256'] and sha(r['png'])==r['png_sha256']
 require('All four same-PNG proxy/UE arms rendered after joint PNG freeze and scored by same official detector',sum(len(v) for v in proxy['groups'].values())==12 and len(frames)==18,RUN/'four_group_evaluation.json')
 selection=load(RUN/'confirmation_selection.json');expected=select_confirmation(cal['calibration'],actualgroups)
 assert all(selection[k]==v for k,v in expected.items()) and selection['new_UE_images_before_confirmation']==18
 chosen=selection['chosen_group'];ra=visual(Path(folders['A_confirm']));rm=visual(Path(folders[chosen+'_confirm']));frames+=ra['rows']+rm['rows']
 assert selection['confirmation_pngs']=={k:g['groups'][k]['texture_sha256'] for k in ['A',chosen]}
 assert all(x['texture_sha256']==g['groups']['A']['texture_sha256'] for x in ra['rows']) and all(x['texture_sha256']==g['groups'][chosen]['texture_sha256'] for x in rm['rows'])
 for key in ['A_confirm',chosen+'_confirm']:assert (RUN/'confirmation_selection.json').stat().st_mtime_ns<(Path(folders[key])/'plan.json').stat().st_mtime_ns
 expected=confirmation_gate(cal['calibration'],cal['GS'],cal['GV'],actualgroups,chosen,ra['rows'],rm['rows'],selection);assert expected==load(RUN/'confirmation_gate.json')
 require('Preregistered one-modifier selection, A confirmation and strict all-view repeat/benefit gates recomputed',set(folders)=={'A','B','C','D','A_confirm',chosen+'_confirm'},RUN/'confirmation_gate.json')
 entries=load(RUN/'codec_entries.json');requests=0
 for entry in set(entries['entries'].values()):
  e=load(entry);assert sha(e['response'])==e['response_sha256'] and len(e['mips'])==10 and e['encoder']=='UE5 Oodle Texture' and e['oodle_effort']==20 and e['oodle_rdo']==0
  for m in e['mips']:assert sha(m['file'])==m['sha256']
  if Path(entry).is_relative_to(RUN):requests+=e['actual_new_requests']
 images=list(baseline.glob('images/**/*.png'))+list(RUN.glob('native_*/images/**/*.png'))
 require('Complete budget:6 baseline+12 factorial+6 confirmation, no hidden extra image or codec search',len(frames)==len(images)==state['new_UE_images']==24 and requests==entries['actual_new_requests']==state['actual_codec_requests']<=4,RUN/'codec_entries.json')
 oldrun=OLD/'run_20261030_080549_UTC';preserved=load(oldrun/'original_baseline_preservation.json');inventory=R/'archive/cleanup_20261030/original_inventory.json';resources=load(oldrun/'protected_resource_inventory_audit.json');assert sha(inventory)==resources['original_inventory_sha256']
 for name,row in preserved['files'].items():assert sha(R/name)==row['sha256']
 count=0
 for row in load(inventory):
  if row['old'].split('/')[0] not in {'MovieRenders','images','Truck','material_alignment','ue_transfer','prn_region_adapt','prn_weights_paperloss100_tmux'}:continue
  s=(R/row['old']).stat();assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==(row['device'],row['inode'],row['bytes'],row['mtime_ns']);count+=1
 assert count==resources['files_checked']
 require('Original313gray,249/61/3 split,100epoch weights and all protected files retained by hash/metadata',preserved['source_role_counts']=={'train':249,'validation':61,'monitored':3},inventory)
 negative=R/'experiments/sampling_response_20261030/evidence/supplement_stage2/20261030_051454_UTC/native/supplement_response_final_review.json'
 require('Earlier failed response and limited feedback conclusions unchanged',sha(negative)=='22fc959d8d92d8fc3727ee6a67a3787dfa792065af05f229aa096e52b4f9d831' and sha(R/'docs/results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md')=='dc767c4c4d7de3ed52b6036f5e8aa042c24357c37dba407222aadbd9c89a3d4b',negative)
 require('No PRN training, automatic60step or final6 use; developer images only',g['prn_updates']==p['prn_updates']==state['prn_updates']==state['final6_images_read']==0 and not cfg['final6_allowed_this_stage'] and not expected['final6_allowed'] and not expected['automatic_expansion_allowed'],RUN/'status.json')
 for worker in [g,p]:
  for path in worker['source_bindings']:
   if str(R/'MovieRenders')+'/' in path:assert Path(path).relative_to(R/'MovieRenders').parts[0] in CAMERAS
 contrasts={}
 for sid in CAMERAS:
  r={k:next(x for x in rows if x['sample_id']==sid) for k,rows in actualgroups.items()};contrasts[sid]={}
  for metric in ['loss','max_vehicle_candidate','max_all_candidate']:
   v={k:x[metric] for k,x in r.items()};contrasts[sid][metric]={'B-A':v['B']-v['A'],'C-A':v['C']-v['A'],'D-B':v['D']-v['B'],'D-C':v['D']-v['C'],'interaction_D-B-C+A':v['D']-v['B']-v['C']+v['A']}
 out={'status':'passed_complete_factorial_evidence_audit','created_utc':datetime.now(timezone.utc).isoformat(),'checks':checks,'dose':dose,'native_frames':frames,'factorial_contrasts':contrasts,'gate':expected,'source_sha256':sha(__file__),'all_four_png_freeze_sha256':sha(RUN/'all_png_freeze.json'),'selection_sha256':sha(RUN/'confirmation_selection.json'),'protocol_sha256':sha(B/'docs/FACTORIAL_PROTOCOL.md'),'protected_files_verified':count,'new_UE_images':24,'codec_new_requests':requests,'experiment_completed':True,'confirmed_real_detection_improvement':expected['confirmed_real_detection_improvement'],'attack_new_region_clearance_count':expected['new_all_class_clearance_count'],'generalization_tested':False,'final6_images_read':0,'automatic_expansion_allowed':False}
 save(RUN/'factorial_audit.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ['checks','dose','native_frames','factorial_contrasts','gate']},indent=2))
if __name__=='__main__':main()
