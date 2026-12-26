"""Audit the specific fixed6000 run, then seal its unique predeclared selection."""
from pathlib import Path
import collections,datetime,hashlib,json,math,os,time,traceback
import torch
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';O=B/'training_20261102_025516_UTC'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
Q=B/'data/training_completion_review_queue_status.json'
def main():
 assert not (B/'selected_corrector_freeze.json').exists(),'Never select again'
 save(Q,{'status':'waiting_specific6000_training_worker','pid':os.getpid(),'worker_pid':2220380})
 while True:
  state=load(O/'status.json')
  if state['status']=='completed_shared6000_training_and_single_development_selection':break
  assert not state['status'].startswith('failed'),state
  assert 'run_shared_training.py' in Path('/proc/2220380/cmdline').read_bytes().decode(),'Specific worker missing; no restart'
  time.sleep(3)
 assert state['steps_completed']==6000 and state['PRN_updates']==state['new_UE_frames']==0
 source=load(B/'training_source_freeze.json')
 for p,h in source['bindings'].items():assert sha(p)==h,p
 quality=load(B/'training_quality_admission.json');data=load(B/'data/source_review_and_split.json');excluded=set(quality['technical_quarantine_ids']);pairs=collections.defaultdict(set)
 for row in data['groups']['fit']:
  if row['sample_id'] not in excluded:assert row['original_PRN_role']=='train';pairs[row['sample_id']].add(row['texture_sha256'])
 anchor_ids={r['sample_id'] for r in load(B/'data/original_anchor_manifest.json')['rows'] if r['sample_id'] not in excluded};assert len(anchor_ids)==247
 updates=[json.loads(s) for s in (O/'updates.jsonl').read_text().splitlines()];assert len(updates)==6000;visits=collections.Counter();anchors=collections.Counter();response_visits=collections.Counter()
 for step,row in enumerate(updates,1):
  assert row['step']==step and row['appearance_texture_sha256'] in pairs[row['appearance_camera']]
  a,b=row['response_texture_sha256'];assert a!=b and {a,b}<=pairs[row['response_camera']]
  assert row['original_anchor_camera'] in anchor_ids
  assert all(math.isfinite(row[k]) for k in ['loss','appearance','response','original_anchor'])
  assert abs(row['loss']-row['appearance']-row['response']-.25*row['original_anchor'])<1e-6
  visits[row['appearance_camera']]+=1;anchors[row['original_anchor_camera']]+=1;response_visits[row['response_camera']]+=1
 selected=load(O/'selected_model.json');assert selected['training_updates']==6000 and len(selected['all_candidates'])==4
 initial=torch.load(O/'initial_state.pt',weights_only=True,map_location='cpu');reviewed=[]
 for step,candidate in zip([1000,2000,4000,6000],selected['all_candidates']):
  assert candidate['step']==step and sha(candidate['checkpoint'])==candidate['checkpoint_sha256'] and sha(candidate['evaluation'])==candidate['evaluation_sha256']
  p=torch.load(candidate['checkpoint'],weights_only=True,map_location='cpu');assert p['step']==step and p['source_freeze_sha256']==sha(B/'training_source_freeze.json');assert set(p['model'])==set(initial)
  assert sum(v.numel() for v in p['model'].values())==4707 and all(torch.isfinite(v).all() for v in p['model'].values())
  assert {int(v['step']) for v in p['optimizer']['state'].values()}=={step}
  e=load(candidate['evaluation']);dual=e['validation_cross_camera_cross_texture'];rows=dual['rows'];response=dual['response_rows'];assert len(rows)==28 and len(response)==14
  assert len({r['sample_id'] for r in rows})==14 and not {r['sample_id'] for r in rows}&set(pairs)
  assert {r['texture_sha256'] for r in rows}==set(data['held_out_texture_sha256'])
  for row in rows:
   for k in range(2):
    true=sum(v[k] for v in row['UE_raw_V_S_each_repeat'])/len(row['UE_raw_V_S_each_repeat']);bias=abs(row['predicted_raw_V_S'][k]-true);assert abs(bias-row['absolute_raw_bias_V_S'][k])<1e-12
  raw=sum(sum(r['absolute_raw_bias_V_S']) for r in rows)/(2*len(rows));resp=sum(r['response_MAE'] for r in response)/len(response);image=sum(r['image_MAE'] for r in rows)/len(rows)
  rank=[raw,resp,image,step];assert all(abs(x-y)<1e-12 for x,y in zip(rank,candidate['rank']))
  assert {r['sample_id'] for r in e['original_training_preservation']}==anchor_ids
  reviewed.append({'step':step,'rank':rank,'checkpoint_sha256':candidate['checkpoint_sha256'],'mean_anchor_regression':e['original_training_mean_regression'],'worst_anchor_regression':e['original_training_worst_regression']})
 chosen=min(selected['all_candidates'],key=lambda r:tuple(r['rank']));assert selected['selected']==chosen==state['selected']
 proof={'status':'passed_complete6000_role_loss_Adam_four_checkpoint_and_selection_arithmetic_review','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'updates_checked':6000,'appearance_visits':dict(visits),'response_visits':dict(response_visits),'original_anchor_visits':dict(anchors),'checkpoints':reviewed,'selected_step':chosen['step'],
  'selected_model_json_sha256':sha(O/'selected_model.json'),'training_source_freeze_sha256':sha(B/'training_source_freeze.json'),'updates_sha256':sha(O/'updates.jsonl'),'source_sha256':sha(__file__),'model_or_detector_forward_calls':0,
  'scope':'Actual6000 log roles, loss arithmetic, saved model/Adam tensors, metric/selection arithmetic; not fresh inference replay of all evaluation pixels','attack_or_generalization_success_claimed':False}
 save(B/'data/training_completion_independent_review.json',proof)
 frozen={'status':'frozen_unique_shared_corrector_after_fixed6000_training','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'selected':chosen,'training_updates':6000,'model_selection_source':str(O/'selected_model.json'),'model_selection_sha256':sha(O/'selected_model.json'),'independent_review_sha256':sha(B/'data/training_completion_independent_review.json'),'training_source_freeze_sha256':sha(B/'training_source_freeze.json'),'method':'single4707_parameter_shared_spatial_residual_no_camera_ID_or_per_camera_learned_state','real_UE_attack_validated':False,'new_final_inputs_opened':False}
 save(B/'selected_corrector_freeze.json',frozen);save(Q,{'status':'completed_independent6000_review_and_unique_corrector_freeze','pid':os.getpid(),'selected_step':chosen['step'],'selected_corrector_freeze_sha256':sha(B/'selected_corrector_freeze.json')});print(json.dumps(load(Q)),flush=True)
try:main()
except BaseException:save(Q,{'status':'failed_stopped_no_retry','pid':os.getpid(),'error':traceback.format_exc()});raise
