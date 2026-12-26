"""Seal actual data/QA provenance and launch exactly one detached6000-step run."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 assert not (B/'training_launch.json').exists(),'Single formal initialization already launched; do not rerun'
 qa=load(B/'data/original_anchor_actual_QA.json');paired=load(B/'data/actual_QA_complete41.json');audit=load(B/'data/original_anchor_independent_review.json')
 assert qa['actual_visual_review_complete'] and qa['cameras_viewed']==249 and paired['all_actual_visual_review_complete']
 O=B/'original_anchor_cache_20261102_023638_UTC';P=B/'input_cache_20261102_023042_UTC';assert sha(O/'manifest.json')==qa['source_anchor_manifest_sha256']==audit['original_anchor_manifest_sha256']
 for row in qa['sheets']:
  assert row['actually_viewed'] and sha(row['file'])==row['sha256']
  for original in row['source_bindings']:assert sha(original['source_panel'])==original['source_panel_sha256']
 for sid,row in qa['close_views'].items():
  server=R/'MovieRenders'/sid/('LS_TruckRendering.rgb.'+sid+'.png');assert sha(server)==row['sha256']
 assert load(B/'data/input_cache_independent_review.json')['fit_pairs']==95
 excluded=sorted(qa['technical_quarantine']);assert excluded==['0708','1162']
 quality={'status':'frozen_actual_quality_and_role_admission','all_training_data_QA_complete':True,'original_anchor_QA_complete':True,'validation_or_monitored_used_in_fit':False,
 'technical_quarantine_ids':excluded,'anchor_fit_count':247,'adversarial_fit_pair_count':95,'adversarial_fit_cameras':26,
 'original_role_counts_unchanged':{'train':249,'validation':61,'monitored':3},'source_bindings':{str(B/'data/original_anchor_actual_QA.json'):sha(B/'data/original_anchor_actual_QA.json'),str(B/'data/actual_QA_complete41.json'):sha(B/'data/actual_QA_complete41.json')}}
 save(B/'training_quality_admission.json',quality)
 paths=[B/'code'/name for name in ['run_shared_training.py','shared_residual.py','corrector_losses.py','freeze_and_launch_training.py']]
 paths += [B/'docs/CORRECTOR_TRAINING_RULES.md',B/'docs/TECHNICAL_QA_POLICY.md',B/'training_quality_admission.json',B/'data/source_review_and_split.json',B/'data/original_anchor_actual_QA.json',B/'data/actual_QA_complete41.json',B/'data/input_cache_independent_review.json',B/'data/original_anchor_independent_review.json',P/'manifest.json',O/'manifest.json',B/'render_budget_freeze.json',B/'new_test_ids_freeze.json',R/'yolov8x.pt',R/'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt']
 freeze={'status':'frozen_single_shared_corrector_training_execution','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'training_updates':6000,'seed':20261102,'checkpoints':[1000,2000,4000,6000],'bindings':{str(p):sha(p) for p in paths},'new_native_training_budget':0}
 save(B/'training_source_freeze.json',freeze)
 snap=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);candidates=[]
 for line in snap.splitlines():
  idx,uuid,free,util=[v.strip() for v in line.split(',')]
  if int(free)>=20000 and int(util)<=5:candidates.append((int(free),int(idx),uuid))
 assert candidates,'No idle eligible GPU; no intervention and no training initialization'
 free,index,uuid=max(candidates);preflight=B/'training_gpu_preflight.json';save(preflight,{'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'snapshot':snap,'physical_index':index,'uuid':uuid,'free_mib':free,'foreign_process_action':'log_only_no_proactive_yield'})
 out=B/('training_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_UTC'))
 job={'output':str(out),'pair_cache':str(P),'anchor_cache':str(O),'source_freeze':str(B/'training_source_freeze.json'),'quality_admission':str(B/'training_quality_admission.json'),'gpu_preflight':str(preflight)};save(B/'training_job.json',job)
 with (B/'data/training_worker.log').open('x') as log:
  worker=subprocess.Popen([PY,'-u',str(B/'code/run_shared_training.py'),str(B/'training_job.json')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 save(B/'training_launch.json',{'status':'launched_single_fixed6000_training','pid':worker.pid,'output':str(out),'gpu':load(preflight),'source_freeze_sha256':sha(B/'training_source_freeze.json'),'job_sha256':sha(B/'training_job.json'),'new_native_frames':0})
 print(json.dumps(load(B/'training_launch.json')))
if __name__=='__main__':main()
