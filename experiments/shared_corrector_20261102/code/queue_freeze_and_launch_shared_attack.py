"""Detached single-launch queue. No model/texture retries, no dummy GPU occupancy."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,time,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python';Q=B/'data/attack_launch_queue_status.json'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')

def main():
 assert not (B/'attack_source_freeze.json').exists() and not (B/'stage_launch.json').exists()
 paths=list((B/'code').glob('*.py'))+[B/n for n in ['attack_design_freeze.json','render_budget_freeze.json','new_test_ids_freeze.json','selected_corrector_freeze.json','training_source_freeze.json','data/shared_execution_contract_review.json','data/shared_metric_equivalence_review.json']]
 bindings={str(p):sha(p) for p in paths};save(B/'data/attack_queue_source_snapshot.json',bindings)
 handle=int(sys.argv[1]);save(Q,{'status':'waiting_specific_shared_preflight','pid':os.getpid(),'preflight_pid':handle})
 while not (B/'shared_gradient_preflight_review.json').exists():
  status=load(B/'data/shared_gradient_preflight_queue_status.json');assert status['pid']==handle and not status['status'].startswith('failed'),status
  assert 'queue_shared_gradient_preflight.py' in Path('/proc/%d/cmdline'%handle).read_bytes().decode(),'Missing specific preflight handle; no auto-restart'
  time.sleep(5)
 pf=load(B/'shared_gradient_preflight_review.json');assert pf['status'].startswith('passed_single_actual_coded') and pf['texture_updates']==pf['new_UE_frames']==0 and pf['new_test_inputs_opened'] is False
 for p,h in bindings.items():assert sha(p)==h,p
 bindings.update(load(B/'training_source_freeze.json')['bindings']);bindings.update(pf['source_bindings'])
 bindings[str(B/'shared_gradient_preflight_review.json')]=sha(B/'shared_gradient_preflight_review.json')
 sets=load(pf['candidate_sets']);bindings[pf['candidate_sets']]=pf['candidate_sets_sha256'];assert len(sets['sets'])==26
 for camera in sets['sets'].values():
  assert len(camera)==8
  for row in camera.values():bindings[row['file']]=row['sha256']
 # Bind the unchanged downstream native/codec/decision implementations too.
 for folder in [R/'experiments/ue_generalization_20261101/code',R/'experiments/ue_generalization_20261101/code/native_adapter']:
  for p in folder.glob('*.py'):bindings[str(p)]=sha(p)
 for name in ['ue_codec_online_editor.py','ue_codec_client.py','attack_losses.py','uv_sampling.py','editable_regions.py','renderer.py','dataset.py','check_attack_baseline.py','prn_texture_preserve.py','attack_lit_gray_texture.py']:
  p=R/'code'/name;bindings[str(p)]=sha(p)
 for name in ['select_ue_guarded_gpu.py','run_lit_gray_collector.py']:
  p=Path('/data/zhurunze/ue-gray-migration')/name
  if p.exists():bindings[str(p)]=sha(p)
 for p,h in bindings.items():assert sha(p)==h,p
 assert not (B/'selected_texture_freeze.json').exists() and not (B/'test_context_manifest.json').exists()
 freeze={'status':'frozen_once_full_shared2560_and160_native_execution','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'shared_gradient_preflight_passed':True,'new_final_inputs_opened':False,'PRN_frozen':True,'shared_corrector_frozen':True,'texture_updates_max':2560,'new_native_frames_max':160,'no_automatic_retry_or_branch':True,'bindings':bindings}
 save(B/'attack_source_freeze.json',freeze)
 out=B/('attack_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_UTC'))
 with (B/'data/attack_stage_worker.log').open('x') as log:
  p=subprocess.Popen([PY,'-u',str(B/'code/run_shared_attack_stage.py'),str(out)],cwd=B,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 save(B/'stage_launch.json',{'pid':p.pid,'output':str(out),'attack_source_freeze_sha256':sha(B/'attack_source_freeze.json'),'queue_pid':os.getpid(),'detached_from_SSH':True})
 started=time.monotonic()
 while not (out/'status.json').exists():
  assert p.poll() is None,'Controller exited before initial status; no automatic retry'
  assert time.monotonic()-started<120,'Controller initial status timeout; inspect same PID, never restart blindly'
  time.sleep(1)
 save(Q,{'status':'launched_unique_full_shared_attack_stage','pid':os.getpid(),'stage_pid':p.pid,'output':str(out)})
try:main()
except BaseException:save(Q,{'status':'failed_stopped_no_retry','pid':os.getpid(),'error':traceback.format_exc()});raise
