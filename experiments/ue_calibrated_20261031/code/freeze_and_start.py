"""Verify all sources/inputs and preflight, then start exactly one detached full protocol."""
from stage_common import *
import os,subprocess,ast
from datetime import datetime,timezone
def main():
 assert not (B/'launch.json').exists() and not (B/'execution_source_freeze.json').exists();pre=B/'preflight_canonical_anchors';assert load(pre/'status.json')['status']=='passed24_canonical_actual_coded_anchors_48_exact_UE_inputs';assert not Path('/proc/'+str(load(pre/'status.json')['pid'])+'/cmdline').exists()
 for p,h in load(pre/'source_snapshot.json')['bindings'].items():assert sha(p)==h,(p,'Changed after canonical preflight')
 bindings={**load(PARENT/'optimization_source_freeze.json')['bindings'],**load(B/'protocol_freeze.json')['bindings']}
 for p in (B/'code').glob('*.py'):ast.parse(p.read_text(),filename=str(p));bindings[str(p)]=sha(p)
 for p in [B/'protocol_freeze.json',B/'initial_calibration_sources.json',B/'NUMERICAL_EXECUTION_RULES.json',PARENT/'optimization_source_freeze.json',PARENT/'resident_levels.json',PARENT/'selected_png_freeze.json',PARENT/'completion_status.json',PARENT/'evidence/goal_completion_audit.json',pre/'status.json',pre/'anchor_cache/manifest.json',pre/'source_snapshot.json',B/'evidence/contract_tests.json',B/'preflight_actual_anchors/status.json',B/'preflight_actual_anchors/result.json',B/'diagnostic_anchor_modes/result.json']:bindings[str(p)]=sha(p)
 for anchor in load(pre/'anchor_cache/manifest.json')['anchors']:
  for row in anchor['rows'].values():bindings[row['full_proxy']['png']]=row['full_proxy']['png_sha256']
 for p in (B/'diagnostic_anchor_modes').glob('*.png'):bindings[str(p)]=sha(p)
 previous=load(PARENT/'completion_status.json');assert sha(previous['report'])==previous['report_sha256'];bindings[previous['report']]=previous['report_sha256'];assert load(B/'evidence/contract_tests.json')['status']=='passed' and load(B/'evidence/contract_tests.json')['tests']==10
 for anchor in load(B/'initial_calibration_sources.json')['anchors']:
  bindings[anchor['texture']]=anchor['texture_sha256'];bindings[anchor['codec_entry']]=anchor['codec_entry_sha256']
  for row in anchor['rows'].values():
   bindings[row['full_proxy']['png']]=row['full_proxy']['png_sha256'];bindings[row['editable_mask']]=row['editable_mask_sha256'];bindings[row['survival_candidate_mask']]=row['survival_candidate_mask_sha256']
   for u in row['native']:bindings[u['png']]=u['png_sha256']
 for row in load(B/'new_test_ids_freeze.json')['rows']:
  for key in ['metadata','mask']:bindings[row[key]]=row[key+'_sha256']
 for p in (B/'history/pre_numerical_revision').rglob('*'):
  if p.is_file():bindings[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in bindings.items());assert sha(B/'frozen/initial.png')==CFG['initial_png_sha256'];freeze={'status':'frozen_all_sources_before_first_new_gradient_or_UE','created_utc':datetime.now(timezone.utc).isoformat(),'bindings':bindings,'new_texture_updates':0,'new_UE_frames':0,'protocol_revision':1,'legacy_exact_replay_failure_preserved':True};save(B/'execution_source_freeze.json',freeze)
 stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out=B/('run_'+stamp);out.mkdir(exist_ok=False);log=out/'coordinator.log'
 with log.open('x') as f:proc=subprocess.Popen([PY,'-u',str(B/'code/run_stage.py'),str(out)],cwd=B,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 save(B/'launch.json',{'pid':proc.pid,'output':str(out),'log':str(log),'source_sha256':sha(B/'code/run_stage.py'),'execution_source_freeze_sha256':sha(B/'execution_source_freeze.json'),'new_native_budget_maximum':90,'detached':True});print('Started complete fixed protocol',proc.pid,str(out),flush=True)
if __name__=='__main__':main()
