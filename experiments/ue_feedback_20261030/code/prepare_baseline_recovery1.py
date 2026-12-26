"""One explicit pre-image namespace correction; no retry of failed directory."""
from pathlib import Path
import json,hashlib,copy,os,subprocess,ast
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/ue_feedback_20261030';CODE=B/'code';ADAPTER=CODE/'native_adapter'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 assert not (B/'baseline_launch_recovery1.json').exists(),'Only one explicit startup correction permitted'
 prior=json.loads((B/'baseline_launch.json').read_text());failed=Path(prior['output']);state=json.loads((failed/'status.json').read_text())
 assert state['status']=='failed_stopped_no_retry' and not state['results'] and state['failed_job']=='3365_initial'
 assert not list(failed.rglob('*.png')) and not list(failed.glob('*_texture_binding.json')) and not list(failed.glob('*_pre_draw.json'))
 log=failed/'3365_initial_stdout.log';text=log.read_text(errors='replace')
 assert 'Replay import must use a dedicated new namespace' in text and not any(x in text for x in ['out of device memory','VK_ERROR_DEVICE_LOST','MoviePipelineLinearExecutorBase: Executing'])
 replay=Path('/data/zhurunze/ue-gray-migration/attack_inputs/replay_lit_attack_editor.py');source=replay.read_text()
 assert "namespace.startswith('/Game/TACOReplay/LitAttackTransient_')" in source
 old=json.loads((failed/'plan.json').read_text());new=copy.deepcopy(old);stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')
 out=B/('baseline_recovery1_'+stamp);out.mkdir(exist_ok=False)
 for job in new['jobs']:
  t=job['texture_replay'];t['transient_namespace']='/Game/TACOReplay/LitAttackTransient_UEFeedback_'+stamp+'_'+job['label']
  assert t['transient_namespace'].startswith('/Game/TACOReplay/LitAttackTransient_') and set(t['materials'])=={'0','3'}
  assert sha(t['png'])==t['png_sha256']
  for slot,asset in t['materials'].items():assert asset.startswith('/Game/TACOReplay/LitGrayNative') and asset.endswith('/MI_Neutral_'+slot+'.MI_Neutral_'+slot)
  assert sha('/data/zhurunze/ue-gray-migration/probe_inputs/probe_gray_streaming_editor.py')==t['approved_native_editor_sha256']
 watcher=CODE/'watch_baseline_recovery1.py';assert not watcher.exists()
 w=(CODE/'watch_baseline.py').read_text().replace("b'run_draw_capture.py'","b'run_draw_capture.py'").replace("B/'baseline_launch.json'","B/'baseline_launch_recovery1.json'").replace("B/'baseline_organizer_status.json'","B/'baseline_organizer_status_recovery1.json'")
 ast.parse(w);watcher.write_text(w)
 erratum=B/'docs/STARTUP_ERRATUM_01.md'
 for p in [Path(__file__),erratum,watcher,CODE/'evaluate_native.py']:new['bound_dependencies'][str(p)]=sha(p)
 new.update(created_utc=datetime.now(timezone.utc).isoformat(),purpose='Independent UE-feedback baseline; one documented pre-image namespace startup correction',startup_correction={'erratum_sha256':sha(erratum),'prior_failed_plan':str(failed/'plan.json'),'prior_failed_plan_sha256':sha(failed/'plan.json'),'prior_state_sha256':sha(failed/'status.json'),'prior_stdout_sha256':sha(log),'prior_images':0,'additional_startup_attempts_permitted':1,'further_recovery_permitted':False})
 dump(out/'plan.json',new)
 import sys;sys.path.insert(0,str(ADAPTER));from relocated_sources import source_sha
 assert all(source_sha(p)==h for p,h in new['bound_dependencies'].items())
 freeze={'protocol_sha256':sha(B/'docs/UE_FEEDBACK_PROTOCOL.md'),'configuration_sha256':sha(B/'protocol_config.json'),'erratum_sha256':sha(erratum),'baseline_plan_sha256':sha(out/'plan.json'),'frozen_before_new_png_or_detection':True,'created_utc':new['created_utc'],'source_sha256':sha(__file__),'sources':{str(p):sha(p) for p in [watcher,CODE/'evaluate_native.py',*ADAPTER.glob('*.py')]}}
 dump(B/'protocol_freeze_recovery1.json',freeze)
 env=os.environ.copy();env.pop('CUDA_VISIBLE_DEVICES',None);env['PYTHONDONTWRITEBYTECODE']='1'
 command=['/data/zhurunze/miniforge3-taco/envs/taco/bin/python','-u',str(ADAPTER/'run_draw_capture.py'),'--plan-dir',str(out)]
 with (out/'supervisor.log').open('x') as log:p=subprocess.Popen(command,cwd=B,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
 launch={'pid':p.pid,'output':str(out),'command':command,'plan_sha256':sha(out/'plan.json'),'detached':True,'prior_failed_launch':str(B/'baseline_launch.json'),'development_budget':24,'startup_correction_number':1};dump(B/'baseline_launch_recovery1.json',launch);dump(B/'baseline_active_launch.json',launch)
 env['CUDA_VISIBLE_DEVICES']=''
 with (B/'baseline_organizer_recovery1.log').open('x') as log:o=subprocess.Popen(['/data/zhurunze/miniforge3-taco/envs/taco/bin/python','-u',str(watcher)],cwd=B,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
 dump(B/'baseline_organizer_launch_recovery1.json',{'pid':o.pid,'detached':True});print(json.dumps({'capture':launch,'organizer_pid':o.pid},indent=2))
if __name__=='__main__':main()
