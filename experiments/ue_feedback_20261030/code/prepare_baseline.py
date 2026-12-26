"""Prepare the frozen six-frame baseline with relocated, audited UE adapters."""
from pathlib import Path
import copy,hashlib,json,zipfile,subprocess,os,ast
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/ue_feedback_20261030'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
 assert not (B/'baseline_launch.json').exists(),'Do not repeat an already attempted plan'
 source=R/'experiments/sampling_response_20261030/evidence/supplement_stage2/20261030_051454_UTC/native/plan.json'
 template=json.loads(source.read_text());protocol=B/'docs/UE_FEEDBACK_PROTOCOL.md'
 code=B/'code';adapters=code/'native_adapter';adapters.mkdir(exist_ok=False)
 with zipfile.ZipFile(R/'archive/server_legacy_source_20261030.zip') as z:
  originals={n:z.read('sampling_response_branch/'+n) for n in ['draw_capture_core.py','run_draw_capture.py','ue_draw_probe_editor.py']}
 for name,data in originals.items():
  text=data.decode()
  if name=='draw_capture_core.py':
   old="def sha(path):\n    return hashlib.sha256(Path(path).read_bytes()).hexdigest()"
   assert old in text;text=text.replace(old,'from relocated_sources import source_sha as sha',1)
   old="Path('/data/zhurunze/TACO_Reproduction/sampling_response_branch/ue_draw_probe_editor.py')"
   assert old in text;text=text.replace(old,"Path(__file__).with_name('ue_draw_probe_editor.py')",1)
   text=text.replace('/data/zhurunze/TACO_Reproduction/sampling_response_branch/runtime_probe_builds/','/data/zhurunze/TACO_Reproduction/experiments/sampling_response_20261030/evidence/runtime_probe_builds/')
  ast.parse(text);(adapters/name).write_text(text)
 helper='''from pathlib import Path
import hashlib,json,zipfile
R=Path('/data/zhurunze/TACO_Reproduction')
MAP=json.loads((R/'archive/cleanup_20261030/plan.json').read_text())
ZIP=R/'archive/server_legacy_source_20261030.zip'
def resolve(path):
 p=Path(path)
 if p.exists():return p
 if p.is_relative_to(R):
  rel=str(p.relative_to(R))
  for row in sorted(MAP['files'],key=lambda x:len(x['old']),reverse=True):
   if rel==row['old'] and '::' not in row['new']:return R/row['new']
  for row in sorted(MAP['directory_moves'],key=lambda x:len(x['old']),reverse=True):
   if rel.startswith(row['old']+'/'):return R/(row['new']+rel[len(row['old']):])
 return p
def source_sha(path):
 p=Path(path)
 if p.is_relative_to(R):
  rel=str(p.relative_to(R))
  with zipfile.ZipFile(ZIP) as z:
   if rel in z.namelist():return hashlib.sha256(z.read(rel)).hexdigest()
 return hashlib.sha256(resolve(p).read_bytes()).hexdigest()
'''
 (adapters/'relocated_sources.py').write_text(helper)
 # This adapter validates historical source hashes from their archived snapshots,
 # while newly executed driver/editor files are explicitly bound below.
 stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out=B/('baseline_'+stamp);out.mkdir()
 anchor=R/'experiments/sampling_response_20261030/evidence/supplement_stage2/20261030_051454_UTC/anchor.png'
 assert sha(anchor)=='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f'
 initial=B/'initial.png';initial.write_bytes(anchor.read_bytes())
 configuration={'method':'UE feedback assisted texture optimization','protocol_sha256':sha(protocol),'development':['3365','2128','1636'],'final_holdout':['1377','4010','0437','4904','3043','4161'],'initial_sha256':sha(initial),'max_checkpoints':4,'steps_per_checkpoint':4,'step_rms_255':.25,'step_max_255':1.,'block_rms_255':1.,'block_max_255':4.,'global_rms_255':2.,'global_max_255':8.,'consecutive_rejections_stop':2,'development_render_budget':24,'conditional_final_render_budget':12,'codec_request_budget':9,'acceptance_margin':'e_i=max(.10,3*abs(L0r_i-L0_i)); E=max(.10,mean(e_i))','final_gate':'reliable accepted improvement plus >=5% mean loss reduction and >=1 new vehicle suppression or all-class clearance; no new failure','initialization_source':str(anchor),'legacy_plan_sha256':sha(source),'created_utc':datetime.now(timezone.utc).isoformat()}
 dump(B/'protocol_config.json',configuration)
 jobs=[]
 for sid in configuration['development']:
  old=next(x for x in template['jobs'] if x['sample_id']==sid and x['variant']=='anchor')
  for variant in ('initial','initial_repeat'):
   j=copy.deepcopy(old);j.update(label=sid+'_'+variant,variant=variant)
   j['texture_replay'].update(png=str(initial),png_sha256=sha(initial),transient_namespace='/Game/TACOReplay/UEFeedback_'+stamp+'_'+j['label']);jobs.append(j)
 bindings=copy.deepcopy(template['bound_dependencies'])
 for p in [Path(__file__),protocol,B/'protocol_config.json',B/'docs/CACHED_LOSS_DECISION.md',initial,*adapters.glob('*.py')]:bindings[str(p)]=sha(p)
 plan=copy.deepcopy(template);plan.update(jobs=jobs,driver_sha256=sha(adapters/'draw_capture_core.py'),editor_sha256=sha(adapters/'ue_draw_probe_editor.py'),bound_dependencies=bindings,purpose='Independent UE-feedback optimization v1: initial/repeat six frames only; no candidates or final6',created_utc=configuration['created_utc'],response_protocol_file=str(protocol),response_protocol_sha256=sha(protocol),new_frame_budget_total=24,current_stage_frames=6,previous_stage_frames=0,new_final_holdout_images_read=0,source_adapter_lineage={n:hashlib.sha256(v).hexdigest() for n,v in originals.items()})
 dump(out/'plan.json',plan)
 import sys
 sys.path.insert(0,str(adapters));from relocated_sources import source_sha
 bad=[str(p) for p,h in bindings.items() if source_sha(p)!=h]
 assert not bad,('Source binding mismatch',bad)
 dump(B/'protocol_freeze.json',{'protocol_sha256':sha(protocol),'configuration_sha256':sha(B/'protocol_config.json'),'sources':{str(p):sha(p) for p in [Path(__file__),*adapters.glob('*.py')]},'baseline_plan_sha256':sha(out/'plan.json'),'frozen_before_new_ue':True,'created_utc':datetime.now(timezone.utc).isoformat()})
 env=os.environ.copy();env.pop('CUDA_VISIBLE_DEVICES',None);env['PYTHONDONTWRITEBYTECODE']='1'
 command=['/data/zhurunze/miniforge3-taco/envs/taco/bin/python','-u',str(adapters/'run_draw_capture.py'),'--plan-dir',str(out)]
 with (out/'supervisor.log').open('x') as log:p=subprocess.Popen(command,cwd=B,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
 launch={'pid':p.pid,'output':str(out),'plan_sha256':sha(out/'plan.json'),'command':command,'detached':True,'baseline_budget':6,'total_development_budget':24};dump(B/'baseline_launch.json',launch);print(json.dumps(launch,indent=2))
if __name__=='__main__':main()
