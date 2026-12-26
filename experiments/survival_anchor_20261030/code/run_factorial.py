"""One detached factorial; all PNGs frozen before candidate UE; explicit visual holds."""
import os,sys,time,copy,subprocess,traceback
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/survival_anchor_20261030'
sys.path[:0]=[str(OLD/'code'),str(OLD/'code/native_adapter')]
from feedback_common import load,save,sha,admit_gpu,CAMERAS,check_bounds,rgb
from relocated_sources import source_sha
from factorial_gates import select_confirmation,confirmation_gate
PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python'
OUT=Path(sys.argv[1]);OUT.mkdir(exist_ok=False)
baseline=Path(load(B/'baseline_launch.json')['output']);cfg=load(B/'frozen/config.json')
state={'status':'starting','pid':os.getpid(),'output':str(OUT),'baseline':str(baseline),'source_sha256':sha(__file__),'new_UE_images':6,'final6_images_read':0,'prn_updates':0,'native_folders':{}}
def persist():save(OUT/'status.json',state)
def now():return datetime.now(timezone.utc).isoformat()
def run(command,log):
 env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'};env.pop('CUDA_VISIBLE_DEVICES',None)
 with Path(log).open('x') as f:
  p=subprocess.Popen(command,cwd=B,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
  state.update(child_pid=p.pid,child_command=command);persist();rc=p.wait()
 assert rc==0,('Child failed; stop without retry',command,rc,str(log))
def visual(folder):
 review=load(folder/'contract_review.json');p=folder/'visual_review.json'
 while not p.exists():
  state.update(status='waiting_for_actual_visual_review',visual_folder=str(folder));persist();time.sleep(10)
 x=load(p);assert x['status']=='passed' and x['panel_sha256']==review['panel_sha256']==sha(folder/'qa_all_development.png') and x['plan_sha256']==sha(folder/'plan.json')
 assert x['reviewed_png_sha256']=={r['label']:r['png_sha256'] for r in review['rows']}
 return sha(p)
def worker(mode,extra):
 state['status']='admitting_'+mode;persist();admit_gpu(OUT/(mode+'_gpu_preflight.json'))
 job={'mode':mode,'output':str(OUT/mode),'baseline':str(baseline),'gpu_preflight':str(OUT/(mode+'_gpu_preflight.json')),**extra};save(OUT/(mode+'_job.json'),job)
 state['status']='running_'+mode;persist();run([PY,'-u',str(B/'code/factorial_worker.py'),str(OUT/(mode+'_job.json'))],OUT/(mode+'.log'))
 result=load(OUT/mode/'status.json');assert result['status']=='completed_'+mode and result['checkpoint_state_unchanged'];return result
def native(key,group,generation):
 folder=OUT/('native_'+key);folder.mkdir();template=load(baseline/'plan.json');jobs=[]
 for sid in CAMERAS:
  j=copy.deepcopy(next(x for x in template['jobs'] if x['sample_id']==sid and x['variant']=='initial'));j.update(label=sid+'_'+key,variant=key)
  g=generation['groups'][group];j['texture_replay'].update(png=g['texture_png'],png_sha256=g['texture_sha256'],transient_namespace='/Game/TACOReplay/LitAttackTransient_Factorial_'+OUT.name+'_'+sid+'_'+key);jobs.append(j)
 bound=copy.deepcopy(template['bound_dependencies'])
 for p in [OUT/'generation_manifest.json',OUT/'all_png_freeze.json',OUT/'generate/status.json',OUT/'predict/status.json',OUT/'proxy_evaluation.json',B/'code/run_factorial.py',B/'code/factorial_worker.py',B/'code/factorial_gates.py']:
  bound[str(p)]=sha(p)
 if 'confirm' in key:bound[str(OUT/'confirmation_selection.json')]=sha(OUT/'confirmation_selection.json')
 bound[g['texture_png']]=g['texture_sha256'];assert all(source_sha(p)==h for p,h in bound.items())
 plan=copy.deepcopy(template);plan.update(status='prepared_frozen_factorial',jobs=jobs,bound_dependencies=bound,purpose='Preregistered fixed4step '+key+' PNG, all4 frozen before first candidate',created_utc=now(),current_stage_frames=3,previous_stage_frames=state['new_UE_images'],new_frame_budget_total=24)
 assert state['new_UE_images']+3<=24;save(folder/'plan.json',plan);state['native_folders'][key]=str(folder);state.update(status='native_running_'+key);persist()
 run([PY,'-u',str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)],folder/'supervisor.log')
 assert load(folder/'status.json')['status']=='completed_awaiting_quality_and_memory_review'
 state['new_UE_images']+=3;state['status']='cpu_scoring_'+key;persist()
 from evaluate_factorial import evaluate
 from review_native import inspect
 result=evaluate(folder);inspect(folder,baseline);visual(folder);return result['rows']
def main():
 assert load(baseline/'status.json')['status']=='completed_awaiting_quality_and_memory_review';visual(baseline)
 assert load(B/'frozen/freeze.json')['new_UE_images_at_freeze']==0
 sources=[*B.joinpath('code').glob('*.py'),B/'frozen/config.json',B/'frozen/freeze.json',B/'docs/FACTORIAL_PROTOCOL.md',baseline/'official_evaluation.json',baseline/'contract_review.json',baseline/'visual_review.json',OLD/'code/encode_one.py',OLD/'code/feedback_common.py']
 manifest={'status':'frozen_before_group_generation','created_utc':now(),'new_UE_images':6,'source_bindings':{str(p):sha(p) for p in sources},'initial_codec_entry':str(OLD/'run_20261030_080549_UTC/checkpoint_03/feedback_codec/entry.json'),'initial_texture_sha256':cfg['initial_sha256'],'config_sha256':sha(B/'frozen/config.json'),'frame_limit':24,'no_retry':True}
 manifest['initial_codec_entry_sha256']=sha(manifest['initial_codec_entry']);save(OUT/'generation_manifest.json',manifest)
 g=worker('generate',{'initial_codec_entry':manifest['initial_codec_entry']})
 for x in g['groups'].values():
  assert len(x['steps'])==4 and x['view_gradients']==12 and sha(x['texture_png'])==x['texture_sha256'] and check_bounds(rgb(x['texture_png']),rgb(cfg['initial_png']),rgb(cfg['global_reference_png']))
 frozen={'status':'all_four_final_png_frozen_before_any_candidate_UE','created_utc':now(),'new_UE_images_so_far':6,'groups':{k:{'png':v['texture_png'],'sha256':v['texture_sha256']} for k,v in g['groups'].items()},'generation_status_sha256':sha(OUT/'generate/status.json'),'generation_manifest_sha256':sha(OUT/'generation_manifest.json')};save(OUT/'all_png_freeze.json',frozen)
 entries={};byhash={cfg['initial_sha256']:manifest['initial_codec_entry']};requests=0
 for group in ['A','B','C','D']:
  x=g['groups'][group];h=x['texture_sha256']
  if h not in byhash:
   state['status']='encoding_'+group;persist();folder=OUT/('codec_'+group)
   run([PY,'-u',str(OLD/'code/encode_one.py'),x['texture_png'],str(folder)],OUT/('encode_'+group+'.log'));byhash[h]=str(folder/'entry.json');requests+=1
  entries[group]=byhash[h]
 assert requests<=4;save(OUT/'codec_entries.json',{'entries':entries,'actual_new_requests':requests,'created_utc':now()})
 p=worker('predict',{'generation_status':str(OUT/'generate/status.json'),'codec_entries':entries})
 state['status']='scoring_same_png_proxy_cpu';persist()
 from evaluate_factorial import Evaluator
 evaluator=Evaluator();proxy={}
 for group in ['A','B','C','D']:
  proxy[group]=[]
  for row in p['groups'][group]['rows']:
   assert sha(row['png'])==row['png_sha256'];r=evaluator.measure(row['png'],row['sample_id']);r.update(sample_id=row['sample_id'],group=group,texture_sha256=row['texture_sha256'],image_basis='anchored_proxy_delta' if cfg['groups'][group]['anchor'] else 'full_proxy');proxy[group].append(r)
 save(OUT/'proxy_evaluation.json',{'status':'completed_same_png_official_cpu_proxy_evaluation','groups':proxy,'detector_sha256':sha(R/'yolov8x.pt'),'metric_source_sha256':sha(B/'code/evaluate_factorial.py')});del evaluator
 groups={}
 for group in ['A','B','C','D']:groups[group]=native(group,group,g)
 save(OUT/'four_group_evaluation.json',{'groups':groups,'created_utc':now()})
 cal=load(baseline/'official_evaluation.json');selection=select_confirmation(cal['calibration'],groups);selection.update(created_utc=now(),all_png_freeze_sha256=sha(OUT/'all_png_freeze.json'),four_group_evaluation_sha256=sha(OUT/'four_group_evaluation.json'),confirmation_pngs={x:g['groups'][x]['texture_sha256'] for x in ['A',selection['chosen_group']]},new_UE_images_before_confirmation=18,source_sha256=sha(B/'code/factorial_gates.py'));save(OUT/'confirmation_selection.json',selection)
 a=native('A_confirm','A',g);m=native(selection['chosen_group']+'_confirm',selection['chosen_group'],g)
 gate=confirmation_gate(cal['calibration'],cal['GS'],cal['GV'],groups,selection['chosen_group'],a,m,selection);save(OUT/'confirmation_gate.json',gate)
 assert state['new_UE_images']==24 and all(sha(p)==h for p,h in manifest['source_bindings'].items())
 state.update(status='completed_factorial_and_confirmation_pending_final_audit',finished_utc=now(),chosen_group=selection['chosen_group'],confirmed_real_detection_improvement=gate['confirmed_real_detection_improvement'],automatic_expansion_allowed=False,final6_allowed=False,actual_codec_requests=requests);persist()
try:main()
except BaseException:
 state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
