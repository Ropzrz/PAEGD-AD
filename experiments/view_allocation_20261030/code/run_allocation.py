"""Detached two-arm fixed27-frame experiment; source/PNG freeze precedes all newUE."""
import os,sys,copy,subprocess,time,traceback
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';PRE=R/'experiments/survival_anchor_20261030';B=R/'experiments/view_allocation_20261030';sys.path[:0]=[str(OLD/'code'),str(OLD/'code/native_adapter'),str(PRE/'code')]
from feedback_common import sha,load,save,admit_gpu,CAMERAS
from relocated_sources import source_sha
from allocation_gates import evaluate as gate
PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python';OUT=Path(sys.argv[1]);OUT.mkdir(exist_ok=False);baseline=Path(load(PRE/'baseline_launch.json')['output']);state={'status':'starting','pid':os.getpid(),'output':str(OUT),'source_sha256':sha(__file__),'new_UE_images':0,'new_codec_requests':0,'prn_updates':0,'final6_images_read':0,'native_folders':{}}
def persist():save(OUT/'status.json',state)
def run(cmd,log):
 env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'};env.pop('CUDA_VISIBLE_DEVICES',None)
 with Path(log).open('x') as f:
  p=subprocess.Popen(cmd,cwd=B,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);state.update(child_pid=p.pid,child_command=cmd);persist();code=p.wait()
 assert code==0,('Child failed; no retry',cmd,code,str(log))
def worker(mode,extra):
 state['status']='admitting_'+mode;persist();admit_gpu(OUT/(mode+'_gpu_preflight.json'));j={'mode':mode,'output':str(OUT/mode),'gpu_preflight':str(OUT/(mode+'_gpu_preflight.json')),**extra};save(OUT/(mode+'_job.json'),j);state['status']='running_'+mode;persist();run([PY,'-u',str(B/'code/allocation_worker.py'),str(OUT/(mode+'_job.json'))],OUT/(mode+'.log'));r=load(OUT/mode/'status.json');assert r['status']=='completed_'+mode and r['checkpoint_state_unchanged'];return r
def visual(folder):
 c=load(folder/'contract_review.json');p=folder/'visual_review.json'
 while not p.exists():state.update(status='waiting_for_actual_visual_review',visual_folder=str(folder));persist();time.sleep(10)
 v=load(p);assert v['status']=='passed' and v['plan_sha256']==sha(folder/'plan.json') and v['panel_sha256']==sha(c['panel'])==c['panel_sha256'] and v['reviewed_png_sha256']=={r['label']:r['png_sha256'] for r in c['rows']}
def native(roundno,group,png,pngsha):
 key=f'r{roundno}_{group}';folder=OUT/('native_'+key);folder.mkdir();template=load(baseline/'plan.json');jobs=[]
 for sid in CAMERAS:
  j=copy.deepcopy(next(x for x in template['jobs'] if x['sample_id']==sid and x['variant']=='initial'));j.update(label=sid+'_'+key,variant=key);j['texture_replay'].update(png=str(png),png_sha256=pngsha,transient_namespace='/Game/TACOReplay/LitAttackTransient_Allocation_'+OUT.name+'_'+sid+'_'+key);jobs.append(j)
 bound=copy.deepcopy(template['bound_dependencies'])
 for p in [B/'experiment_freeze.json',OUT/'all_png_freeze.json',OUT/'generate/status.json',OUT/'predict/status.json',OUT/'proxy_evaluation.json',B/'docs/UE_PROTOCOL.md',B/'docs/BRANCH_DECISION.md']:
  bound[str(p)]=sha(p)
 bound[str(png)]=pngsha
 for p,h in load(B/'experiment_freeze.json')['source_bindings'].items():bound[p]=h
 assert all(source_sha(p)==h for p,h in bound.items());assert state['new_UE_images']+3<=27
 plan=copy.deepcopy(template);plan.update(status='prepared_fixed_allocation',jobs=jobs,bound_dependencies=bound,created_utc=datetime.now(timezone.utc).isoformat(),purpose='Single bounded-scale vs original D; fixed3repeat27frame ordering '+key,current_stage_frames=3,previous_stage_frames=state['new_UE_images'],new_frame_budget_total=27,response_protocol_file=str(B/'docs/UE_PROTOCOL.md'),response_protocol_sha256=sha(B/'docs/UE_PROTOCOL.md'));save(folder/'plan.json',plan);state['native_folders'][key]=str(folder);state['status']='native_running_'+key;persist();run([PY,'-u',str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)],folder/'supervisor.log');assert load(folder/'status.json')['status']=='completed_awaiting_quality_and_memory_review';state['new_UE_images']+=3;state['status']='cpu_evaluation_'+key;persist()
 from evaluate_factorial import evaluate
 from review_native import inspect
 result=evaluate(folder);inspect(folder,baseline);visual(folder);return [{**r,'repeat':roundno,'method':group} for r in result['rows']]
def main():
 freeze=load(B/'experiment_freeze.json');assert freeze['new_UE_images_at_freeze']==0 and all(sha(p)==h for p,h in freeze['source_bindings'].items());cfg=load(PRE/'frozen/config.json');g=worker('generate',{})
 assert set(g['groups'])=={'J','N'} and all(x['gradient_view_evaluations']==12 and len(x['steps'])==4 for x in g['groups'].values())
 save(OUT/'all_png_freeze.json',{'status':'both_final_PNG_frozen_before_any_newUE','created_utc':datetime.now(timezone.utc).isoformat(),'new_UE_images_so_far':0,'groups':{'I':{'png':cfg['initial_png'],'sha256':cfg['initial_sha256']},**{k:{'png':v['texture_png'],'sha256':v['texture_sha256']} for k,v in g['groups'].items()}},'generation_status_sha256':sha(OUT/'generate/status.json'),'experiment_freeze_sha256':sha(B/'experiment_freeze.json')})
 previous=Path(load(PRE/'experiment_launch.json')['output']);byhash={load(e)['png_sha256']:str(e) for e in [Path(load(previous/'generation_manifest.json')['initial_codec_entry']),*[Path(x) for x in load(previous/'codec_entries.json')['entries'].values()]]};entries={}
 for group in ['J','N']:
  x=g['groups'][group];h=x['texture_sha256']
  if h not in byhash:
   folder=OUT/('codec_'+group);state['status']='actual_codec_'+group;persist();run([PY,'-u',str(OLD/'code/encode_one.py'),x['texture_png'],str(folder)],OUT/('encode_'+group+'.log'));byhash[h]=str(folder/'entry.json');state['new_codec_requests']+=1;persist()
  entries[group]=byhash[h]
 assert state['new_codec_requests']<=2;save(OUT/'codec_entries.json',{'entries':entries,'actual_new_requests':state['new_codec_requests']});p=worker('predict',{'generation_status':str(OUT/'generate/status.json'),'codec_entries':entries})
 from evaluate_factorial import Evaluator
 evaluator=Evaluator();proxy={}
 for group in ['J','N']:
  proxy[group]=[]
  for row in p['groups'][group]['rows']:
   assert sha(row['png'])==row['png_sha256'];r=evaluator.measure(row['png'],row['sample_id']);r.update(sample_id=row['sample_id'],method=group,texture_sha256=row['texture_sha256']);proxy[group].append(r)
 save(OUT/'proxy_evaluation.json',{'status':'completed_samePNG_CPU_proxy','groups':proxy,'metric_source_sha256':sha(PRE/'code/evaluate_factorial.py')});del evaluator
 pngs=load(OUT/'all_png_freeze.json')['groups'];groups={k:[] for k in ['I','J','N']}
 for repeat in [1,2,3]:
  for group in ['I','J','N']:
   p=pngs[group];groups[group]+=native(repeat,group,Path(p['png']),p['sha256']);save(OUT/'all_native_evaluation.json',{'groups':groups})
 result=gate(groups);save(OUT/'decision.json',result);assert state['new_UE_images']==27 and all(sha(p)==h for p,h in freeze['source_bindings'].items());state.update(status='completed27_primary_cross_distance_evaluation_pending_audit',balance_supported=result['balance_supported'],strength_research_eligible_only_with_separate_protocol=result['strength_research_eligible_only_with_separate_protocol'],automatic_expansion_allowed=False,final6_allowed=False);persist()
try:main()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
