"""Detached fixed18 MRQ experiment after cached/actual-codec feasibility checks."""
import os,sys,copy,subprocess,time,traceback
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';PRE=R/'experiments/survival_anchor_20261030';ALLOC=R/'experiments/view_allocation_20261030';B=R/'experiments/single_view_20261030';sys.path[:0]=[str(OLD/'code'),str(OLD/'code/native_adapter'),str(PRE/'code')]
from feedback_common import sha,load,save,admit_gpu
from relocated_sources import source_sha
from target_gates import evaluate as gate
PAIR=('2128','1636');PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python';OUT=Path(sys.argv[1]);OUT.mkdir(exist_ok=False);baseline=Path(load(PRE/'baseline_launch.json')['output']);state={'status':'starting','pid':os.getpid(),'output':str(OUT),'source_sha256':sha(__file__),'new_UE_images':0,'new_codec_requests':0,'new_target_gradients':0,'prn_updates':0,'final6_images_read':0,'near_UE_images':0,'native_folders':{}}
def persist():save(OUT/'status.json',state)
def run(cmd,log):
 env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'};env.pop('CUDA_VISIBLE_DEVICES',None)
 with Path(log).open('x') as f:
  p=subprocess.Popen(cmd,cwd=B,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);state.update(child_pid=p.pid,child_command=cmd);persist();code=p.wait()
 assert code==0,('Child failed; preserve, no retry',cmd,code,str(log))
def worker(mode,extra):
 state['status']='admitting_'+mode;persist();admit_gpu(OUT/(mode+'_gpu_preflight.json'));j={'mode':mode,'output':str(OUT/mode),'gpu_preflight':str(OUT/(mode+'_gpu_preflight.json')),**extra};save(OUT/(mode+'_job.json'),j);state['status']='running_'+mode;persist();run([PY,'-u',str(B/'code/single_worker.py'),str(OUT/(mode+'_job.json'))],OUT/(mode+'.log'));x=load(OUT/mode/'status.json');assert x['status']=='completed_'+mode and x['checkpoint_state_unchanged'];return x
def visual(folder):
 c=load(folder/'contract_review.json');p=folder/'visual_review.json'
 while not p.exists():state.update(status='waiting_for_actual_visual_review',visual_folder=str(folder));persist();time.sleep(10)
 v=load(p);assert v['status']=='passed' and v['plan_sha256']==sha(folder/'plan.json') and v['panel_sha256']==c['panel_sha256']==sha(c['panel']) and v['reviewed_png_sha256']=={r['label']:r['png_sha256'] for r in c['rows']}
def native(repeat,condition,view_order,pngs):
 key=f'r{repeat}_{condition}';folder=OUT/('native_'+key);folder.mkdir();template=load(baseline/'plan.json');jobs=[]
 for sid in view_order:
  item=pngs[condition][sid];j=copy.deepcopy(next(x for x in template['jobs'] if x['sample_id']==sid and x['variant']=='initial'));j.update(label=sid+'_'+key,variant=key);j['texture_replay'].update(png=item['png'],png_sha256=item['sha256'],transient_namespace='/Game/TACOReplay/LitAttackTransient_Single_'+OUT.name+'_'+sid+'_'+key);jobs.append(j)
 bound=copy.deepcopy(template['bound_dependencies']);bound.update(load(B/'experiment_freeze.json')['source_bindings'])
 for p in [B/'experiment_freeze.json',OUT/'all_png_freeze.json',OUT/'generate/status.json',OUT/'predict/status.json',OUT/'candidate_check.json',OUT/'proxy_evaluation.json']:
  bound[str(p)]=sha(p)
 for j in jobs:bound[j['texture_replay']['png']]=j['texture_replay']['png_sha256']
 assert all(source_sha(p)==h for p,h in bound.items());assert state['new_UE_images']+2<=18
 plan=copy.deepcopy(template);plan.update(status='prepared_single_target_pair',jobs=jobs,bound_dependencies=bound,created_utc=datetime.now(timezone.utc).isoformat(),purpose='Frozen corresponding-only single-view vs original J, Latin condition ordering '+key,current_stage_frames=2,previous_stage_frames=state['new_UE_images'],new_frame_budget_total=18,response_protocol_file=str(B/'docs/PROTOCOL.md'),response_protocol_sha256=sha(B/'docs/PROTOCOL.md'));save(folder/'plan.json',plan);state['native_folders'][key]=str(folder);state['status']='native_running_'+key;persist();run([PY,'-u',str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)],folder/'supervisor.log');assert load(folder/'status.json')['status']=='completed_awaiting_quality_and_memory_review';state['new_UE_images']+=2;state['status']='scoring_'+key;persist()
 from evaluate_factorial import evaluate
 from review_pair import inspect
 result=evaluate(folder);inspect(folder,baseline);visual(folder);return [{**row,'repeat':repeat,'method':condition,'candidate_label':('S'+row['sample_id']) if condition=='S' else condition} for row in result['rows']]
def main():
 f=load(B/'experiment_freeze.json');assert f['new_UE_images_at_freeze']==0 and all(sha(p)==h for p,h in f['source_bindings'].items());precheck=load(B/'feasibility_precheck.json');assert precheck['status']=='passed_cached_pair_feasibility_no_newUE';g=worker('generate',{});assert g['fresh_target_gradients']==8 and set(g['targets'])==set(PAIR) and all(x['view_gradient_evaluations']==4 and len(x['steps'])==4 for x in g['targets'].values());state['new_target_gradients']=8
 pngs={k:{sid:precheck[k] for sid in PAIR} for k in ['I','J']};pngs['S']={sid:{'png':v['texture_png'],'sha256':v['texture_sha256']} for sid,v in g['targets'].items()};save(OUT/'all_png_freeze.json',{'status':'two_single_view_PNGs_frozen_before_any_newMRQ','created_utc':datetime.now(timezone.utc).isoformat(),'new_UE_images':0,'pngs':pngs,'generation_status_sha256':sha(OUT/'generate/status.json'),'distinct_target_textures_not_shared_success':True})
 arun=Path(load(ALLOC/'experiment_launch.json')['output']);Ientry=load(arun/'codec_entries.json')['entries'] # J actual cache pinned from prior allocation.
 initial_entry=load(Path(load(PRE/'experiment_launch.json')['output'])/'generation_manifest.json')['initial_codec_entry'];Jentry=Ientry['J'];assert load(Jentry)['png_sha256']==precheck['J']['sha256'];byhash={precheck['I']['sha256']:initial_entry,precheck['J']['sha256']:Jentry};entries={}
 for sid in PAIR:
  x=g['targets'][sid];h=x['texture_sha256']
  if h not in byhash:
   folder=OUT/('codec_'+sid);state['status']='actual_encoding_'+sid;persist();run([PY,'-u',str(OLD/'code/encode_one.py'),x['texture_png'],str(folder)],OUT/('encode_'+sid+'.log'));byhash[h]=str(folder/'entry.json');state['new_codec_requests']+=1;persist()
  entries[sid]=byhash[h]
 assert state['new_codec_requests']<=2;save(OUT/'codec_entries.json',{'I':initial_entry,'J':Jentry,'S':entries,'actual_new_requests':state['new_codec_requests']});p=worker('predict',{'generation_status':str(OUT/'generate/status.json'),'I_codec_entry':initial_entry,'J_codec_entry':Jentry,'S_codec_entries':entries})
 from evaluate_factorial import Evaluator
 evaluator=Evaluator();proxy={};checks={}
 for sid in PAIR:
  proxy[sid]={}
  for condition,row in p['targets'][sid]['states'].items():
   assert sha(row['png'])==row['png_sha256'];r=evaluator.measure(row['png'],sid);r.update(sample_id=sid,method=condition,texture_sha256=row['texture_sha256'],candidate_label='S'+sid if condition=='S' else condition);proxy[sid][condition]=r
  first=p['targets'][sid]['states']['I'];last=p['targets'][sid]['states']['S'];checks[sid]={'status':'passed_actual_encoded_candidate_finite_nonzero','continuous_endpoint':g['targets'][sid]['continuous_endpoint'],'quantized_initial_residual_endpoint':g['targets'][sid]['quantized_endpoint_initial_codec_residual'],'actual_encoded_RGB8':last,'initial_RGB8':first,'combination_drop_actual_encoded_RGB8':first['RGB8_combination_metrics']['combination_objective']-last['RGB8_combination_metrics']['combination_objective'],'coded_mip2_changed':True,'corresponding_RGB8_proxy_changed':last['scene_change_vs_I']['max_255']>0}
 save(OUT/'proxy_evaluation.json',{'status':'completed_corresponding_only_samePNG_CPU_proxy','targets':proxy});save(OUT/'candidate_check.json',{'status':'passed_two_encoded_candidates_before_any_newMRQ','targets':checks,'new_UE_images':0,'actual_codec_requests':state['new_codec_requests']});del evaluator
 groups={sid:{k:[] for k in ['I','J','S']} for sid in PAIR}
 for repeat,conditions,views in [(1,['I','J','S'],['2128','1636']),(2,['J','S','I'],['1636','2128']),(3,['S','I','J'],['2128','1636'])]:
  for condition in conditions:
   for row in native(repeat,condition,views,pngs):groups[row['sample_id']][condition].append(row)
   save(OUT/'all_native_evaluation.json',{'targets':groups})
 decision=gate(groups,proxy);save(OUT/'decision.json',decision);assert state['new_UE_images']==18 and all(sha(p)==h for p,h in f['source_bindings'].items());state.update(status='completed18_target_pair_evaluation_pending_audit',supported_targets=decision['supported_targets_for_separate_future_protocol'],end_current_local_allocation_series=decision['end_current_local_allocation_series'],automatic_expansion_allowed=False,final6_allowed=False);persist()
try:main()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
