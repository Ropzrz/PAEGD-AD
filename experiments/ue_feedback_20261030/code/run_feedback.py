"""Detached fixed-budget UE-feedback experiment, with auditable visual checkpoints."""
import os,sys,subprocess,time,copy,traceback,fcntl
from pathlib import Path
from datetime import datetime,timezone
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
R=Path('/data/zhurunze/TACO_Reproduction');sys.path.insert(0,str(R/'code'))
from feedback_common import B,CAMERAS,PRN,PRN_SHA,sha,load,save,admit_gpu,rgb,metrics,check_bounds
from feedback_gates import acceptance,final_gate
from evaluate_native import Evaluator,evaluate
from review_native import inspect
CODE=B/'code';ADAPTER=CODE/'native_adapter';sys.path.insert(0,str(ADAPTER))
from relocated_sources import resolve
PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python'
RUN=Path(sys.argv[1]);RUN.mkdir(parents=True,exist_ok=False)
record={'status':'starting','pid':os.getpid(),'created_utc':datetime.now(timezone.utc).isoformat(),'checkpoints':[],'ue_frames_completed':6,'ue_frames_reserved':6,'codec_new_requests':0,'codec_reuses':[],'feedback_gradient_steps':0,'control_gradient_steps':0,'accepted_checkpoints':0,'final6_images_read':0,'old_failed_startup_attempts':1,'old_failed_startup_images':0}
def persist():save(RUN/'status.json',record)
def bound_check():
 for p,h in manifest['source_bindings'].items():assert sha(p)==h,('Source changed during frozen run',p)
def execute(command,log,cwd=R):
 env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
 with Path(log).open('x') as f:
  p=subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  record.update(child_pid=p.pid,child_command=command);persist();code=p.wait()
 if code!=0:raise RuntimeError('Child failed, no retry: '+str(command)+' exit='+str(code)+' log='+str(log))
def worker(mode,folder,png,codec):
 folder=Path(folder);folder.mkdir(exist_ok=False)
 gpu=admit_gpu(folder/'gpu_preflight.json')
 job={'mode':mode,'output':str(folder/'output'),'gpu_preflight':str(folder/'gpu_preflight.json'),'codec_entry':str(codec),'base_png':str(png),'png':str(png)};save(folder/'job.json',job)
 record.update(status='running_'+mode,worker_folder=str(folder),physical_gpu=gpu['chosen']['physical_index']);persist()
 execute([PY,'-u',str(CODE/'proxy_worker.py'),str(folder/'job.json')],folder/'worker.log')
 result=load(folder/'output/status.json');assert result['status']=='completed_'+mode and result['checkpoint_state_unchanged']
 if mode=='block':assert result['gradient_steps']==4 and result['gradient_view_evaluations']==12 and sha(result['texture_png'])==result['texture_sha256']
 return result
def codec_for(png,folder):
 h=sha(png)
 if h in codecs:
  record['codec_reuses'].append({'png_sha256':h,'entry':str(codecs[h])});persist();return codecs[h]
 assert record['codec_new_requests']<9
 folder=Path(folder);execute([PY,'-u',str(CODE/'encode_one.py'),str(png),str(folder)],folder.with_suffix('.log'))
 entry=folder/'entry.json';assert load(entry)['png_sha256']==h
 codecs[h]=entry;record['codec_new_requests']+=1;persist();return entry
def proxy_measure(prediction):
 rows=[]
 for x in prediction['rows']:
  assert sha(x['png'])==x['png_sha256'];r=evaluator.measure(x['png'],x['sample_id']);r['sample_id']=x['sample_id'];r['texture_sha256']=x['texture_sha256'];r['level']=x['level'];rows.append(r)
 return rows
def wait_visual(folder):
 folder=Path(folder);review=load(folder/'contract_review.json');file=folder/'visual_review.json'
 record.update(status='awaiting_visual_review',visual_review_folder=str(folder),qa_panel=review['panel'],qa_panel_sha256=review['panel_sha256']);persist()
 while not file.exists():
  bound_check();time.sleep(10)
 v=load(file);assert v['status']=='passed' and v['plan_sha256']==sha(folder/'plan.json') and v['panel_sha256']==sha(review['panel'])
 assert v['reviewed_png_sha256']=={x['label']:x['png_sha256'] for x in review['rows']}
 return {'file':str(file),'sha256':sha(file),'panel_sha256':review['panel_sha256']}
def native(png,folder,variant):
 folder=Path(folder);folder.mkdir(exist_ok=False);plan=copy.deepcopy(template);jobs=[];prefix=RUN.name+'_'+variant
 for sid in CAMERAS:
  j=copy.deepcopy(next(x for x in template['jobs'] if x['sample_id']==sid and x['variant']=='initial'));j.update(label=variant+'_'+sid,variant=variant)
  j['texture_replay'].update(png=str(png),png_sha256=sha(png),transient_namespace='/Game/TACOReplay/LitAttackTransient_UEFeedback_'+prefix+'_'+sid)
  assert j['texture_replay']['transient_namespace'].startswith('/Game/TACOReplay/LitAttackTransient_');jobs.append(j)
 plan.update(jobs=jobs,purpose='Fixed-budget UE feedback development '+variant,current_stage_frames=3,new_frame_budget_total=24)
 plan['bound_dependencies'].update(manifest['source_bindings']);plan['bound_dependencies'][str(png)]=sha(png);plan['bound_dependencies'][str(RUN/'run_manifest.json')]=sha(RUN/'run_manifest.json')
 save(folder/'plan.json',plan)
 assert record['ue_frames_reserved']+3<=24
 record['ue_frames_reserved']+=3;record.update(status='capturing_'+variant,native_folder=str(folder));persist()
 execute([PY,'-u',str(ADAPTER/'run_draw_capture.py'),'--plan-dir',str(folder)],folder/'supervisor.log')
 s=load(folder/'status.json');assert s['status']=='completed_awaiting_quality_and_memory_review' and len(s['results'])==3
 record['ue_frames_completed']+=3;persist()
 ev=evaluate(folder);inspect(folder,baseline);visual=wait_visual(folder)
 return ev,visual
def main():
 global manifest,template,baseline,evaluator,codecs
 lock=(B/'feedback_experiment.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 baseline=Path(load(B/'baseline_active_launch.json')['output']);base_review=load(baseline/'official_evaluation.json');template=load(baseline/'plan.json')
 visual=load(baseline/'visual_review.json');contract=load(baseline/'contract_review.json')
 assert len(base_review['rows'])==6 and visual['status']=='passed' and visual['plan_sha256']==sha(baseline/'plan.json') and visual['panel_sha256']==sha(contract['panel'])
 assert visual['reviewed_png_sha256']=={x['label']:x['png_sha256'] for x in contract['rows']}
 assert sha(PRN)==PRN_SHA and sha(B/'initial.png')=='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f'
 bindings={str(p):sha(p) for p in [*CODE.glob('*.py'),*ADAPTER.glob('*.py'),B/'docs/UE_FEEDBACK_PROTOCOL.md',B/'docs/STARTUP_ERRATUM_01.md',B/'protocol_config.json',B/'protocol_freeze_recovery1.json',baseline/'official_evaluation.json',baseline/'contract_review.json',baseline/'visual_review.json',PRN,R/'yolov8x.pt',R/'Truck/Truck.obj',R/'material_alignment/verified_mapping.json',B/'initial.png']}
 manifest={'method':'UE feedback assisted optimization','source_bindings':bindings,'baseline':str(baseline),'baseline_plan_sha256':sha(baseline/'plan.json'),'frozen_before_first_candidate':True,'configuration_sha256':sha(B/'protocol_config.json'),'protocol_sha256':sha(B/'docs/UE_FEEDBACK_PROTOCOL.md'),'max_development_images':24,'codec_request_limit':9,'created_utc':record['created_utc']};save(RUN/'run_manifest.json',manifest)
 # Reuse only the already encoded initial PNG, with every mip independently checked.
 source=R/'experiments/legacy_runs/codec_multiview_control/a83993c8559d23b0_ordinary_adam/codec_session/responses/000000.json'
 raw=load(source);assert raw['png_sha256']==sha(B/'initial.png');meta=raw['metadata'];assert meta['pixel_format']=='PF_DXT1' and meta['srgb'] and meta['oodle_effort']==20 and meta['oodle_rdo']==0 and meta['encoder']=='UE5 Oodle Texture'
 mips=[];assert len(meta['mips'])==10
 for i,m in enumerate(meta['mips']):
  p=resolve(m['file']);assert p.exists() and m['index']==i and m['width']==m['height']==max(1,512//2**i)
  mips.append({**m,'file':str(p),'sha256':sha(p)})
 entry=RUN/'initial_codec_entry.json';save(entry,{'png_sha256':sha(B/'initial.png'),'png':str(B/'initial.png'),'mips':mips,'actual_new_requests':0,'reused_prior_response':str(source),'reused_prior_response_sha256':sha(source),'encoder':meta['encoder'],'oodle_rdo':0,'oodle_effort':20})
 codecs={sha(B/'initial.png'):entry};evaluator=Evaluator();calibration=base_review['calibration'];E=base_review['E'];record.update(calibration=calibration,E=E);persist()
 initial_prediction=worker('predict',RUN/'initial_proxy',B/'initial.png',entry);initial_proxy=proxy_measure(initial_prediction);save(RUN/'initial_proxy_evaluation.json',{'rows':initial_proxy,'detector_sha256':sha(R/'yolov8x.pt')})
 accepted=B/'initial.png';control=B/'initial.png';A={x['sample_id']:x['B'] for x in calibration};accepted_rows=[x for x in base_review['rows'] if x['variant']=='initial'];accepted_proxy=initial_proxy;rejections=0
 for number in range(1,5):
  bound_check();checkpoint=RUN/f'checkpoint_{number:02d}';checkpoint.mkdir()
  start_codec=codec_for(accepted,checkpoint/'feedback_start_codec')
  proposal=worker('block',checkpoint/'feedback',accepted,start_codec);candidate=Path(proposal['texture_png']);record['feedback_gradient_steps']+=4;persist()
  assert check_bounds(rgb(candidate),rgb(accepted).astype(float),rgb(B/'initial.png').astype(float))
  encoded=codec_for(candidate,checkpoint/'feedback_codec');prediction=worker('predict',checkpoint/'feedback_proxy',candidate,encoded);predrows=proxy_measure(prediction);save(checkpoint/'proxy_evaluation.json',{'rows':predrows,'texture_sha256':sha(candidate)})
  # Independent control receives no UE losses or decisions. Equal four gradient steps.
  control_codec=codec_for(control,checkpoint/'control_start_codec');control_update=worker('block',checkpoint/'control',control,control_codec);control=Path(control_update['texture_png']);record['control_gradient_steps']+=4;persist()
  control_encoded=codec_for(control,checkpoint/'control_codec')
  actual,visual=native(candidate,checkpoint/'native',f'checkpoint{number:02d}')
  decision=acceptance(calibration,E,A,actual['rows']);decision.update(checkpoint=number,texture_png=str(candidate),texture_sha256=sha(candidate),base_png=str(accepted),base_sha256=sha(accepted),proposal_status_sha256=sha(checkpoint/'feedback/output/status.json'),proxy_evaluation_sha256=sha(checkpoint/'proxy_evaluation.json'),official_evaluation_sha256=sha(checkpoint/'native/official_evaluation.json'),visual_review=visual,proxy_scores_used_for_acceptance=False)
  save(checkpoint/'decision.json',decision);record['checkpoints'].append(decision)
  if decision['accepted']:
   accepted=candidate;A={x['sample_id']:x['loss'] for x in actual['rows']};accepted_rows=actual['rows'];accepted_proxy=predrows;record['accepted_checkpoints']+=1;rejections=0
  else:rejections+=1
  record.update(current_accepted_png=str(accepted),current_accepted_sha256=sha(accepted),control_png=str(control),control_sha256=sha(control),consecutive_rejections=rejections);persist()
  if rejections>=2:break
 K=len(record['checkpoints']);assert record['feedback_gradient_steps']==record['control_gradient_steps']==4*K
 final={'method':'UE feedback assisted optimization','selected_png':str(accepted),'selected_sha256':sha(accepted),'control_png':str(control),'control_sha256':sha(control),'K':K,'selection_rule':'last real-UE accepted PNG; initial when none accepted','accepted_checkpoints':record['accepted_checkpoints'],'frozen_before_confirmation_or_final6':True,'run_manifest_sha256':sha(RUN/'run_manifest.json'),'decision_hashes':[sha(RUN/f'checkpoint_{i:02d}/decision.json') for i in range(1,K+1)]};save(RUN/'final_texture_freeze.json',final)
 control_prediction=worker('predict',RUN/'control_final_proxy',control,control_encoded);control_proxy=proxy_measure(control_prediction);save(RUN/'control_final_proxy_evaluation.json',{'rows':control_proxy,'texture_sha256':sha(control)})
 control_actual,control_visual=native(control,RUN/'control_native','control_final')
 confirm,confirm_visual=native(accepted,RUN/'confirmation_native','feedback_confirm')
 gate=final_gate(calibration,E,accepted_rows,confirm['rows'],record['accepted_checkpoints'])
 save(RUN/'development_result.json',{'status':'completed_development_feedback_and_control','gate':gate,'feedback_first_rows':accepted_rows,'feedback_confirm_rows':confirm['rows'],'feedback_proxy_rows':accepted_proxy,'control_rows':control_actual['rows'],'control_proxy_rows':control_proxy,'initial_rows':base_review['rows'],'initial_proxy_rows':initial_proxy,'final_texture_freeze_sha256':sha(RUN/'final_texture_freeze.json'),'source_manifest_sha256':sha(RUN/'run_manifest.json'),'query_cost':{'joint_development_images':12+3*K,'feedback_standalone_images':9+3*K,'control_standalone_images':6,'shared_initial_images':3,'codec_new_requests':record['codec_new_requests'],'prior_initial_codec_reused':True,'failed_preimage_startup_attempts':1,'failed_preimage_startup_images':0},'all_checkpoints':record['checkpoints'],'visual_reviews':[control_visual,confirm_visual],'final6_images_read':0,'prn_updates':0,'attack_success_requires_new_suppression_or_clearance':True})
 assert record['ue_frames_completed']==record['ue_frames_reserved']==12+3*K<=24
 bound_check();record.update(status='completed_development_final6_eligible_pending_independent_eval' if gate['final6_gate_passed'] else 'completed_development_stop_final6_sealed',development_result_sha256=sha(RUN/'development_result.json'),final_gate=gate);persist()
if __name__=='__main__':
 try:main()
 except BaseException:
  record.update(status='failed_stopped_preserve_no_retry',error=traceback.format_exc());persist();raise
