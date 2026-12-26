"""Freeze prospective math/config and prepare six shared current-texture UE images."""
from pathlib import Path
import os,sys,json,copy,shutil,subprocess,hashlib,ast
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/survival_anchor_20261030';sys.path[:0]=[str(OLD/'code'),str(OLD/'code/native_adapter')]
from feedback_common import sha,load,save,PRN,PRN_SHA,CAMERAS
from relocated_sources import source_sha
def main():
 assert not (B/'baseline_launch.json').exists(),'Inspect existing task instead of restarting'
 l=load(B/'diagnostic_launch.json');diag=Path(l['output']);allocation=load(diag/'allocation/status.json');gradient=load(Path(l['gradient_output'])/'status.json');assert allocation['status']=='completed_cached_loss_allocation' and gradient['status']=='completed_cross_view_gradient_diagnosis'
 assert allocation['new_UE_images']==gradient['new_UE_images']==allocation['prn_updates']==gradient['prn_updates']==0
 previous=Path(load(OLD/'feedback_active_launch.json')['output']);f=load(previous/'final_texture_freeze.json');assert f['selected_sha256']=='230469dada0fea1b92ecf3a9867c3561b5afb2bbd7fda0484ba5dae391b95dbe'
 frozen=B/'frozen';frozen.mkdir(exist_ok=False);(frozen/'candidate_sets').mkdir()
 shutil.copyfile(f['selected_png'],frozen/'start.png');shutil.copyfile(OLD/'initial.png',frozen/'global_reference.png')
 assert sha(frozen/'start.png')==f['selected_sha256'] and sha(frozen/'global_reference.png')=='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f'
 sets={}
 for sid in CAMERAS:
  p=diag/'frozen_proxy_candidate_sets'/(sid+'.npy');row=next(x for x in allocation['rows'] if x['sample_id']==sid and x['method']=='proxy' and x['group']=='checkpoint3');shutil.copyfile(p,frozen/'candidate_sets'/p.name)
  sets[sid]={'file':str(frozen/'candidate_sets'/p.name),'sha256':sha(p),'count':row['selected_count'],'source_png':row['png'],'source_png_sha256':row['png_sha256'],'source_decoded_npz_sha256':row['raw_sha256']}
 cfg={'method':'2x2 survival-loss x real-UE-image-anchoring factorial','development':list(CAMERAS),'initial_png':str(frozen/'start.png'),'initial_sha256':sha(frozen/'start.png'),'global_reference_png':str(frozen/'global_reference.png'),'global_reference_sha256':sha(frozen/'global_reference.png'),'candidate_sets':sets,'groups':{'A':{'anchor':False,'survival':False},'B':{'anchor':False,'survival':True},'C':{'anchor':True,'survival':False},'D':{'anchor':True,'survival':True}},'steps_per_group':4,'view_gradients_per_group':12,'survival_weight':10.,'survival_safety_probability':.20,'survival_lse_temperature':.01,'survival_softplus_temperature':.05,'view_weights':[1/3]*3,'step_rms_255':.25,'step_max_255':1.,'block_rms_255':1.,'block_max_255':4.,'global_rms_255':2.,'global_max_255':8.,'scene_training_quantization':'continuous as prior; output official RGB8 round/clip','initial_UE_frames':6,'candidate_UE_frames':12,'confirmation_UE_frames':6,'total_new_UE_frame_limit':24,'max_new_codec_requests':4,'confirmation_selection':'A always; eligible max mean S_A-S_modifier in B,C,D; tie1e-12 B,C,D; none eligible fixed D, failure retained; no reselection','final6_allowed_this_stage':False,'automatic_expansion_allowed':False,'checkpoint_sha256':PRN_SHA,'source_protocol_sha256':sha(B/'docs/FACTORIAL_PROTOCOL.md')};save(frozen/'config.json',cfg)
 tests=subprocess.run(['/data/zhurunze/miniforge3-taco/envs/taco/bin/python','-B',str(B/'code/test_two_factor_methods.py')],capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'});assert tests.returncode==0,tests.stderr;save(frozen/'tests.json',{'returncode':0,'tests':6,'output':tests.stderr,'test_source_sha256':sha(B/'code/test_two_factor_methods.py')})
 oldbaseline=Path(load(OLD/'baseline_active_launch.json')['output']);template=load(oldbaseline/'plan.json');stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out=B/('baseline_'+stamp);out.mkdir()
 jobs=copy.deepcopy(template['jobs'])
 for j in jobs:
  label=j['label'];j['texture_replay'].update(png=str(frozen/'start.png'),png_sha256=sha(frozen/'start.png'),transient_namespace='/Game/TACOReplay/LitAttackTransient_Factorial_'+stamp+'_'+label)
  assert j['texture_replay']['transient_namespace'].startswith('/Game/TACOReplay/LitAttackTransient_') and set(j['texture_replay']['materials'])=={'0','3'}
 bound=copy.deepcopy(template['bound_dependencies'])
 sources=[*B.joinpath('code').glob('*.py'),*B.joinpath('docs').glob('*.md'),frozen/'config.json',frozen/'start.png',frozen/'global_reference.png',*frozen.joinpath('candidate_sets').glob('*.npy'),OLD/'code/feedback_common.py',OLD/'code/native_adapter/draw_capture_core.py',OLD/'code/native_adapter/ue_draw_probe_editor.py',OLD/'code/native_adapter/run_draw_capture.py',OLD/'code/evaluate_native.py',OLD/'code/review_native.py',PRN,R/'yolov8x.pt']
 for p in sources:bound[str(p)]=sha(p)
 assert all(source_sha(p)==h for p,h in bound.items())
 plan=copy.deepcopy(template);plan.update(jobs=jobs,bound_dependencies=bound,purpose='Shared initial+repeat six frames for preregistered2x2 survival/anchoring factorial; no candidate/confirmation/final6 yet',response_protocol_file=str(B/'docs/FACTORIAL_PROTOCOL.md'),response_protocol_sha256=sha(B/'docs/FACTORIAL_PROTOCOL.md'),new_frame_budget_total=24,current_stage_frames=6,previous_stage_frames=0,created_utc=datetime.now(timezone.utc).isoformat());save(out/'plan.json',plan)
 save(frozen/'freeze.json',{'status':'frozen_before_any_new_UE_image','created_utc':plan['created_utc'],'config_sha256':sha(frozen/'config.json'),'protocol_sha256':sha(B/'docs/FACTORIAL_PROTOCOL.md'),'methods_sha256':sha(B/'code/two_factor_methods.py'),'source_bindings':{str(p):sha(p) for p in sources},'baseline_plan_sha256':sha(out/'plan.json'),'candidate_sets_frozen':True,'new_UE_images_at_freeze':0})
 env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'};env.pop('CUDA_VISIBLE_DEVICES',None)
 command=['/data/zhurunze/miniforge3-taco/envs/taco/bin/python','-u',str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(out)]
 with (out/'supervisor.log').open('x') as log:p=subprocess.Popen(command,cwd=B,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 record={'pid':p.pid,'output':str(out),'command':command,'plan_sha256':sha(out/'plan.json'),'detached':True,'budget':6,'whole_stage_frame_limit':24};save(B/'baseline_launch.json',record);print(json.dumps(record,indent=2))
if __name__=='__main__':main()
