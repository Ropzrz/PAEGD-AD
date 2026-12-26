"""One frozen64-update PRN-prior/real-UE shared-texture run; no retraining/search."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,subprocess,sys,time,traceback,shutil
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';PRE=R/'experiments/shared_corrector_20261102';BASE=Path('/data/zhurunze/ue-gray-migration')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 O=Path(sys.argv[1]);O.mkdir(exist_ok=False);proof=load(B/'execution_source_freeze.json');design=load(B/'design_freeze.json');gate=load(B/'final_technical_QA_freeze.json');assert gate['actual_visual_review_complete'] and gate['final_attack_results_read']==0
 assert gate['valid_ids']==[s for s in design['final_pool_ids'] if s in gate['all_technical_pass_ids']][:16]
 assert gate['valid_ids'],'No independent technical-valid inputs: substantive input shortage, do not pretend to test an empty set'
 state={'pid':os.getpid(),'status':'verifying_source_before_single64_run','output':str(O),'texture_updates':0,'nonzero_updates':0,'new_native_images':0,'PRN_or_corrector_training_updates':0};codec=None
 def persist():
  from native_budget import Budget
  counts=Budget().summary();state.update(native_cost=counts,new_native_images=counts['actual_native_PNGs_produced']);save(O/'status.json',state);save(B/'stage_status.json',state)
 def verify():
  for p,h in proof['bindings'].items():assert sha(p)==h,p
 def child(pid,cmd,folder):state.update(child_pid=pid,child_command=cmd,current_native_folder=str(folder));persist()
 try:
  lock=(B/'data/phase_controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);persist();verify()
  admission=load(B/'execution_admission.json');assert admission['source_freeze_sha256']==sha(B/'execution_source_freeze.json') and admission['CPU_prior_contract_passed'] and admission['GPU_contract_in_same_process_required']
  while True:
   state['status']='waiting_for_initial_GPU_before64_updates';persist()
   p=subprocess.run(['python3',str(BASE/'select_ue_guarded_gpu.py'),'--min-free-mib','20000','--stable-seconds','20','--exclude-gpus','','--output',str(O/'gpu_preflight.json')],capture_output=True,text=True)
   if p.returncode==0:break
   assert load(O/'gpu_preflight.json').get('status')=='no_idle_candidate',p.stdout+p.stderr;time.sleep(30)
  gpu=load(O/'gpu_preflight.json');os.environ['CUDA_VISIBLE_DEVICES']=gpu['chosen']['uuid'];state['physical_gpu']=gpu['chosen'];persist()
  import numpy as np
  import torch
  import torch.nn.functional as F
  from PIL import Image
  from ultralytics import YOLO,__version__
  from a78_prior_execution import A78Prior
  from official_metrics import Evaluator
  from native_runner import NativeRunner
  from native_budget import Budget
  from lowdim import SHAPE,texture,direction,queries,feedback_update
  from codec_session import CodecSession
  from paired_metrics import summarize,rank_development,engineering_target
  assert __version__=='8.4.183';torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
  ids=design['optimization_ids']+design['development_ids'];prior=A78Prior(ids);detector=YOLO(str(R/'yolov8x.pt')).model.float().cuda().eval().requires_grad_(False);detector_before={k:v.detach().cpu().clone() for k,v in detector.state_dict().items()};measure=Evaluator();budget=Budget();runner=NativeRunner(O,measure,child,gpu['chosen']['physical_index'])
  initial_path=Path(design['initial_texture']['png']);assert sha(initial_path)==design['initial_texture']['png_sha256']
  with Image.open(initial_path) as im:initial_array=np.array(im.convert('RGB'),copy=True)
  initial=torch.from_numpy(initial_array.transpose(2,0,1).copy())[None].float().cuda()/255;theta=torch.nn.Parameter(torch.zeros(SHAPE,device='cuda:0'));rng=torch.Generator(device='cpu').manual_seed(20261103)
  from gpu_contract import check as GPU_contract
  old_initial_entry=load(PRE/'selected_texture_freeze.json')['initial_codec_entry']
  state['status']='checking_same_process_GPU_I_input_and_gradient';persist()
  GPU_contract(prior,detector,measure,initial,theta,old_initial_entry,design['schedule'][0]['optimization_ids'],O/'GPU_contract',gpu['chosen'])
  save(O/'runtime_GPU_admission.json',{'actual_GPU_gradient_contract_passed':True,'review_sha256':sha(O/'GPU_contract/review.json'),'execution_source_freeze_sha256':sha(B/'execution_source_freeze.json'),'texture_updates_before_admission':0})
  def png(t,path):
   a=(t.detach().clamp(0,1)[0].cpu().permute(1,2,0).numpy()*255).round().astype('uint8')
   assert not Path(path).exists()
   if np.array_equal(a,initial_array):shutil.copyfile(initial_path,path)
   else:Image.fromarray(a).save(path)
   return str(path)
  def unchanged():
   prior.unchanged();assert all(torch.equal(detector_before[k],v.detach().cpu()) for k,v in detector.state_dict().items())
   assert all(p.grad is None for p in detector.parameters())
  def proxy_export(label,which_ids,entry,engine):
   folder=O/label;folder.mkdir(exist_ok=False);chain=engine.chain(entry);out={}
   with torch.no_grad():
    for sid in which_ids:
     image=engine.scene(sid,chain[engine.levels[sid]]);file=folder/(sid+'.png');png(image,file);out[sid]={**measure.measure(file,sid),'texture_sha256':load(entry)['png_sha256'],'codec_entry':str(entry),'codec_entry_sha256':sha(entry)}
   engine.unchanged();save(folder/'metrics.json',out);return out
  def native(group,sid,condition,pngfile,repeat=1,**extra):
   state.update(status='native_'+group+'_'+condition+'_'+sid);persist()
   return runner.capture({'group':group,'sample_id':sid,'condition':condition,'repeat':repeat,'png':str(pngfile),'png_sha256':sha(pngfile),**extra},required=group!='final_texture')
  original=load(PRE/'selected_texture_freeze.json');entries={'BF':original['original_bf_codec_entry'],'I':original['initial_codec_entry']}
  textures={'BF':design['original_bf']['png'],'I':str(initial_path)};dev=design['development_ids'];base_proxy={}
  for condition in ['BF','I']:
   expected=design['original_bf'] if condition=='BF' else design['initial_texture'];assert load(entries[condition])['png_sha256']==expected['png_sha256']
   base_proxy[condition]=proxy_export('dev_proxy_'+condition,dev,entries[condition],prior)
  baselines={c:{sid:[None,None] for sid in dev} for c in ['BF','I']}
  for condition,repeat in [('BF',1),('I',1),('I',2),('BF',2)]:
   for sid in (dev if repeat==1 else list(reversed(dev))):baselines[condition][sid][repeat-1]=native('development_baseline',sid,condition,textures[condition],repeat)
   save(O/'development_baselines.json',baselines)
  state['status']='starting_bounded68_codec_for_single64_updates';persist();codec=CodecSession(O/'codec_session',gpu);state['codec_engine_pid']=codec.process.pid;persist();(O/'codec_entries').mkdir();candidates={}
  with (O/'updates.jsonl').open('x') as updates:
   for step in range(1,65):
    verify();schedule=design['schedule'][step-1];assert schedule['step']==step;folder=O/('step_%04d'%step);folder.mkdir();state.update(status='computing_PRN_direction_step%d'%step,current_step=step);persist()
    current=Path(png(texture(initial,theta),folder/'current.png'));entry=codec.encode(current,O/'codec_entries'/('preupdate_%04d.json'%step));chain=prior.chain(entry)
    rng_before=rng.get_state();theta.grad=None;prior_losses=[]
    for sid in schedule['optimization_ids']:
     tex=texture(initial,theta);level=prior.levels[sid];pooled=F.avg_pool2d(tex,2**level) if level else tex;coded=chain[level]+(pooled-pooled.detach());assert torch.equal(coded.detach(),chain[level]);loss=prior.loss(detector,sid,coded);assert torch.isfinite(loss);prior_losses.append(float(loss.detach()));(loss*.5).backward();del tex,pooled,coded,loss
    assert theta.grad is not None and torch.isfinite(theta.grad).all();g=theta.grad.detach().clone();d=direction(g,rng)
    plus,minus=queries(theta.detach(),d);pplus=Path(png(texture(initial,plus),folder/'plus.png'));pminus=Path(png(texture(initial,minus),folder/'minus.png'))
    parameter_file=folder/'direction_and_parameters.pt';torch.save({'step':step,'coefficient_before':theta.detach().cpu(),'gradient':g.cpu(),'direction':d.cpu(),'plus_coefficients':plus.cpu(),'minus_coefficients':minus.cpu(),'rng_before':rng_before,'rng_after':rng.get_state()},parameter_file)
    # Drop ended activation allocations; necessary models/parameters stay on
    # the selected GPU. This is unconditional phase memory management, never a
    # reaction to another user's PID and never a dummy occupancy allocation.
    theta.grad=None;del chain,g,plus,minus;torch.cuda.empty_cache()
    observations={};ordered=[]
    for query in schedule['query_order']:
     sign=query['sign'];sid=query['sample_id'];file=pplus if sign==1 else pminus;condition='Q%04d%s'%(step,'P' if sign==1 else 'M')
     row=native('optimization',sid,condition,file,step=step,sign=sign);observations[(sign,sid)]=row;ordered.append({'sign':sign,'sample_id':sid,'png_sha256':row['png_sha256'],'texture_sha256':row['texture_sha256'],'UE_query_loss':row['max_all_candidate'],'native_png':row['png']})
    assert len(observations)==4
    UE_plus=[observations[(1,s)]['max_all_candidate'] for s in schedule['optimization_ids']];UE_minus=[observations[(-1,s)]['max_all_candidate'] for s in schedule['optimization_ids']]
    with torch.no_grad():updated,feedback=feedback_update(theta,d,UE_plus,UE_minus,step);theta.copy_(updated)
    parameter_after=folder/'after.pt';torch.save({'step':step,'coefficients':theta.detach().cpu(),'rng_state':rng.get_state()},parameter_after)
    with Image.open(pplus) as im:ap=np.array(im.convert('RGB'),dtype=np.float64)
    with Image.open(pminus) as im:am=np.array(im.convert('RGB'),dtype=np.float64)
    record={'step':step,'optimization_ids':schedule['optimization_ids'],'PRN_prior_losses':prior_losses,'actual_codec_entry':str(entry),'actual_codec_entry_sha256':sha(entry),'direction_parameters':str(parameter_file),'direction_parameters_sha256':sha(parameter_file),'positive_PNG':str(pplus),'positive_PNG_sha256':sha(pplus),'negative_PNG':str(pminus),'negative_PNG_sha256':sha(pminus),'effective_plus_minus_PNG_RMS_255':float(np.sqrt(np.mean((ap-am)**2))),'actual_UE_queries':ordered,**feedback,'after':str(parameter_after),'after_sha256':sha(parameter_after),'model_updates':0,'per_camera_UE_residual':False}
    updates.write(json.dumps(record)+'\n');updates.flush();state.update(texture_updates=step,nonzero_updates=state['nonzero_updates']+int(not feedback['zero_update']));persist()
    if step in design['checkpoints']:
     unchanged();cp=O/('checkpoint_%04d'%step);cp.mkdir();file=Path(png(texture(initial,theta),cp/'texture.png'));centry=codec.encode(file,O/'codec_entries'/('checkpoint_%04d.json'%step));proxy=proxy_export('dev_proxy_C%04d'%step,dev,centry,prior);candidate={sid:[native('development_checkpoint',sid,'C%04d'%step,file,step=step)] for sid in dev}
     paired=summarize(dev,base_proxy['BF'],proxy,baselines['BF'],candidate);rank=rank_development(paired,[candidate[s][0] for s in dev],step)
     item={'step':step,'png':str(file),'png_sha256':sha(file),'parameters':str(parameter_after),'parameters_sha256':sha(parameter_after),'codec_entry':str(centry),'codec_entry_sha256':sha(centry),'proxy':proxy,'native_first_round':candidate,'BF_to_candidate_single_round':paired,'rank':rank};save(cp/'candidate.json',item);candidates[str(step)]=item;save(O/'candidates.json',candidates)
  assert state['texture_updates']==64 and set(candidates)=={'16','32','48','64'};unchanged();codec.completed();codec=None
  chosen=min(candidates.values(),key=lambda r:r['rank']);save(O/'choice.json',{'status':'one_fixed_development_choice_not_acceptance','chosen_step':chosen['step'],'chosen_png_sha256':chosen['png_sha256'],'all_ranks':{k:r['rank'] for k,r in candidates.items()},'no_alternative_after_confirmation':True})
  selected={'updates_completed':64,'selected_step':chosen['step'],'png':chosen['png'],'png_sha256':chosen['png_sha256'],'selected_codec_entry':chosen['codec_entry'],'initial_codec_entry':entries['I'],'original_bf_codec_entry':entries['BF'],'method_frozen':True,'technical_QA_freeze_sha256':sha(B/'final_technical_QA_freeze.json'),'execution_source_freeze_sha256':sha(B/'execution_source_freeze.json'),'choice_sha256':sha(O/'choice.json'),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'final_attack_or_detector_calls_before_F_freeze':0}
  with (B/'selected_texture_freeze.json').open('x') as f:f.write(json.dumps(selected,indent=2)+'\n')
  confirmation={s:list(chosen['native_first_round'][s]) for s in dev}
  for sid in reversed(dev):confirmation[sid].append(native('development_confirmation',sid,'F',chosen['png'],repeat=2))
  confirmed=summarize(dev,base_proxy['BF'],chosen['proxy'],baselines['BF'],confirmation);devtarget=engineering_target(confirmed);save(O/'development_confirmation.json',{'BF_to_F':confirmed,'development_only_50pct_diagnostic':devtarget,'accepted':devtarget['both_passed'] is True,'candidate_reselected':False,'independent_test_still_required':True})
  # Ended optimization graphs are not retained as fake occupancy. A78 is
  # reloaded with the SAME frozen weights and only permitted final inputs.
  unchanged();del prior,detector,detector_before,d,theta;torch.cuda.empty_cache()
  finalids=gate['valid_ids'];final_prior=A78Prior(finalids);test_proxy={};test_native={};allentries={**entries,'F':chosen['codec_entry']};textures['F']=chosen['png']
  for condition in ['BF','I','F']:test_proxy[condition]=proxy_export('final_proxy_'+condition,finalids,allentries[condition],final_prior)
  save(O/'final_proxy_metrics.json',test_proxy)
  for condition,repeat in [('BF',1),('I',1),('F',1),('F',2),('BF',2),('I',2)]:
   key=condition+'_r'+str(repeat);test_native[key]={}
   for sid in (finalids if repeat==1 else list(reversed(finalids))):test_native[key][sid]=native('final_texture',sid,condition,textures[condition],repeat)
   save(O/'final_native_metrics.json',test_native)
  outcomes={}
  for base in ['BF','I']:
   nb={s:[test_native[base+'_r'+str(i)][s] for i in [1,2]] for s in finalids};nf={s:[test_native['F_r'+str(i)][s] for i in [1,2]] for s in finalids};outcomes[base+'_to_F']=summarize(finalids,test_proxy[base],test_proxy['F'],nb,nf)
  final_prior.unchanged();verify();save(O/'results_analysis.json',{'status':'fixed64_and_independent_pairs_computed_pending_actual_QA_report_and_audits','results':outcomes,'engineering_target':engineering_target(outcomes['BF_to_F']),'active_ids':finalids,'selected_png_sha256':chosen['png_sha256'],'native_cost':budget.summary(),'model_updates':0,'automatic_expansion_allowed':False})
  state.update(status='completed_fixed64_queries_and_final_attempts_pending_actual_QA_report_and_audits',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),further_automatic_native_or_optimization_allowed=False);persist()
 except BaseException:
  state.update(status='failed64_stage_substantive_stop_preserve_all_evidence',error=traceback.format_exc());persist();raise
 finally:
  if codec is not None:codec.close_own_after_substantive_failure()
if __name__=='__main__':main()
