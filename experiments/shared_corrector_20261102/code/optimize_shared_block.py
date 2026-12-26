"""One fixed640-update block, actual UE/Oodle values, shared differentiable corrector."""
from pathlib import Path
import hashlib,json,math,os,sys,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 job=load(sys.argv[1]);proof=load(job['attack_source_freeze'])
 for p,h in proof['bindings'].items():assert sha(p)==h,p
 assert proof['shared_gradient_preflight_passed'] and proof['new_final_inputs_opened'] is False
 gpu=load(job['gpu_preflight']);os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
 import torch
 import torch.nn.functional as F
 import numpy as np
 from PIL import Image
 sys.path.insert(0,str(R/'code'))
 from ultralytics import YOLO,__version__
 from shared_attack_proxy import SharedAttackProxy
 from shared_official_metrics import Evaluator
 from ue_codec_client import UECodecClient,decode_bc1
 from attack_losses import all_class_iop_loss,convolutional_smooth_loss,mask_target_box,letterbox_target
 # Reuse the already frozen transform and survival definitions unchanged.
 sys.path.append(str(R/'experiments/ue_generalization_20261101/code'))
 sys.path.append(str(R/'experiments/survival_anchor_20261030/code'))
 from transforms import transform,letterbox_mask
 from two_factor_methods import survival_term
 assert __version__=='8.4.183';torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 design=load(B/'attack_design_freeze.json');block=job['block'];assert block in [1,2,3,4];start=(block-1)*640
 OUT=Path(job['output']);OUT.mkdir(exist_ok=False);state={'status':'initializing_shared_attack_block','pid':os.getpid(),'block':block,'global_steps_completed':start,'steps_completed_in_block':0,'new_UE_frames':0,'PRN_updates':0,'corrector_updates':0,'physical_gpu':gpu['physical_index']};save(OUT/'status.json',state)
 e=SharedAttackProxy(job['selected_corrector'],design['training_ids']+design['development_ids']);detector=YOLO(str(R/'yolov8x.pt')).model.float().cuda().eval().requires_grad_(False)
 sets=load(job['candidate_sets'])['sets'];assert set(sets)==set(design['training_ids']);masks={};targets={}
 for sid in design['training_ids']:
  path=e.rows[sid]['inputs']['target_mask']['path']
  with Image.open(path) as im:m=torch.from_numpy(np.array(im.convert('L'),copy=True))[None,None].float()/255
  targets[sid]=letterbox_target(mask_target_box(m),(1080,1920),640).cuda();masks[sid]=letterbox_mask(m.cuda())
  for spec in sets[sid].values():assert sha(spec['file'])==spec['sha256']
 if block==1:
  with Image.open(design['only_initial_texture']['png']) as im:a=np.array(im.convert('RGB'),copy=True)
  assert sha(design['only_initial_texture']['png'])==design['only_initial_texture']['sha256'];tex=torch.nn.Parameter(torch.from_numpy(a.transpose(2,0,1).copy())[None].float().cuda()/255)
 else:
  previous=load(job['previous_checkpoint']);assert sha(previous['optimizer'])==previous['optimizer_sha256'] and sha(previous['png'])==previous['png_sha256'];payload=torch.load(previous['optimizer'],map_location='cuda:0',weights_only=True);assert payload['global_step']==start;tex=torch.nn.Parameter(payload['texture'].cuda())
 optimizer=torch.optim.Adam([tex],lr=.003,betas=(.9,.999),eps=1e-8,weight_decay=0)
 if block>1:optimizer.load_state_dict(payload['optimizer'])
 codec=UECodecClient(job['codec_session'],timeout=600)
 def png(t,p):
  a=(t.detach().clamp(0,1)[0].cpu().permute(1,2,0).numpy()*255).round().astype('uint8');Image.fromarray(a).save(p)
 def encode(p):
  codec.encode_png(p);response=codec.last_response;meta=response['metadata'];assert meta['encoder']=='UE5 Oodle Texture' and meta['pixel_format']=='PF_DXT1' and meta['srgb'] and meta['oodle_effort']==20 and meta['oodle_rdo']==0 and not response['assets_saved'] and len(meta['mips'])==10
  mips=[{**m,'sha256':sha(m['file'])} for m in meta['mips']];file=OUT/('codec_entry_%06d.json'%(codec.next_id-1));rp=Path(job['codec_session'])/'responses'/('%06d.json'%(codec.next_id-1))
  save(file,{'png':str(p),'png_sha256':sha(p),'response':str(rp),'response_sha256':sha(rp),'mips':mips,'cache_hit':response['cache_hit']})
  return {level:decode_bc1(Path(mips[level]['file']).read_bytes(),mips[level]['width'],mips[level]['height']).cuda() for level in set(e.levels.values())},file
 with (OUT/'updates.jsonl').open('x') as log:
  for local in range(1,641):
   step=start+local;row=design['schedule'][step-1];assert row['step']==step;sid=row['sample_id'];ti=row['transform_index'];optimizer.param_groups[0]['lr']=.0003+.0027*.5*(1+math.cos(math.pi*(step-1)/2559));optimizer.zero_grad(set_to_none=True)
   file=Path(job['codec_session'])/'client_pngs'/('preupdate_%04d.png'%step);png(tex,file);chain,entry=encode(file);level=e.levels[sid]
   pooled=F.avg_pool2d(tex,2**level) if level else tex;coded=chain[level]+(pooled-pooled.detach());assert torch.equal(coded.detach(),chain[level])
   scene=e.scene(sid,coded);image,target,mask=transform(scene['corrected640'],targets[sid],masks[sid],design['augmentation'][ti]);spec=sets[sid][str(ti)];assert target.tolist()==spec['target640'];candidates=torch.from_numpy(np.load(spec['file'])).cuda().bool()
   raw=detector(image);cls,loc,_,_,_=all_class_iop_loss(raw,target,80,.6,.45);original=cls+.01*loc;surv=survival_term(raw,candidates);smooth=convolutional_smooth_loss(tex,3);loss=original+10*surv+.1*smooth
   assert torch.isfinite(loss);loss.backward();assert tex.grad is not None and torch.isfinite(tex.grad).all()
   gradient=float(torch.linalg.vector_norm(tex.grad));assert gradient>0
   record={'global_step':step,'sample_id':sid,'transform_index':ti,'objective':float(loss.detach()),'original_loss':float(original.detach()),'survival_unweighted':float(surv.detach()),'smooth_unweighted':float(smooth.detach()),'gradient_l2':gradient,'codec_entry':str(entry),'codec_entry_sha256':sha(entry),'shared_corrector_frozen':True,'per_camera_UE_residual':False}
   optimizer.step()
   with torch.no_grad():tex.clamp_(0,1)
   assert torch.isfinite(tex).all();log.write(json.dumps(record)+'\n');log.flush();state.update(status='running_fixed640_shared_corrector_attack_updates',steps_completed_in_block=local,global_steps_completed=step,last_record=record);save(OUT/'status.json',state)
   del chain,scene,image,target,mask,raw,loss,original,surv,smooth,coded,pooled
  cp=OUT/'checkpoint';cp.mkdir();texture=cp/'texture.png';png(tex,texture);optimizer_file=cp/'optimizer.pt';torch.save({'global_step':start+640,'texture':tex.detach().cpu(),'optimizer':optimizer.state_dict(),'attack_source_freeze_sha256':sha(job['attack_source_freeze'])},optimizer_file)
  chain,entry=encode(texture);assert codec.next_id==641;metrics={};evaluator=Evaluator()
  with torch.no_grad():
   for sid in e.ids:
    scenes=e.scene(sid,chain[e.levels[sid]]);metrics[sid]={}
    for kind,key in [('corrected','corrected_full'),('a78','a78_full')]:
     f=cp/(sid+'_'+kind+'.png');png(scenes[key],f);metrics[sid][kind]={**evaluator.measure(f,sid),'texture_sha256':sha(texture),'codec_entry':str(entry)}
  save(cp/'all_proxy_metrics.json',metrics)
  e.unchanged()
  for p,h in proof['bindings'].items():assert sha(p)==h,p
  info={'step':start+640,'png':str(texture),'png_sha256':sha(texture),'optimizer':str(optimizer_file),'optimizer_sha256':sha(optimizer_file),'codec_entry':str(entry),'codec_entry_sha256':sha(entry),'metrics':str(cp/'all_proxy_metrics.json'),'metrics_sha256':sha(cp/'all_proxy_metrics.json'),'corrector_selection_sha256':sha(job['selected_corrector']),'attack_source_freeze_sha256':sha(job['attack_source_freeze'])};save(OUT/'checkpoint.json',info)
  state.update(status='completed_shared_corrector_fixed640_checkpoint',checkpoint=str(OUT/'checkpoint.json'),checkpoint_sha256=sha(OUT/'checkpoint.json'),PRN_unchanged=True,corrector_unchanged=True);save(OUT/'status.json',state)
try:main()
except BaseException:
 error=traceback.format_exc();job=load(sys.argv[1]);out=Path(job['output']);out.mkdir(exist_ok=True);p=out/'status.json';s=load(p) if p.exists() else {};s.update(status='failed_stopped_no_retry',error=error,pid=os.getpid());save(p,s);raise
