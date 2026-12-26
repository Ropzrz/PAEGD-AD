"""One960-step full-scene attack: exact coded RGB8 forward, explicitly surrogate Jacobian."""
from common import *
import os,traceback,json,time
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(exist_ok=False);gpu=load(job['gpu_preflight'])['chosen'];os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid'];os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ultralytics import YOLO,__version__
from renderer import DifferentiableRenderer
from prn_texture_preserve import load_checkpoint
from editable_regions import restricted_input,compose_editable
from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target,box_overlap,convolutional_smooth_loss
from attack_lit_gray_texture import letterbox_tensor
from uv_sampling import sample_repeat_uv
from ue_codec_client import UECodecClient,decode_bc1
sys.path.insert(0,str(PRE/'code'))
from frozen_context import context
from two_factor_methods import survival_term,SURVIVAL_WEIGHT
state={'status':'starting','pid':os.getpid(),'physical_gpu':gpu['physical_index'],'gpu_uuid':gpu['uuid'],'steps_completed':0,'view_gradients':0,'actual_codec_requests':0,'prn_updates':0,'final6_images_read':0,'checkpoints':{},'source_sha256':sha(__file__)}
def persist():save(OUT/'status.json',state)
def png(t,p):
 a=(t.detach()[0].cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8);Image.fromarray(a).save(p);return a

def main():
 freeze=load(B/'optimization_source_freeze.json');assert all(sha(p)==h for p,h in freeze['bindings'].items());assert sha(PRN)==PRN_SHA and SURVIVAL_WEIGHT==CFG['survival_weight']==10 and __version__=='8.4.183';torch.set_num_threads(4);torch.manual_seed(2026);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;device='cuda:0'
 model=load_checkpoint(PRN,device);model.requires_grad_(False);before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};detector=YOLO(str(R/'yolov8x.pt')).model.float().to(device).eval();detector.requires_grad_(False);ss,bindings=samples(OPT);levels=load(B/'resident_levels.json')['levels'];assert set(levels)==set(OPT);renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False);contexts={};data={};targets={}
 for sid in OPT:
  s=ss[sid];contexts[sid]=context(renderer,s);data[sid]={k:s[k][None].to(device) for k in ['x_ref','x_gray','x_d']};targets[sid]=letterbox_target(mask_target_box(s['mask']),(1080,1920),640).to(device);a=contexts[sid]['alpha']>.5;b=s['mask'][None].to(device)>.5;iou=float((a&b).sum()/(a|b).sum().clamp_min(1));assert iou>=.9,(sid,'Existing geometry alignment contract failed',iou);state.setdefault('geometry_IoU',{})[sid]=iou;f=OUT/(sid+'_editable.npy');np.save(f,contexts[sid]['region'].cpu().numpy());state.setdefault('editable_masks',{})[sid]={'file':str(f),'sha256':sha(f)}
 del ss,renderer
 with Image.open(B/'frozen/initial.png') as im:init=np.array(im.convert('RGB'),copy=True)
 assert init.shape==(512,512,3);tex=torch.nn.Parameter(torch.from_numpy(init.transpose(2,0,1).copy())[None].float().to(device)/255);optimizer=torch.optim.Adam([tex],lr=.006,betas=(.9,.999),eps=1e-8,weight_decay=0);codec=UECodecClient(job['codec_session'],timeout=600);sets={};cpu_evaluator=None
 state.update(status='running960_actual_codec_attack',source_bindings={**bindings,**freeze['bindings']},torch=torch.__version__,numpy=np.__version__,ultralytics=__version__,resident_levels=levels,initial_png_sha256=sha(B/'frozen/initial.png'));persist()
 def encode(file):
  codec.encode_png(file);response=codec.last_response;meta=response['metadata'];assert meta['pixel_format']=='PF_DXT1' and meta['srgb'] and meta['encoder']=='UE5 Oodle Texture' and meta['oodle_rdo']==0 and meta['oodle_effort']==20 and len(meta['mips'])==10 and not response['assets_saved'];mips=[];chain={}
  for i,m in enumerate(meta['mips']):
   assert m['index']==i and m['width']==m['height']==max(1,512//2**i);mips.append({**m,'sha256':sha(m['file'])})
   if i in set(levels.values()):chain[i]=decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to(device)
  entry=OUT/('codec_entry_'+str(codec.next_id-1).zfill(6)+'.json');save(entry,{'png':str(file),'png_sha256':sha(file),'mips':mips,'response':str(Path(job['codec_session'])/'responses'/f'{codec.next_id-1:06d}.json'),'response_sha256':sha(Path(job['codec_session'])/'responses'/f'{codec.next_id-1:06d}.json'),'request_id':codec.next_id-1,'encoder':meta['encoder'],'oodle_effort':20,'oodle_rdo':0,'cache_hit':response['cache_hit']});state['actual_codec_requests']=codec.next_id;persist();return chain,entry
 def scene(sid,coded):
  c=contexts[sid];s=data[sid];raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];inp=restricted_input(raw,s['x_ref'],c['region'],c['alpha']);return compose_editable(model(inp,s['x_gray'],s['x_d']),s['x_ref'],c['region'])
 def evaluate(chain,label,entry):
  nonlocal cpu_evaluator
  folder=OUT/label;folder.mkdir();rows={}
  with torch.no_grad():
   for sid in OPT:
    image=scene(sid,chain[levels[sid]]);f=folder/(sid+'.png');pixels=png(image,f);outside=~contexts[sid]['region'][0,0].cpu().numpy().astype(bool);reference=(data[sid]['x_ref'][0].cpu().permute(1,2,0).numpy()*255).round().astype(np.uint8);assert np.array_equal(pixels[outside],reference[outside]),(sid,'Fixed pixels changed')
  if cpu_evaluator is None:
   from metrics import Evaluator
   cpu_evaluator=Evaluator()
  for sid in OPT:
   rows[sid]=cpu_evaluator.measure(folder/(sid+'.png'),sid);rows[sid]['texture_sha256']=load(entry)['png_sha256'];rows[sid]['actual_codec_entry']=str(entry)
  save(folder/'official_evaluation.json',{'rows':rows,'actual_codec_entry':str(entry),'actual_codec_entry_sha256':sha(entry),'source_sha256':sha(B/'code/metrics.py')});return rows
 history=OUT/'updates.jsonl'
 with history.open('x') as log:
  for step in range(1,961):
   sid=OPT[(step-1)%12];optimizer.param_groups[0]['lr']=lr(step);optimizer.zero_grad(set_to_none=True);file=B/'frozen/initial.png' if step==1 else Path(job['codec_session'])/'client_pngs'/f'preupdate_{step:04d}.png'
   if step!=1:png(tex,file)
   chain,entry=encode(file)
   if step==1:
    state['initial_codec_entry']=str(entry);state['initial_evaluation']=evaluate(chain,'initial_proxy',entry)
    with torch.no_grad():
     for camera in OPT:
      output=detector(letterbox_tensor(scene(camera,chain[levels[camera]]),640));p=(output[0] if isinstance(output,(tuple,list)) else output)[0];wh=p[:4].T;boxes=torch.cat([wh[:,:2]-wh[:,2:]/2,wh[:,:2]+wh[:,2:]/2],-1);iop,_=box_overlap(boxes,targets[camera]);sets[camera]=(iop>.6).detach();assert sets[camera].any();f=OUT/(camera+'_S0.npy');np.save(f,sets[camera].cpu().numpy());state.setdefault('frozen_candidate_sets',{})[camera]={'file':str(f),'sha256':sha(f),'count':int(sets[camera].sum())}
    save(OUT/'candidate_sets_freeze.json',{'sets':state['frozen_candidate_sets'],'steps_completed':0,'source_initial_proxy_sha256':sha(OUT/'initial_proxy/official_evaluation.json')});persist()
   level=levels[sid];pooled=F.avg_pool2d(tex,2**level) if level else tex;coded=chain[level]+(pooled-pooled.detach());assert torch.equal(coded.detach(),chain[level]);image=scene(sid,coded);raw=detector(letterbox_tensor(image,640));cls,loc,maximum,selected,localized=all_class_iop_loss(raw,targets[sid],80,.6,.45);original=cls+.01*loc;surv=survival_term(raw,sets[sid]);smooth=convolutional_smooth_loss(tex,3);loss=original+10*surv+.1*smooth;loss.backward();assert tex.grad is not None and torch.isfinite(tex.grad).all() and torch.isfinite(loss)
   row={'step':step,'sample_id':sid,'lr':lr(step),'original_loss':float(original.detach()),'survival_unweighted':float(surv.detach()),'smooth_unweighted':float(smooth.detach()),'objective':float(loss.detach()),'max_all_candidate':float(maximum.detach()),'selected':selected,'localized':localized,'gradient_l2':float(torch.linalg.vector_norm(tex.grad)),'gradient_rms':float(torch.sqrt(torch.mean(tex.grad.square()))),'codec_entry':str(entry),'codec_entry_sha256':sha(entry),'forward_exact_coded_at_quantized_current_texture':True}
   optimizer.step()
   with torch.no_grad():tex.clamp_(0,1)
   assert torch.isfinite(tex).all();row['cuda_peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20;log.write(json.dumps(row)+'\n');log.flush();state.update(steps_completed=step,view_gradients=step,current_sample=sid,last_update=row);persist();del image,raw,pooled,coded,loss,original,surv,smooth,cls,loc,maximum,chain
   if step in [240,480,960]:
    folder=OUT/('checkpoint_'+str(step));folder.mkdir();f=folder/'texture.png';a=png(tex,f);torch.save({'texture':tex.detach().cpu(),'optimizer':optimizer.state_dict(),'step':step,'source_freeze_sha256':sha(B/'optimization_source_freeze.json')},folder/'optimizer.pt');newchain,newentry=encode(f);rows=evaluate(newchain,'proxy_'+str(step),newentry);delta=a.astype(float)-init.astype(float);state['checkpoints'][str(step)]={'step':step,'png':str(f),'png_sha256':sha(f),'optimizer_sha256':sha(folder/'optimizer.pt'),'codec_entry':str(newentry),'rows':rows,'rms_255':float(np.sqrt(np.mean(delta**2))),'max_255':float(np.abs(delta).max()),'mean_absolute_255':float(np.abs(delta).mean())};save(folder/'checkpoint.json',state['checkpoints'][str(step)]);persist();del newchain
   if step%12==0:print('step',step,'codec',codec.next_id,'objective',row['objective'],flush=True)
 assert codec.next_id==963 and state['view_gradients']==960;state['checkpoint_state_unchanged']=all(torch.equal(before[k],v.detach().cpu()) for k,v in model.state_dict().items());assert state['checkpoint_state_unchanged'] and sha(PRN)==PRN_SHA and all(sha(p)==h for p,h in freeze['bindings'].items());state.update(status='completed960_all_three_actual_coded_checkpoints_pending_selection');persist()
try:main()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
