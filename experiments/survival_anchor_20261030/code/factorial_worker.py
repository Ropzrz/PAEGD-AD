"""Four independent fixed blocks, or same-PNG predictions; never chooses on UE scores."""
import os,sys,traceback
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/survival_anchor_20261030';sys.path[:0]=[str(R/'code'),str(OLD/'code')]
from feedback_common import CAMERAS,LEVELS,PRN,PRN_SHA,sha,load,save,rgb,development_samples,projected_step,bounded_quantize,check_bounds
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(parents=True,exist_ok=False);gpu=load(job['gpu_preflight'])['chosen'];assert gpu['physical_index'] in range(4)
os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid'];os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ultralytics import YOLO,__version__
from renderer import DifferentiableRenderer
from prn_texture_preserve import load_checkpoint
from editable_regions import restricted_input,compose_editable
from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target
from attack_lit_gray_texture import letterbox_tensor
from uv_sampling import sample_repeat_uv
from ue_codec_client import decode_bc1
from frozen_context import context
from two_factor_methods import survival_term,anchored_image,SURVIVAL_WEIGHT
state={'status':'starting','mode':job['mode'],'pid':os.getpid(),'physical_gpu':gpu['physical_index'],'gpu_uuid':gpu['uuid'],'source_sha256':sha(__file__),'prn_updates':0,'final6_images_read':0,'groups':{}}
def persist():save(OUT/'status.json',state)
def quant(t):return (t[0].detach().cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
def main():
 cfg=load(B/'frozen/config.json');freeze=load(B/'frozen/freeze.json');assert sha(B/'frozen/config.json')==freeze['config_sha256'] and sha(B/'code/two_factor_methods.py')==freeze['methods_sha256'] and sha(B/'docs/FACTORIAL_PROTOCOL.md')==freeze['protocol_sha256']
 assert cfg['survival_weight']==SURVIVAL_WEIGHT==10 and cfg['steps_per_group']==4 and cfg['view_gradients_per_group']==12
 torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;device='cuda:0'
 assert sha(PRN)==PRN_SHA and __version__=='8.4.183';model=load_checkpoint(PRN,device);model.requires_grad_(False);before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};detector=YOLO(str(R/'yolov8x.pt')).model.float().to(device).eval();detector.requires_grad_(False)
 samples,inputbindings=development_samples();renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False)
 contexts={};data={};targets={};sets={};actual={};actual_u8={};base=rgb(cfg['initial_png']).astype(float);initial=rgb(cfg['global_reference_png']).astype(float)
 baseline=Path(job['baseline']);baseline_state=load(baseline/'status.json');assert baseline_state['status']=='completed_awaiting_quality_and_memory_review'
 for sid in CAMERAS:
  s=samples[sid];contexts[sid]=context(renderer,s);data[sid]={k:s[k][None].to(device) for k in ['x_ref','x_gray','x_d']};targets[sid]=letterbox_target(mask_target_box(s['mask']),(1080,1920),640).to(device)
  maskfile=OUT/(sid+'_editable.npy');np.save(maskfile,contexts[sid]['region'].detach().cpu().numpy());state.setdefault('editable_masks',{})[sid]={'file':str(maskfile),'sha256':sha(maskfile),'binary':bool(torch.all((contexts[sid]['region']==0)|(contexts[sid]['region']==1)))}
  file=cfg['candidate_sets'][sid]['file'];assert sha(file)==cfg['candidate_sets'][sid]['sha256'];sets[sid]=torch.from_numpy(np.load(file).astype(bool)).to(device)
  assert int(sets[sid].sum())==cfg['candidate_sets'][sid]['count']
  native=baseline_state['results'][sid+'_initial'];assert sha(native['png'])==native['sha256']
  with Image.open(native['png']) as im:a=np.array(im.convert('RGB'),copy=True)
  assert a.shape==(1080,1920,3);actual_u8[sid]=a;actual[sid]=torch.from_numpy(a).permute(2,0,1)[None].float().to(device)/255
  inputbindings[native['png']]=native['sha256']
 del samples,renderer
 def decode(entry):
  e=load(entry);result={}
  for level in set(LEVELS.values()):
   m=e['mips'][level];assert sha(m['file'])==m['sha256'];result[level]=decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to(device)
  return result
 def scene(sid,coded):
  c=contexts[sid];s=data[sid];raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];inp=restricted_input(raw,s['x_ref'],c['region'],c['alpha']);prediction=model(inp,s['x_gray'],s['x_d']);return compose_editable(prediction,s['x_ref'],c['region'])
 bindings={str(p):sha(p) for p in [Path(__file__),B/'code/two_factor_methods.py',B/'code/frozen_context.py',B/'frozen/config.json',B/'frozen/freeze.json',B/'docs/FACTORIAL_PROTOCOL.md',OLD/'code/feedback_common.py',PRN,R/'yolov8x.pt',R/'code/renderer.py',R/'code/uv_sampling.py',R/'code/prn_texture_preserve.py',R/'code/prn_network.py',R/'code/editable_regions.py',R/'code/attack_losses.py']};bindings.update(inputbindings)
 state.update(status='running_'+job['mode'],checkpoint_sha256=PRN_SHA,source_bindings=bindings,config_sha256=sha(B/'frozen/config.json'));persist()
 if job['mode']=='generate':
  mips=decode(job['initial_codec_entry']);assert load(job['initial_codec_entry'])['png_sha256']==cfg['initial_sha256'];base_tensor=torch.from_numpy(base.transpose(2,0,1).copy())[None].float().to(device)/255;pooled={level:(F.avg_pool2d(base_tensor,2**level) if level else base_tensor).detach() for level in mips}
  for group in ['A','B','C','D']:
   folder=OUT/group;folder.mkdir();gcfg=cfg['groups'][group];t=base.copy();references={};record={'anchor':gcfg['anchor'],'survival':gcfg['survival'],'steps':[],'references':{},'initial_png_sha256':cfg['initial_sha256']};state['groups'][group]=record
   for step in range(1,5):
    var=torch.from_numpy(t.transpose(2,0,1).copy())[None].float().to(device).div_(255).requires_grad_(True);joint=torch.zeros_like(var);scores={}
    for sid in CAMERAS:
     level=LEVELS[sid];pool=F.avg_pool2d(var,2**level) if level else var;coded=mips[level]+(pool-pooled[level]);p=scene(sid,coded)
     if gcfg['anchor'] and step==1:
      references[sid]=p.detach().clone();ref=folder/(sid+'_P0.npz');np.savez_compressed(ref,scene=references[sid][0].cpu().numpy());record['references'][sid]={'file':str(ref),'sha256':sha(ref)}
     image=anchored_image(p,references[sid],actual[sid],contexts[sid]['region']) if gcfg['anchor'] else p
     if gcfg['anchor'] and step==1:
      assert torch.equal(image,actual[sid]) and np.array_equal(quant(image),actual_u8[sid]);record.setdefault('identity_checks',{})[sid]={'float_max_error':0.,'quantized_bytes_equal':True,'outside_editable_unchanged':True}
     raw=detector(letterbox_tensor(image,640));cls,loc,_,_,_=all_class_iop_loss(raw,targets[sid],80,.6,.45);original=cls+.01*loc;surv=survival_term(raw,sets[sid]);objective=original+(SURVIVAL_WEIGHT*surv if gcfg['survival'] else 0)
     grad=torch.autograd.grad(objective,var)[0];assert torch.isfinite(grad).all();joint+=grad/3;scores[sid]={'original_loss':float(original.detach()),'survival_unweighted':float(surv.detach()),'used_objective':float(objective.detach()),'gradient_L2':float(torch.linalg.vector_norm(grad.detach()))}
     del pool,coded,p,image,raw,cls,loc,original,surv,objective,grad
    a=joint[0].detach().cpu().permute(1,2,0).numpy();file=folder/f'gradient_{step:02d}.npy';np.save(file,a);t,details=projected_step(t,a,base,initial);details.update(step=step,views=scores,gradient_file=str(file),gradient_sha256=sha(file));record['steps'].append(details);persist();del var,joint;torch.cuda.empty_cache()
   array,info=bounded_quantize(t,base,initial);png=folder/'texture.png';Image.fromarray(array).save(png);assert check_bounds(array,base,initial);record.update(texture_png=str(png),texture_sha256=sha(png),quantization=info,gradient_steps=4,view_gradients=12);persist();print('generated',group,flush=True)
   del references;torch.cuda.empty_cache()
 elif job['mode']=='predict':
  generated=load(job['generation_status']);assert generated['status']=='completed_generate' and generated['checkpoint_state_unchanged']
  for group in ['A','B','C','D']:
   source=generated['groups'][group];entry=job['codec_entries'][group];assert load(entry)['png_sha256']==source['texture_sha256'];chain=decode(entry);folder=OUT/group;folder.mkdir();record={'rows':[],'texture_sha256':source['texture_sha256']};state['groups'][group]=record
   with torch.no_grad():
    for sid in CAMERAS:
     full=scene(sid,chain[LEVELS[sid]]);file=folder/(sid+'_full_proxy.png');Image.fromarray(quant(full)).save(file);primary=file
     if cfg['groups'][group]['anchor']:
      ref=source['references'][sid];assert sha(ref['file'])==ref['sha256'];p0=torch.from_numpy(np.load(ref['file'])['scene'])[None].to(device);image=anchored_image(full,p0,actual[sid],contexts[sid]['region']);primary=folder/(sid+'_anchored_proxy.png');Image.fromarray(quant(image)).save(primary)
     record['rows'].append({'sample_id':sid,'group':group,'png':str(primary),'png_sha256':sha(primary),'full_proxy_png':str(file),'full_proxy_sha256':sha(file),'texture_sha256':source['texture_sha256'],'anchor_used':cfg['groups'][group]['anchor']});persist()
   print('predicted',group,flush=True)
 else:raise ValueError(job['mode'])
 assert all(torch.equal(v.detach().cpu(),before[k]) for k,v in model.state_dict().items()) and sha(PRN)==PRN_SHA
 assert all(sha(p)==h for p,h in bindings.items());assert all(sha(p)==h for p,h in freeze['source_bindings'].items())
 state.update(status='completed_'+job['mode'],checkpoint_state_unchanged=True,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20);persist()
if __name__=='__main__':
 try:main()
 except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
