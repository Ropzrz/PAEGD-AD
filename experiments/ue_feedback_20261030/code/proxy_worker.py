"""One frozen four-step proposal, or actual-codec proxy PNG export; no UE choice."""
import os,sys,json,traceback
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');sys.path.insert(0,str(R/'code'))
from feedback_common import B,CAMERAS,LEVELS,PRN,PRN_SHA,sha,load,save,rgb,metrics,projected_step,bounded_quantize,development_samples
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(parents=True,exist_ok=False)
gpu=load(job['gpu_preflight'])['chosen'];assert gpu['physical_index'] in range(4)
os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid'];os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ultralytics import YOLO,__version__
from renderer import DifferentiableRenderer,RepeatingTexturesUV
from prn_texture_preserve import load_checkpoint
from editable_regions import visible_regions,editable_mask,restricted_input,compose_editable
from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target
from attack_lit_gray_texture import letterbox_tensor
from uv_sampling import sample_repeat_uv
from ue_codec_client import decode_bc1
from pytorch3d.structures import Meshes
from pytorch3d.renderer import look_at_view_transform,FoVPerspectiveCameras
from pytorch3d.ops import interpolate_face_attributes
report={'status':'starting','mode':job['mode'],'pid':os.getpid(),'physical_gpu':gpu['physical_index'],'gpu_uuid':gpu['uuid'],'source_sha256':sha(__file__),'prn_updates':0,'final6_images_read':0,'steps':[],'rows':[]}
def persist():save(OUT/'status.json',report)
def context(renderer,s):
 r=renderer;device=r.device
 with torch.no_grad():
  texture=RepeatingTexturesUV(maps=torch.ones((1,512,512,3),device=device),faces_uvs=r.faces_uvs[None],verts_uvs=r.verts_uvs[None],padding_mode='border',align_corners=False)
  mesh=Meshes(verts=[r.verts],faces=[r.faces],textures=texture)
  rot,trans=look_at_view_transform(eye=s['camera_params']['eye'][None].to(device),at=s['camera_params']['at'][None].to(device))
  camera=FoVPerspectiveCameras(device=device,R=rot,T=trans,fov=r.vertical_fov,degrees=True,znear=.01,zfar=100000.)
  fragments=r.renderer.rasterizer(mesh,cameras=camera)
  uv=interpolate_face_attributes(fragments.pix_to_face,fragments.bary_coords,r.verts_uvs[r.faces_uvs])
  regions=visible_regions(fragments.pix_to_face,r.face_slots,r.material_mapping['editable_ue_slots'])
  region=editable_mask(regions['editable_mask'],s['mask'][None].to(device))
  return {'uv':uv.detach(),'alpha':regions['alpha'].detach(),'region':region.detach()}
def main():
 torch.set_num_threads(4);torch.cuda.set_device(0);device='cuda:0'
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 assert __version__=='8.4.183' and sha(PRN)==PRN_SHA
 model=load_checkpoint(PRN,device);model.requires_grad_(False);before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
 samples,bindings=development_samples();bound={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('feedback_common.py'),R/'code/renderer.py',R/'code/uv_sampling.py',R/'code/editable_regions.py',R/'code/prn_texture_preserve.py',R/'code/prn_network.py',R/'code/attack_losses.py',R/'code/attack_lit_gray_texture.py',PRN,R/'yolov8x.pt',B/'docs/UE_FEEDBACK_PROTOCOL.md',B/'protocol_config.json']};bound.update(bindings)
 renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False)
 contexts={};data={};targets={}
 for sid in CAMERAS:
  s=samples[sid];c=context(renderer,s);contexts[sid]=c
  data[sid]={k:s[k][None].to(device) for k in ['x_ref','x_gray','x_d']}
  targets[sid]=letterbox_target(mask_target_box(s['mask']),(1080,1920),640).to(device)
  maskfile=OUT/(sid+'_editable.npy');np.save(maskfile,c['region'][0,0].cpu().numpy().astype(np.uint8))
 del renderer,samples
 entry=load(job['codec_entry']);assert entry['png_sha256']==sha(job['base_png'] if job['mode']=='block' else job['png'])
 mips={}
 for level in set(LEVELS.values()):
  m=entry['mips'][level];assert sha(m['file'])==m['sha256'];mips[level]=decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to(device)
 def scene(sid,coded):
  c=contexts[sid];s=data[sid]
  raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha']
  inp=restricted_input(raw,s['x_ref'],c['region'],c['alpha'])
  prediction=model(inp,s['x_gray'],s['x_d'])
  return compose_editable(prediction,s['x_ref'],c['region'])
 report.update(status='running_'+job['mode'],source_bindings=bound,checkpoint_sha256=PRN_SHA,codec_entry_sha256=sha(job['codec_entry']),environment={'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'numpy':np.__version__,'ultralytics':__version__,'tf32':False,'device_name':torch.cuda.get_device_name(0)});persist()
 if job['mode']=='block':
  base=rgb(job['base_png']).astype(np.float64);initial=rgb(B/'initial.png').astype(np.float64);t=base.copy()
  baseline=torch.from_numpy(base.transpose(2,0,1).copy())[None].float().to(device)/255
  pooled={level:(F.avg_pool2d(baseline,2**level) if level else baseline).detach() for level in mips}
  detector=YOLO(str(R/'yolov8x.pt')).model.float().to(device).eval();detector.requires_grad_(False)
  for number in range(1,5):
   variable=torch.from_numpy(t.transpose(2,0,1).copy())[None].float().to(device).div_(255).requires_grad_(True)
   total=torch.zeros_like(variable);losses={}
   for sid in CAMERAS:
    level=LEVELS[sid];pool=F.avg_pool2d(variable,2**level) if level else variable
    coded=mips[level]+(pool-pooled[level]);image=scene(sid,coded)
    cls,loc,_,_,_=all_class_iop_loss(detector(letterbox_tensor(image,640)),targets[sid],80,.6,.45);loss=cls+.01*loc
    gradient=torch.autograd.grad(loss,variable)[0];assert torch.isfinite(gradient).all();total+=gradient/len(CAMERAS);losses[sid]=float(loss.detach())
    del image,cls,loc,loss,gradient,coded,pool
   g=total[0].detach().cpu().permute(1,2,0).numpy();file=OUT/f'gradient_{number:02d}.npy';np.save(file,g)
   t,step=projected_step(t,g,base,initial);step.update(number=number,losses=losses,gradient_file=str(file),gradient_sha256=sha(file));report['steps'].append(step);persist()
   del variable,total;torch.cuda.empty_cache()
  a,q=bounded_quantize(t,base,initial);png=OUT/'texture.png';Image.fromarray(a).save(png)
  report.update(texture_png=str(png),texture_sha256=sha(png),quantization=q,gradient_steps=4,gradient_view_evaluations=12,continuous_compression_residual_fixed_to_block_start=True)
 elif job['mode']=='predict':
  with torch.no_grad():
   for sid in CAMERAS:
    image=scene(sid,mips[LEVELS[sid]]);a=(image[0].cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8);png=OUT/(sid+'_proxy.png');Image.fromarray(a).save(png)
    report['rows'].append({'sample_id':sid,'png':str(png),'png_sha256':sha(png),'texture_sha256':entry['png_sha256'],'level':LEVELS[sid]});persist()
 else:raise ValueError(job['mode'])
 assert all(torch.equal(v.detach().cpu(),before[k]) for k,v in model.state_dict().items())
 assert all(sha(p)==h for p,h in bound.items()) and sha(PRN)==PRN_SHA
 report.update(status='completed_'+job['mode'],checkpoint_state_unchanged=True,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20);persist()
if __name__=='__main__':
 try:main()
 except BaseException:report.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
