"""Post-selection final6 proxy only; never feeds checkpoint choice or optimizer."""
from common import *
import os
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(exist_ok=False);gpu=load(job['gpu_preflight'])['chosen'];os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
import numpy as np
from PIL import Image
import torch
from renderer import DifferentiableRenderer
from prn_texture_preserve import load_checkpoint
from editable_regions import restricted_input,compose_editable
from uv_sampling import sample_repeat_uv
from ue_codec_client import decode_bc1
sys.path.insert(0,str(PRE/'code'))
from frozen_context import context
torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;selected=load(B/'selected_png_freeze.json');assert selected['optimization_steps_completed']==960;ss,binding=samples(FINAL,load(job['gray_manifest'])['rows']);model=load_checkpoint(PRN,'cuda:0');model.requires_grad_(False);before={k:v.cpu().clone() for k,v in model.state_dict().items()};renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device='cuda:0',image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to('cuda:0').eval();renderer.requires_grad_(False);levels=load(job['levels'])['levels'];rows=[]
with torch.inference_mode():
 for condition,entry in [('I',selected['initial_codec_entry']),('F',selected['selected_codec_entry'])]:
  meta=load(entry);assert sha(meta['png'])==meta['png_sha256']==selected['initial_png_sha256' if condition=='I' else 'png_sha256'];chain={}
  for level in set(levels.values()):
   m=meta['mips'][level];assert sha(m['file'])==m['sha256'];chain[level]=decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to('cuda:0')
  for sid in FINAL:
   s=ss[sid];c=context(renderer,s);data={k:s[k][None].to('cuda:0') for k in ['x_ref','x_gray','x_d']};raw=sample_repeat_uv(chain[levels[sid]],c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];inp=restricted_input(raw,data['x_ref'],c['region'],c['alpha']);image=compose_editable(model(inp,data['x_gray'],data['x_d']),data['x_ref'],c['region']);a=(image[0].cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8);f=OUT/(sid+'_'+condition+'.png');Image.fromarray(a).save(f);outside=~c['region'][0,0].cpu().numpy().astype(bool);ref=(s['x_ref'].permute(1,2,0).numpy()*255).round().astype(np.uint8);assert np.array_equal(a[outside],ref[outside]);rows.append({'sample_id':sid,'condition':condition,'png':str(f),'png_sha256':sha(f),'texture_sha256':meta['png_sha256'],'resident_level':levels[sid]})
assert all(torch.equal(before[k],v.cpu()) for k,v in model.state_dict().items()) and sha(PRN)==PRN_SHA;save(OUT/'status.json',{'status':'completed_postfreeze_final6_samePNG_proxy','rows':rows,'source_bindings':binding,'checkpoint_state_unchanged':True,'prn_updates':0,'selected_png_freeze_sha256':sha(B/'selected_png_freeze.json'),'physical_gpu':gpu['physical_index'],'source_sha256':sha(__file__)})
