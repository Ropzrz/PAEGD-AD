"""Frozen a78 only; actual-coded forward and declared mip/RGB8 prior STE.

No shared corrector, trainable image residual, native attack image, or camera ID
enters the model. Camera IDs only locate frozen geometry/gray/depth inputs.
"""
from pathlib import Path
import functools,hashlib,json,sys
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';PRE=R/'experiments/shared_corrector_20261102'
sys.path.insert(0,str(R/'code'))
from prn_texture_preserve import load_checkpoint
from editable_regions import restricted_input,compose_editable
from uv_sampling import sample_repeat_uv
from attack_lit_gray_texture import letterbox_tensor
from attack_losses import mask_target_box,letterbox_target,box_overlap
from ue_codec_client import decode_bc1
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
def quantize(t):
 t=t.clamp(0,1);return t+((t*255).round()/255-t).detach()
class A78Prior:
 def __init__(self,ids,device='cuda:0'):
  self.ids=tuple(ids);self.device=device;self.bindings={};self.rows={};self.levels={};design=load(B/'design_freeze.json')
  def bound(p,h=None):
   p=Path(p);digest=sha(p);assert h is None or digest==h;self.bindings[str(p)]=digest;return load(p)
  bound(B/'design_freeze.json');prn=design['frozen_PRN'];assert prn['sha256']=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea';assert sha(prn['path'])==prn['sha256'];self.bindings[prn['path']]=prn['sha256']
  self.model=load_checkpoint(prn['path'],device).eval().requires_grad_(False);self.before={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
  cache=bound(PRE/'input_cache_20261102_023042_UTC/manifest.json');source=bound(PRE/'data/source_review_and_split.json');pool=set(design['final_pool_ids']);final_ids=set(self.ids)&pool
  assert not final_ids or set(self.ids)<=pool
  if final_ids:
   gate=bound(B/'final_technical_QA_freeze.json');selected=bound(B/'selected_texture_freeze.json');assert selected['updates_completed']==64 and selected['method_frozen'] and sha(selected['png'])==selected['png_sha256']
   assert gate['actual_visual_review_complete'] and final_ids<=set(gate['valid_ids'])
   context=bound(B/'pool_context_manifest.json');self.cameras={sid:{'file':context['rows'][sid]['camera_cache'],'sha256':context['rows'][sid]['camera_cache_sha256'],'geometry':context['rows'][sid]['geometry'],'geometry_sha256':context['rows'][sid]['geometry_sha256']} for sid in self.ids}
   for sid in self.ids:self.rows[sid]={'inputs':context['rows'][sid]['inputs']};self.levels[sid]=context['rows'][sid]['resident_level']
  else:
   assert set(self.ids)<=set(design['optimization_ids']+design['development_ids']);self.cameras={sid:cache['cameras'][sid] for sid in self.ids}
   for rows in source['groups'].values():
    for row in rows:
     sid=row['sample_id']
     if sid not in self.ids:continue
     if sid in self.levels:assert self.levels[sid]==row['resident_level']
     self.rows[sid]=row;self.levels[sid]=row['resident_level']
  assert set(self.rows)==set(self.ids)
  self.targets={}
  for sid in self.ids:
   cam=self.cameras[sid]
   for key,hkey in [('file','sha256'),('geometry','geometry_sha256')]:
    assert sha(cam[key])==cam[hkey];self.bindings[cam[key]]=cam[hkey]
   for item in self.rows[sid]['inputs'].values():assert sha(item['path'])==item['sha256'];self.bindings[item['path']]=item['sha256']
   with Image.open(self.rows[sid]['inputs']['target_mask']['path']) as im:mask=torch.from_numpy(np.array(im.convert('L'),copy=True))[None,None].float()/255
   self.targets[sid]=letterbox_target(mask_target_box(mask),(1080,1920),640).to(device)
 @functools.lru_cache(maxsize=2)
 def camera(self,sid):
  assert sid in self.ids;cam=self.cameras[sid];geometry=torch.load(cam['geometry'],map_location='cpu',weights_only=True);inp=self.rows[sid]['inputs']
  def rgb(path):
   with Image.open(path) as im:a=np.array(im.convert('RGB'),copy=True)
   return torch.from_numpy(a.transpose(2,0,1).copy())[None].float()/255
  ref=rgb(inp['reference']['path']);gray=rgb(inp['gray']['path'])
  with Image.open(inp['depth']['path']) as im:depth=torch.from_numpy(np.array(im.convert('L'),copy=True))[None,None].float()/255
  return geometry,ref,gray,depth
 def scene(self,sid,coded):
  c,ref,gray,depth=self.camera(sid);c={k:v.to(self.device) for k,v in c.items()};ref=ref.to(self.device)
  raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];image=quantize(compose_editable(self.model(restricted_input(raw,ref,c['region'],c['alpha']),gray.to(self.device),depth.to(self.device)),ref,c['region']))
  fixed=(c['region']==0).expand_as(image)
  # GPU RGB8 arithmetic can differ by one float ULP from CPU reference/255.
  # Preserve the original fixed-region values exactly, including zero gradient.
  image=torch.where(fixed,ref,image)
  assert torch.equal(image.detach()[fixed],ref.detach()[fixed])
  return image
 def loss(self,detector,sid,coded):
  full=self.scene(sid,coded);raw=detector(letterbox_tensor(full,640));v=(raw[0] if isinstance(raw,(tuple,list)) else raw)[0].T;wh=v[:,:4];boxes=torch.cat([wh[:,:2]-wh[:,2:]/2,wh[:,:2]+wh[:,2:]/2],-1);iop,_=box_overlap(boxes,self.targets[sid]);mask=iop>.6
  return v[mask,4:].max() if mask.any() else v[:,4:].sum()*0
 def chain(self,entry):
  e=load(entry);assert sha(e['png'])==e['png_sha256'] and sha(e['response'])==e['response_sha256'];m=load(e['response'])['metadata'];assert m['encoder']=='UE5 Oodle Texture' and m['pixel_format']=='PF_DXT1' and m['srgb'] and m['oodle_effort']==20 and m['oodle_rdo']==0 and len(e['mips'])==10
  result={}
  for level in set(self.levels.values()):
   row=e['mips'][level];assert sha(row['file'])==row['sha256'];result[level]=decode_bc1(Path(row['file']).read_bytes(),row['width'],row['height']).to(self.device)
  return result
 def unchanged(self):
  assert all(torch.equal(self.before[k],v.detach().cpu()) for k,v in self.model.state_dict().items())
  assert all(sha(p)==h for p,h in self.bindings.items())
