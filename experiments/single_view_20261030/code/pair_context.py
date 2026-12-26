"""The existing D model/image/loss contracts, shared by diagnosis and later fixed arms."""
from pathlib import Path
import sys
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';PRE=R/'experiments/survival_anchor_20261030'
sys.path[:0]=[str(R/'code'),str(OLD/'code'),str(PRE/'code')]
from feedback_common import LEVELS,PRN,PRN_SHA,load,save,sha,rgb
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from renderer import DifferentiableRenderer
from prn_texture_preserve import load_checkpoint
from editable_regions import restricted_input,compose_editable
from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target,box_overlap
from attack_lit_gray_texture import letterbox_tensor
from uv_sampling import sample_repeat_uv
from ue_codec_client import decode_bc1
from frozen_context import context
from two_factor_methods import anchored_image,survival_term,SURVIVAL_WEIGHT
from ultralytics import YOLO,__version__

PAIR=('2128','1636')
from pair_inputs import development_pair_samples

def quant(t):return (t[0].detach().cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
class FrozenPairD:
 def __init__(self,out):
  self.out=out
  torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
  assert sha(PRN)==PRN_SHA and __version__=='8.4.183';self.device='cuda:0';self.model=load_checkpoint(PRN,self.device);self.model.requires_grad_(False);self.before={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()};self.detector=YOLO(str(R/'yolov8x.pt')).model.float().to(self.device).eval();self.detector.requires_grad_(False)
  self.cfg=load(PRE/'frozen/config.json');self.previous=Path(load(PRE/'experiment_launch.json')['output']);self.generated=load(self.previous/'generate/status.json');self.base=rgb(self.cfg['initial_png']).astype(float);self.origin=rgb(self.cfg['global_reference_png']).astype(float)
  self.initial_entry=load(self.previous/'generation_manifest.json')['initial_codec_entry'];self.d_entry=load(self.previous/'codec_entries.json')['entries']['D'];self.d_png=self.generated['groups']['D']['texture_png']
  samples,bindings=development_pair_samples();renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=self.device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(self.device).eval();renderer.requires_grad_(False)
  self.contexts={};self.data={};self.targets={};self.sets={};self.actual={};self.p0={};self.identity={}
  baseline=Path(load(PRE/'baseline_launch.json')['output']);basestate=load(baseline/'status.json')
  sources=[PRN,R/'yolov8x.pt',PRE/'code/two_factor_methods.py',PRE/'code/frozen_context.py',PRE/'frozen/config.json',PRE/'frozen/freeze.json',OLD/'code/feedback_common.py',R/'code/renderer.py',R/'code/attack_losses.py',R/'code/editable_regions.py',R/'code/uv_sampling.py',R/'code/prn_texture_preserve.py',R/'code/prn_network.py',Path(__file__),Path(self.initial_entry),Path(self.d_entry),Path(self.d_png)]
  self.bindings={str(p):sha(p) for p in sources};self.bindings.update(bindings)
  initial_chain=self.decode(self.initial_entry)
  for sid in PAIR:
   s=samples[sid];self.contexts[sid]=context(renderer,s);self.data[sid]={k:s[k][None].to(self.device) for k in ['x_ref','x_gray','x_d']};self.targets[sid]=letterbox_target(mask_target_box(s['mask']),(1080,1920),640).to(self.device)
   c=self.cfg['candidate_sets'][sid];assert sha(c['file'])==c['sha256'];self.sets[sid]=torch.from_numpy(np.load(c['file']).astype(bool)).to(self.device);self.bindings[c['file']]=c['sha256']
   a=basestate['results'][sid+'_initial'];assert sha(a['png'])==a['sha256'];self.bindings[a['png']]=a['sha256']
   with Image.open(a['png']) as im:u=np.array(im.convert('RGB'),copy=True)
   self.actual[sid]=torch.from_numpy(u).permute(2,0,1)[None].float().to(self.device)/255
   ref=self.generated['groups']['D']['references'][sid];assert sha(ref['file'])==ref['sha256'];self.bindings[ref['file']]=ref['sha256']
   with torch.no_grad():
    self.p0[sid]=self.full(sid,initial_chain[LEVELS[sid]]).detach().clone();old=torch.from_numpy(np.load(ref['file'])['scene'])[None].to(self.device);error=float((old-self.p0[sid]).abs().max());assert error<=1e-6
    image=anchored_image(self.p0[sid],self.p0[sid],self.actual[sid],self.contexts[sid]['region']);assert torch.equal(image,self.actual[sid]) and np.array_equal(quant(image),u)
   f=out/(sid+'_P0.npz');np.savez_compressed(f,scene=self.p0[sid][0].cpu().numpy());self.identity[sid]={'old_P0_max_error':error,'float_identity':True,'RGB8_identity':True,'P0_file':str(f),'P0_sha256':sha(f)}
  del renderer,samples
 def decode(self,entry):
  e=load(entry);result={}
  for level in {LEVELS[s] for s in PAIR}:
   m=e['mips'][level];assert sha(m['file'])==m['sha256'];result[level]=decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to(self.device)
   if hasattr(self,'bindings'):self.bindings[m['file']]=m['sha256']
  return result
 def variable(self,array):return torch.from_numpy(array.transpose(2,0,1).copy())[None].float().to(self.device).div_(255).requires_grad_(True)
 def pools(self,array):
  t=self.variable(array).detach();return {level:(F.avg_pool2d(t,2**level) if level else t).detach() for level in {LEVELS[s] for s in PAIR}}
 def full(self,sid,coded):
  c=self.contexts[sid];s=self.data[sid];raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];inp=restricted_input(raw,s['x_ref'],c['region'],c['alpha']);prediction=self.model(inp,s['x_gray'],s['x_d']);return compose_editable(prediction,s['x_ref'],c['region'])
 def image(self,sid,var,chain,pooled,reset_reference=False):
  level=LEVELS[sid];pool=F.avg_pool2d(var,2**level) if level else var;p=self.full(sid,chain[level]+(pool-pooled[level]))
  if reset_reference:
   # Exactly the prior D first-step rule: detach this same gradient-bearing P(t0).
   self.p0[sid]=p.detach().clone();ref=self.generated['groups']['D']['references'][sid];old=torch.from_numpy(np.load(ref['file'])['scene'])[None].to(self.device);error=float((old-self.p0[sid]).abs().max());assert error<=1e-6
   f=self.out/(sid+'_P0.npz');np.savez_compressed(f,scene=self.p0[sid][0].cpu().numpy());self.identity[sid].update(old_P0_max_error=error,P0_sha256=sha(f),reference_from_actual_initial_gradient_forward=True)
  return anchored_image(p,self.p0[sid],self.actual[sid],self.contexts[sid]['region'])
 def objective(self,image,sid):
  raw=self.detector(letterbox_tensor(image,640));cls,loc,_,_,_=all_class_iop_loss(raw,self.targets[sid],80,.6,.45);original=cls+.01*loc;surv=survival_term(raw,self.sets[sid]);objective=original+SURVIVAL_WEIGHT*surv
  p=raw[0] if isinstance(raw,(tuple,list)) else raw;v=p[0].T;xywh=v[:,:4];boxes=torch.cat([xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2],-1);iop,_=box_overlap(boxes,self.targets[sid]);selected=iop>.6;scores=v[:,4:][selected]
  values={'original_loss':float(original.detach()),'survival_unweighted':float(surv.detach()),'combination_objective':float(objective.detach()),'V':float(scores[:,[2,5,7]].max().detach()) if len(scores) else 0.,'S':float(scores.max().detach()) if len(scores) else 0.}
  return objective,values
 def verify(self):
  assert all(torch.equal(v.detach().cpu(),self.before[k]) for k,v in self.model.state_dict().items()) and sha(PRN)==PRN_SHA
  assert all(sha(p)==h for p,h in self.bindings.items());assert all(sha(p)==h for p,h in load(PRE/'frozen/freeze.json')['source_bindings'].items())
