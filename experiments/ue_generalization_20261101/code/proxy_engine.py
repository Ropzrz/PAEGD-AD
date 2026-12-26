"""Frozen PRN/full-scene interfaces; no calibration or PRN learning hidden here."""
from stage_common import *
import numpy as np
from PIL import Image
import torch
import copy
from calibration import canonical_value,calibrated_image
from renderer import DifferentiableRenderer
from prn_texture_preserve import load_checkpoint
from editable_regions import restricted_input,compose_editable
from uv_sampling import sample_repeat_uv
from ue_codec_client import decode_bc1
sys.path.insert(0,str(PRE/'code'))
from frozen_context import context

def pixels(t):return (t.detach()[0].cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
def save_png(t,path):
 a=pixels(t);Image.fromarray(a).save(path);return a
def image_tensor(path,device='cpu'):
 with Image.open(path) as im:a=np.array(im.convert('RGB'),copy=True)
 return torch.from_numpy(a.transpose(2,0,1).copy())[None].float().to(device)/255

class ProxyEngine:
 def __init__(self,device,ids=TRAIN,gray=None,levels=None):
  self.device=device;self.ids=tuple(ids);ss,self.bindings=samples(ids,gray);self.model=load_checkpoint(PRN,device).eval();self.model.requires_grad_(False);self.before={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()};self.levels=levels or load(B/'resident_levels.json')['levels'];renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False);self.contexts={};self.data={};self.masks={};self.geometry_iou={}
  source=load(PARENT/'initial_calibration_sources.json')['anchors'][0]['rows']
  for sid,s in ss.items():
   c=context(renderer,s);alpha=c['alpha']>.5;mask=s['mask'][None].to(device)>.5;iou=float((alpha&mask).sum()/(alpha|mask).sum().clamp_min(1));assert iou>=.9,(sid,'geometric IoU below existing contract',iou);self.geometry_iou[sid]=iou
   if sid in SPLIT['training_original12']:
    old=torch.from_numpy(np.load(source[sid]['editable_mask'])).to(device);assert torch.equal(c['region'],old),(sid,'editable region changed')
   self.contexts[sid]={key:value.detach().cpu() for key,value in c.items()};self.data[sid]={key:s[key][None].cpu() for key in ['x_ref','x_gray','x_d']};self.masks[sid]=self.contexts[sid]['region']
   del c,alpha,mask
  self.anchor_cache={};del renderer,ss;torch.cuda.empty_cache()
 def unchanged(self):
  assert all(torch.equal(self.before[k],v.detach().cpu()) for k,v in self.model.state_dict().items()) and sha(PRN)==PRN_SHA
 def _scene_raw(self,sid,coded):
  c={k:v.to(self.device) for k,v in self.contexts[sid].items()};s={k:v.to(self.device) for k,v in self.data[sid].items()};raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];inp=restricted_input(raw,s['x_ref'],c['region'],c['alpha']);return compose_editable(self.model(inp,s['x_gray'],s['x_d']),s['x_ref'],c['region'])
 def scene(self,sid,coded,texture_sha=None):
  live=self._scene_raw(sid,coded);cached=self.anchor_cache.get((texture_sha,sid))
  return canonical_value(live,cached.to(self.device)) if cached is not None else live
 def chain(self,entry):
  e=load(entry);assert sha(e['png'])==e['png_sha256'];r=load(e['response']);assert sha(e['response'])==e['response_sha256'];m=r['metadata'];assert m['encoder']=='UE5 Oodle Texture' and m['pixel_format']=='PF_DXT1' and m['srgb'] and m['oodle_effort']==20 and m['oodle_rdo']==0 and not r['assets_saved'];chain={}
  for level in set(self.levels[s] for s in self.ids):
   row=e['mips'][level];assert sha(row['file'])==row['sha256'];chain[level]=decode_bc1(Path(row['file']).read_bytes(),row['width'],row['height']).to(self.device)
  return chain
 @torch.no_grad()
 def prepare_anchor_cache(self,anchors,folder):
  """Archive fresh same-PNG proxy; preserve legacy pixels and diagnose their drift.

  Exact UE-input restoration uses this single content-addressed forward. Legacy
  cross-run RGB8 equality is NOT claimed. No efficacy result enters this rule.
  """
  folder=Path(folder);folder.mkdir(exist_ok=False);active=copy.deepcopy(anchors);reviews=[]
  for anchor in active:
   chain=self.chain(anchor['codec_entry']);tsha=anchor['texture_sha256'];assert load(anchor['codec_entry'])['png_sha256']==tsha;target=folder/anchor['anchor'];target.mkdir()
   for sid in self.ids:
    row=anchor['rows'][sid];legacy=row['full_proxy'];assert sha(legacy['png'])==legacy['png_sha256'];fresh=self._scene_raw(sid,chain[self.levels[sid]]);file=target/(sid+'.png');key=(tsha,sid);existing=self.anchor_cache.get(key);predicted=save_png(existing if existing is not None else fresh,file);replay_delta=np.abs(predicted.astype(np.int16)-pixels(fresh).astype(np.int16));assert int(replay_delta.max())<=1 and float((replay_delta>0).mean())<=.001,(sid,'Canonical repeated texture replay exceeds frozen bound')
    with Image.open(legacy['png']) as im:previous=np.array(im.convert('RGB'),copy=True)
    delta=np.abs(predicted.astype(np.int16)-previous.astype(np.int16));drift={'max_byte_error':int(delta.max()),'changed_channels':int((delta>0).sum()),'changed_fraction':float((delta>0).mean())}
    assert drift['max_byte_error']<=1 and drift['changed_fraction']<=.001,(sid,'Beyond declared FP32/RGB8 replay-drift bound',drift)
    canonical=image_tensor(file);self.anchor_cache[(tsha,sid)]=canonical;row['legacy_full_proxy']=legacy;row['full_proxy']={'sample_id':sid,'png':str(file),'png_sha256':sha(file),'texture_sha256':tsha,'canonical_same_actual_coded_forward':True,'legacy_metrics_not_reused':True}
    current=self.scene(sid,chain[self.levels[sid]],tsha);assert np.array_equal(pixels(current),predicted)
    restored=[]
    for u in row['native']:
     assert sha(u['png'])==u['png_sha256'];actual=image_tensor(u['png'],self.device);calibrated=calibrated_image(current,canonical.to(self.device),actual,self.masks[sid].to(self.device));assert torch.equal(calibrated,actual),(sid,'UE anchor input not exact');restored.append({'repeat':u['repeat'],'native_png_sha256':u['png_sha256'],'exact_UE_input':True})
    reviews.append({'anchor':anchor['anchor'],'sample_id':sid,'texture_sha256':tsha,'fresh_proxy_sha256':sha(file),'legacy_proxy_sha256':legacy['png_sha256'],'legacy_replay_drift':drift,'duplicate_texture_reuses_first_same_key_canonical':existing is not None,'fresh_to_same_key_canonical_max_byte_error':int(replay_delta.max()),'canonical_forward_exact':True,'UE_inputs':restored})
   del chain
  self.unchanged();save(folder/'manifest.json',{'status':'passed_canonical_actual_coded_anchor_and_exact_UE_input_restoration','anchors':active,'reviews':reviews,'source_sha256':sha(__file__),'numerical_rules_sha256':sha(B/'NUMERICAL_EXECUTION_RULES.json'),'legacy_replay_exact_claimed':False,'PRN_unchanged':True,'new_texture_updates':0,'new_UE_frames':0});return active
 @torch.inference_mode()
 def verify_anchors(self,anchors,output):
  rows=[]
  for anchor in anchors:
   chain=self.chain(anchor['codec_entry']);assert load(anchor['codec_entry'])['png_sha256']==anchor['texture_sha256']
   for sid in self.ids:
    predicted=pixels(self.scene(sid,chain[self.levels[sid]]));stored=anchor['rows'][sid]['full_proxy'];assert sha(stored['png'])==stored['png_sha256']
    with Image.open(stored['png']) as im:expected=np.array(im.convert('RGB'),copy=True)
    if not np.array_equal(predicted,expected):
     delta=np.abs(predicted.astype(np.int16)-expected.astype(np.int16));save(output,{'status':'failed_fresh_actual_coded_anchor_forward_equality','anchor':anchor['anchor'],'sample_id':sid,'max_byte_error':int(delta.max()),'changed_channels':int((delta>0).sum()),'optimization_updates':0});raise AssertionError('Fresh actual-coded anchor forward does not equal cached RGB8: '+anchor['anchor']+'/'+sid)
    rows.append({'anchor':anchor['anchor'],'sample_id':sid,'exact_RGB8':True,'stored_proxy_sha256':stored['png_sha256'],'texture_sha256':anchor['texture_sha256'],'codec_entry_sha256':sha(anchor['codec_entry'])})
   del chain
  self.unchanged();save(output,{'status':'passed_fresh_actual_coded_anchor_forward_equality','rows':rows,'PRN_unchanged':True,'source_sha256':sha(__file__),'new_texture_updates':0,'new_UE_frames':0})
