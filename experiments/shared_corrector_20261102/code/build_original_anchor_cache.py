"""Original249 supervised anchors, actual decoded BC1, frozen a78; no optimizer."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,time,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';C=B/'original_codec_20261102_023434_UTC'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
O=B/('original_anchor_cache_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_UTC'));O.mkdir();(O/'anchors').mkdir();(O/'qa').mkdir()
state={'status':'waiting_specific_original_codec_job','pid':os.getpid(),'codec':str(C),'anchors_completed':0,'training_updates':0,'new_UE_frames':0}
def persist():save(O/'status.json',state)
def main():
 persist()
 while True:
  status=load(C/'status.json')
  if status['status']=='completed249_original_training_texture_actual_codec_chains':break
  assert not status['status'].startswith('failed'),status
  assert 'encode_original_anchors.py' in Path('/proc/%d/cmdline'%status['pid']).read_bytes().decode().replace('\x00',' '),'Specific codec handle missing; no restart'
  time.sleep(3)
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 candidates=[]
 for line in raw.splitlines():
  idx,uuid,free,util=[x.strip() for x in line.split(',')]
  if int(free)>=20000 and int(util)<=5:candidates.append((int(free),int(idx),uuid))
 assert candidates,'No eligible idle GPU; no intervention';free,index,uuid=max(candidates)
 save(O/'gpu_preflight.json',{'snapshot':raw,'physical_index':index,'uuid':uuid,'foreign_process_action':'log_only_no_proactive_yield'})
 os.environ['CUDA_VISIBLE_DEVICES']=uuid
 import torch
 import torch.nn.functional as F
 import numpy as np
 from PIL import Image,ImageDraw
 sys.path[:0]=[str(R/'code'),str(R/'experiments/survival_anchor_20261030/code')]
 from dataset import TACODataset
 from renderer import DifferentiableRenderer
 from prn_texture_preserve import load_checkpoint
 from frozen_context import context
 from editable_regions import restricted_input,compose_editable
 from uv_sampling import sample_repeat_uv
 from ue_codec_client import decode_bc1
 from attack_lit_gray_texture import letterbox_tensor
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_device(0)
 original=load(B/'data/original_anchor_manifest.json');codec=load(C/'manifest.json');assert codec['source_manifest_sha256']==sha(B/'data/original_anchor_manifest.json')
 for p,h in original['source_bindings'].items():assert sha(p)==h,p
 PRN=R/'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt';assert sha(PRN)=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
 bindings={str(B/'data/original_anchor_manifest.json'):sha(B/'data/original_anchor_manifest.json'),str(C/'manifest.json'):sha(C/'manifest.json'),str(PRN):sha(PRN),str(Path(__file__)):sha(__file__)}
 model=load_checkpoint(PRN,'cuda:0').eval();model.requires_grad_(False);before={k:v.cpu().clone() for k,v in model.state_dict().items()}
 renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device='cuda:0',image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to('cuda:0').eval();renderer.requires_grad_(False)
 reader=TACODataset.__new__(TACODataset);reader.movie_dir=R/'MovieRenders';reader.dtd_raw_dir=R/'images';reader.texture_size=512;reader.ue_units_per_obj_unit=100.
 rows=[]
 with torch.inference_mode():
  for row in original['rows']:
   assert row['original_PRN_role']=='train';sid=row['sample_id'];inp=row['inputs'];meta=Path(inp['metadata']['path']);info=load(meta)
   reader.samples=[{'sample_id':sid,'json_path':meta,'info':info,'files':{k:Path(inp[n]['path']) for k,n in [('x_ref','reference'),('x_gray','gray'),('x_d','depth'),('mask','target_mask')]},'texture_path':Path(row['original_texture']['path'])}]
   s=reader[0];c=context(renderer,s);ref=s['x_ref'][None].cuda();gray=s['x_gray'][None].cuda();depth=s['x_d'][None].cuda();mask=s['mask'][None].cuda()>.5
   alpha=c['alpha']>.5;iou=float((alpha&mask).sum()/(alpha|mask).sum().clamp_min(1));region=c['region'];assert region.sum()>0 and not (region.bool()&~mask).any()
   spec=codec['entries'][row['prepared_texture_sha256']];assert sha(spec['entry'])==spec['entry_sha256'];entry=load(spec['entry']);assert entry['png_sha256']==row['prepared_texture_sha256']
   # Original supervised-domain anchor uses a predeclared base mip. No claim of
   # measured historical UE residency, unlike bound attack pairs.
   mip=entry['mips'][0];assert sha(mip['file'])==mip['sha256'];coded=decode_bc1(Path(mip['file']).read_bytes(),mip['width'],mip['height']).cuda()
   raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];rendered=restricted_input(raw,ref,region,c['alpha']);prn=compose_editable(model(rendered,gray,depth),ref,region);prn=(prn.clamp(0,1)*255).round()/255
   edit=F.pad(F.interpolate(region.float(),size=(360,640),mode='nearest'),(0,0,140,140))
   payload={'coded_render':letterbox_tensor(rendered,640).cpu(),'prn':letterbox_tensor(prn,640).cpu(),'gray':letterbox_tensor(gray,640).cpu(),'depth':letterbox_tensor(depth,640).repeat(1,3,1,1).cpu(),'editable':edit.cpu(),'target':letterbox_tensor(ref,640).cpu(),'resident_scale':0.}
   target=O/'anchors'/(sid+'.pt');torch.save(payload,target)
   geometry=O/'anchors'/(sid+'_geometry.pt');torch.save({k:v.cpu() for k,v in c.items()},geometry)
   # QA materials for later predeclared inspection, not automatic visual approval.
   panel=Image.new('RGB',(960,400),(25,25,25));draw=ImageDraw.Draw(panel)
   for n,(name,t) in enumerate([('original reference',ref),('lit gray',gray),('editable',region.float().repeat(1,3,1,1)),('actual coded input',rendered),('frozen a78',prn)]):
    im=Image.fromarray((t[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).resize((320,180));x=n%3*320;y=n//3*200;panel.paste(im,(x,y+20));draw.text((x+4,y+3),sid+' '+name,fill='white')
   panel.save(O/'qa'/(sid+'.png'))
   rows.append({'sample_id':sid,'original_PRN_role':'train','cache':str(target),'cache_sha256':sha(target),'geometry':str(geometry),'geometry_sha256':sha(geometry),'geometry_iou':iou,'codec_entry':spec['entry'],'codec_entry_sha256':spec['entry_sha256'],'QA_panel':str(O/'qa'/(sid+'.png'))})
   state.update(status='building_original249_actual_coded_a78_anchors',anchors_completed=len(rows),physical_gpu=index,last_camera=sid);persist()
   save(O/'manifest.json',{'status':'building','rows':rows,'source_bindings':bindings,'actual_visual_review_complete':False})
   del c,s,ref,gray,depth,mask,alpha,region,coded,raw,rendered,prn,edit,payload
 assert len(rows)==249 and all(torch.equal(before[k],v.cpu()) for k,v in model.state_dict().items())
 assert all(sha(p)==h for p,h in bindings.items())
 save(O/'manifest.json',{'status':'completed249_original_supervised_anchors_pending_QA','rows':rows,'source_bindings':bindings,'PRN_unchanged':True,'geometry_below_point9':[r['sample_id'] for r in rows if r['geometry_iou']<.9],'original_domain_residency_policy':'base_mip0_not_historical_native_residency_measurement','actual_visual_review_complete':False,'training_updates':0,'new_UE_frames':0})
 state.update(status='completed249_original_supervised_anchors_pending_QA',PRN_unchanged=True);persist()
try:main()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
