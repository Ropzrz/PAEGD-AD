"""Actual a78/decoded-BC1 input cache, with exact masks and geometry QA. No training."""
from pathlib import Path
import collections,datetime,hashlib,json,os,subprocess,sys,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')
O=B/('input_cache_'+stamp);O.mkdir();(O/'pairs').mkdir();(O/'cameras').mkdir();(O/'qa').mkdir()
state={'status':'checking_GPU_admission','pid':os.getpid(),'output':str(O),'pairs_completed':0,'training_updates':0,'new_UE_frames':0}
def persist():save(O/'status.json',state)
def main():
 persist();raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 candidates=[]
 for line in raw.splitlines():
  index,uuid,free,util=[s.strip() for s in line.split(',')]
  if int(free)>=20000 and int(util)<=5:candidates.append((int(free),int(index),uuid))
 assert candidates,'No eligible idle GPU; no process intervention'
 free,index,uuid=max(candidates);save(O/'gpu_preflight.json',{'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'snapshot':raw,'physical_index':index,'uuid':uuid,'free_mib':free,'foreign_process_action':'log_only_no_proactive_yield'})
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
 torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 device='cuda:0';review=load(B/'data/source_review_and_split.json');bindings={str(B/'data/source_review_and_split.json'):sha(B/'data/source_review_and_split.json')}
 for p,h in review['source_bindings'].items():assert sha(p)==h,p
 prn=R/'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt';assert sha(prn)=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea';bindings[str(prn)]=sha(prn)
 model=load_checkpoint(prn,device).eval();model.requires_grad_(False);before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
 renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False)
 for p in [R/'Truck/Truck.obj',R/'material_alignment/verified_mapping.json',Path(__file__),R/'code/renderer.py',R/'code/uv_sampling.py',R/'code/editable_regions.py',R/'code/dataset.py',R/'code/prn_texture_preserve.py',R/'experiments/survival_anchor_20261030/code/frozen_context.py']:bindings[str(p)]=sha(p)
 save(O/'source_freeze.json',{'bindings':bindings,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'model_training':False})
 groups=collections.defaultdict(lambda:collections.defaultdict(list))
 for split,rows in review['groups'].items():
  for row in rows:groups[row['sample_id']][row['texture_sha256']].append({**row,'corrector_role':split})
 reader=TACODataset.__new__(TACODataset);reader.movie_dir=R/'MovieRenders';reader.dtd_raw_dir=R/'images';reader.texture_size=512;reader.ue_units_per_obj_unit=100.;reader.samples=[]
 manifest={'status':'building','cameras':{},'pairs':[],'groups':review['counts'],'source_freeze_sha256':sha(O/'source_freeze.json'),'all_actual_visual_review_complete':False,'training_updates':0,'new_UE_frames':0}
 def image(path):
  with Image.open(path) as im:a=np.array(im.convert('RGB'),copy=True)
  return torch.from_numpy(a.transpose(2,0,1).copy())[None].float().to(device)/255
 def thumb(t):return Image.fromarray((t.detach().clamp(0,1)[0].cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).resize((320,180))
 with torch.inference_mode():
  for sid,conditions in sorted(groups.items()):
   first=next(iter(conditions.values()))[0];inp=first['inputs'];meta=Path(inp['metadata']['path']);info=load(meta)
   spec={'sample_id':sid,'json_path':meta,'info':info,'files':{k:Path(inp[n]['path']) for k,n in [('x_ref','reference'),('x_gray','gray'),('mask','target_mask'),('x_d','depth')]},'texture_path':reader._resolve_texture(str(info['texture_id']))}
   reader.samples=[spec];s=reader[0];c=context(renderer,s)
   alpha=c['alpha']>.5;mask=s['mask'][None].to(device)>.5;iou=float((alpha&mask).sum()/(alpha|mask).sum().clamp_min(1));assert iou>=.9,(sid,iou)
   region=c['region'];assert not (region.bool()&~mask).any() and region.sum()>0
   ref=s['x_ref'][None].to(device);gray=s['x_gray'][None].to(device);depth=s['x_d'][None].to(device)
   # Spatially constant ancillary inputs, never a camera embedding.
   mask640=F.pad(F.interpolate(region.float(),size=(360,640),mode='nearest'),(0,0,140,140))
   static={'gray':letterbox_tensor(gray,640).cpu(),'depth':letterbox_tensor(depth,640).repeat(1,3,1,1).cpu(),'editable':mask640.cpu(),'reference':letterbox_tensor(ref,640).cpu()}
   cf=O/'cameras'/(sid+'.pt');torch.save(static,cf)
   geometry=O/'cameras'/(sid+'_geometry.pt');torch.save({k:v.cpu() for k,v in c.items()},geometry)
   tiles=[('reference',ref),('actual gray',gray),('editable region',region.float().repeat(1,3,1,1))]
   manifest['cameras'][sid]={'file':str(cf),'sha256':sha(cf),'geometry':str(geometry),'geometry_sha256':sha(geometry),'geometry_iou':iou,'editable_pixels':int(region.sum()),'original_PRN_role':first['original_PRN_role']}
   for th,observations in sorted(conditions.items()):
    row=observations[0];level=row['resident_level'];assert all(x['resident_level']==level for x in observations)
    entry=load(row['codec']['entry']);mip=entry['mips'][level];coded=decode_bc1(Path(mip['file']).read_bytes(),mip['width'],mip['height']).to(device)
    raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];restricted=restricted_input(raw,ref,region,c['alpha']);full=compose_editable(model(restricted,gray,depth),ref,region)
    numeric=(full.clamp(0,1)*255).round()/255
    native=[image(x['native_png']) for x in observations]
    target=torch.cat([letterbox_tensor(x,640).cpu() for x in native]);file=O/'pairs'/(sid+'_'+th+'.pt')
    torch.save({'coded_render':letterbox_tensor(restricted,640).cpu(),'prn':letterbox_tensor(numeric,640).cpu(),'targets':target,'resident_scale':float(level)/9.,'native_pngs':[x['native_png'] for x in observations]},file)
    manifest['pairs'].append({'sample_id':sid,'texture_sha256':th,'corrector_role':row['corrector_role'],'cache':str(file),'cache_sha256':sha(file),'repeat_observations':len(observations),'native_sha256':[x['native_png_sha256'] for x in observations],'codec_entry_sha256':row['codec']['entry_sha256']})
    tiles.extend([(th[:8]+' proxy',numeric),(th[:8]+' UE',native[0])])
    state.update(status='building_actual_coded_a78_pair_cache',physical_gpu=index,pairs_completed=len(manifest['pairs']),last_camera=sid);persist()
    del coded,raw,restricted,full,numeric,native,target
   panel=Image.new('RGB',(960,200*((len(tiles)+2)//3)),(25,25,25));draw=ImageDraw.Draw(panel)
   for n,(name,tensor) in enumerate(tiles):
    x=(n%3)*320;y=(n//3)*200;panel.paste(thumb(tensor),(x,y+20));draw.text((x+4,y+3),sid+' '+name,fill='white')
   panel.save(O/'qa'/(sid+'.png'));manifest['cameras'][sid]['QA_panel']=str(O/'qa'/(sid+'.png'))
   save(O/'manifest.json',manifest)
   del c,s,tiles,ref,gray,depth,region,mask640,static
 assert all(torch.equal(before[k],v.cpu()) for k,v in model.state_dict().items())
 assert all(sha(p)==h for p,h in bindings.items())
 manifest.update(status='completed_actual_coded_a78_cache_pending_actual_visual_review',PRN_unchanged=True,source_bindings=bindings)
 save(O/'manifest.json',manifest);state.update(status=manifest['status'],cameras_completed=len(groups),PRN_unchanged=True,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20);persist()
 print(json.dumps(state),flush=True)
try:main()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
