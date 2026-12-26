"""Pool geometry/gray/depth technical inputs only; no detector or PRN inference."""
from pathlib import Path
import datetime,hashlib,json,os,sys
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103'
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 job=load(sys.argv[1]);gpu=load(job['gpu_preflight']);os.environ['CUDA_VISIBLE_DEVICES']=gpu['chosen']['uuid']
 for p,h in load(B/'context_source_freeze.json')['bindings'].items():assert sha(p)==h,p
 import torch
 import torch.nn.functional as F
 import numpy as np
 from PIL import Image
 sys.path[:0]=[str(R/'code'),str(R/'experiments/survival_anchor_20261030/code')]
 from dataset import TACODataset
 from renderer import DifferentiableRenderer
 from frozen_context import context
 from attack_lit_gray_texture import letterbox_tensor
 torch.set_num_threads(4);torch.cuda.set_device(0)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 O=Path(job['output']);O.mkdir(exist_ok=False);ids=load(B/'final24_pool_freeze.json')['ids'];grayfile=Path(job['gray_rows']);grays=load(grayfile);available={r['sample_id']:r for r in grays['rows']};assert set(available)<=set(ids)
 renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device='cuda:0',image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').cuda().eval().requires_grad_(False)
 reader=TACODataset.__new__(TACODataset);reader.movie_dir=R/'MovieRenders';reader.dtd_raw_dir=R/'images';reader.texture_size=512;reader.ue_units_per_obj_unit=100.;rows={};bindings={str(grayfile):sha(grayfile)}
 with torch.inference_mode():
  for sid in ids:
   if sid not in available:continue
   gray=available[sid];assert sha(gray['png'])==gray['png_sha256'];folder=R/'MovieRenders'/sid;meta=folder/('LS_TruckRendering_'+sid+'.json');info=load(meta)
   files={k:reader._resolve_pass_file(folder,name,sid) for k,name in [('x_ref','rgb'),('x_d','Depth'),('mask','Mask')]};files['x_gray']=Path(gray['png']);texture=reader._resolve_texture(info['texture_id']);reader.samples=[{'sample_id':sid,'json_path':meta,'info':info,'files':files,'texture_path':texture}];sample=reader[0]
   c=context(renderer,sample);alpha=c['alpha']>.5;mask=sample['mask'][None].cuda()>.5;edit=c['region']>.5
   iou=float((alpha&mask).sum()/(alpha|mask).sum().clamp_min(1));outside=int((edit&~mask).sum());editable=int(edit.sum())
   static={'gray':letterbox_tensor(sample['x_gray'][None],640),'depth':letterbox_tensor(sample['x_d'][None],640).repeat(1,3,1,1),'editable':F.pad(F.interpolate(c['region'].float().cpu(),size=(360,640),mode='nearest'),(0,0,140,140)),'reference':letterbox_tensor(sample['x_ref'][None],640)}
   cf=O/(sid+'_camera.pt');gf=O/(sid+'_geometry.pt');torch.save(static,cf);torch.save({k:v.cpu() for k,v in c.items()},gf)
   inputs={name:{'path':str(p),'sha256':sha(p)} for name,p in [('metadata',meta),('reference',files['x_ref']),('depth',files['x_d']),('target_mask',files['mask']),('gray',files['x_gray'])]}
   for item in inputs.values():bindings[item['path']]=item['sha256']
   bindings[str(texture)]=sha(texture)
   with Image.open(files['x_d']) as im:depth=np.array(im.convert('L'))
   em=edit.squeeze().cpu().numpy();tm=mask.squeeze().cpu().numpy();fractions=[float(((depth<t)&em).sum()/max(editable,1)) for t in range(131,166)]
   rows[sid]={'sample_id':sid,'camera_cache':str(cf),'camera_cache_sha256':sha(cf),'geometry':str(gf),'geometry_sha256':sha(gf),'inputs':inputs,'resident_level':gray['resident_level'],'geometry_iou':iou,'editable_pixels':editable,'editable_outside_original_mask':outside,'numeric_geometry_gate_passed':iou>=.9 and outside==0 and editable>0,'depth_foreground_diagnostic':{'cutoff':150,'editable_fraction':float(((depth<150)&em).sum()/max(editable,1)),'target_fraction':float(((depth<150)&tm).sum()/max(int(tm.sum()),1)),'cutoff_range':[131,165],'editable_fraction_bounds':[min(fractions),max(fractions)],'not_ground_truth_or_automatic_QA_decision':True}}
   save(O/'prefix.json',{'status':'building_pool24_technical_inputs_no_attack_calls','rows':rows})
 result={'status':'built_available_pool_technical_inputs_pending_actual_visual_QA','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pool_ids':ids,'rows':rows,'gray_capture_incomplete':grays['capture_incomplete'],'missing_gray_ids':[s for s in ids if s not in rows],'actual_visual_review_complete':False,'final_attack_results_read':0,'PRN_detector_or_texture_updates':0,'source_bindings':bindings,'source_sha256':sha(__file__)}
 with (B/'pool_context_manifest.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'status':result['status'],'contexts':len(rows),'geometry_numeric_invalid':[s for s,r in rows.items() if not r['numeric_geometry_gate_passed']],'missing':result['missing_gray_ids']},indent=2))
if __name__=='__main__':main()
