"""Final-PNG gated new16 gray/depth/geometric contexts; no UE attack fitting."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 assert not (B/'test_context_manifest.json').exists(),'No replacement of already prepared final test contexts'
 job=load(sys.argv[1]);selection=load(B/'selected_texture_freeze.json');assert selection['optimization_steps_completed']==2560 and selection['method_and_corrector_frozen']
 assert sha(selection['png'])==selection['png_sha256'] and sha(selection['corrector_selection'])==selection['corrector_selection_sha256']
 freeze=load(B/'attack_source_freeze.json')
 for p,h in freeze['bindings'].items():assert sha(p)==h,p
 ids=load(B/'new_test_ids_freeze.json')['ids'];contract=load(job['gray_contract_review']);assert contract['shared_wrapper_sha256']==sha(B/'code/shared_native_capture.py') and len(contract['rows'])==16
 assert [r['sample_id'] for r in contract['rows']]==ids
 gpu=load(job['gpu_preflight']);os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
 import torch
 import torch.nn.functional as F
 import numpy as np
 from PIL import Image
 sys.path[:0]=[str(R/'code'),str(R/'experiments/survival_anchor_20261030/code')]
 from dataset import TACODataset
 from renderer import DifferentiableRenderer
 from frozen_context import context
 from attack_lit_gray_texture import letterbox_tensor
 O=Path(job['output']);O.mkdir(exist_ok=False);renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device='cuda:0',image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').cuda().eval().requires_grad_(False)
 reader=TACODataset.__new__(TACODataset);reader.movie_dir=R/'MovieRenders';reader.dtd_raw_dir=R/'images';reader.texture_size=512;reader.ue_units_per_obj_unit=100.;rows={};bindings={str(B/'selected_texture_freeze.json'):sha(B/'selected_texture_freeze.json'),str(job['gray_contract_review']):sha(job['gray_contract_review'])}
 with torch.inference_mode():
  for sid,gray in zip(ids,contract['rows']):
   assert sid==gray['sample_id'] and sha(gray['png'])==gray['png_sha256'];folder=R/'MovieRenders'/sid;meta=folder/('LS_TruckRendering_'+sid+'.json');info=load(meta)
   files={k:reader._resolve_pass_file(folder,n,sid) for k,n in [('x_ref','rgb'),('x_d','Depth'),('mask','Mask')]};files['x_gray']=Path(gray['png']);texture=reader._resolve_texture(info['texture_id']);reader.samples=[{'sample_id':sid,'json_path':meta,'info':info,'files':files,'texture_path':texture}];s=reader[0]
   c=context(renderer,s);alpha=c['alpha']>.5;mask=s['mask'][None].cuda()>.5;iou=float((alpha&mask).sum()/(alpha|mask).sum().clamp_min(1));assert iou>=.9,(sid,'Invalid new16 geometry: stop, no replacement',iou)
   assert c['region'].sum()>0 and not (c['region'].bool()&~mask).any()
   static={'gray':letterbox_tensor(s['x_gray'][None],640),'depth':letterbox_tensor(s['x_d'][None],640).repeat(1,3,1,1),'editable':F.pad(F.interpolate(c['region'].float().cpu(),size=(360,640),mode='nearest'),(0,0,140,140)),'reference':letterbox_tensor(s['x_ref'][None],640)}
   cf=O/(sid+'_camera.pt');gf=O/(sid+'_geometry.pt');torch.save(static,cf);torch.save({k:v.cpu() for k,v in c.items()},gf)
   inputs={name:{'path':str(p),'sha256':sha(p)} for name,p in [('metadata',meta),('reference',files['x_ref']),('depth',files['x_d']),('target_mask',files['mask']),('gray',files['x_gray'])]}
   for item in inputs.values():bindings[item['path']]=item['sha256']
   bindings[str(texture)]=sha(texture)
   rows[sid]={'sample_id':sid,'camera_cache':str(cf),'camera_cache_sha256':sha(cf),'geometry':str(gf),'geometry_sha256':sha(gf),'inputs':inputs,'resident_level':gray['resident_level'],'geometry_iou':iou}
   save(O/'prefix.json',{'status':'building_post_final_PNG_test_contexts','rows':rows,'model_or_UE_attack_calls':0})
 assert len(rows)==16
 save(B/'test_context_manifest.json',{'status':'prepared16_post_final_PNG_gray_depth_geometry_contexts_pending_actual_visual_gate','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'method_final_png_freeze_sha256':sha(B/'selected_texture_freeze.json'),'all16_geometry_valid':True,'rows':rows,'source_bindings':bindings,'actual_visual_review_complete':False,'test_attack_images_read':0,'texture_or_model_updates':0,'source_sha256':sha(__file__)})
if __name__=='__main__':main()
