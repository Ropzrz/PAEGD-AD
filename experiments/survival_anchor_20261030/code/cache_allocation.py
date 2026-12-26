"""Bounded loss-mass diagnosis of existing UE/proxy PNGs, CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,traceback
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';NEW=R/'experiments/survival_anchor_20261030'
sys.path[:0]=[str(R/'code'),str(OLD/'code')]
from feedback_common import CAMERAS,sha,load,save
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO,__version__
from attack_losses import box_overlap,mask_target_box,letterbox_target,all_class_iop_loss
from attack_lit_gray_texture import letterbox_tensor
OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=False)
state={'status':'starting','pid':os.getpid(),'rows':[],'changes':[],'new_UE_images':0,'prn_updates':0,'final6_images_read':0,'source_sha256':sha(__file__)}
def persist():save(OUT/'status.json',state)
BINS=np.array([0,.05,.1,.25,.5,.75,1.000001])
def main():
 torch.set_num_threads(4);assert __version__=='8.4.183';weights=R/'yolov8x.pt';assert sha(weights)=='3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8'
 model=YOLO(str(weights)).model.float().cpu().eval();model.requires_grad_(False)
 run=Path(load(OLD/'feedback_active_launch.json')['output']);baseline=Path(load(OLD/'baseline_active_launch.json')['output']);diag=load(Path(load(OLD/'cached_diagnostic_launch.json')['output'])/'status.json')
 cached={x['source_png_sha256']:x for x in diag['rows']};inputs=[]
 for folder,group in [(baseline,'initial'),*[(run/f'checkpoint_{i:02d}/native',f'checkpoint{i}') for i in range(1,5)],(run/'control_native','control'),(run/'confirmation_native','confirmation')]:
  for row in load(folder/'official_evaluation.json')['rows']:
   inputs.append({'group':group,'method':'actual_ue','variant':row['variant'],'sample_id':row['sample_id'],'measurement':row})
 for folder,group in [(run/'initial_proxy/output','initial'),*[(run/f'checkpoint_{i:02d}/feedback_proxy/output',f'checkpoint{i}') for i in range(1,5)],(run/'control_final_proxy/output','control')]:
  rows=load(folder/'status.json')['rows']
  if group=='initial':official=load(run/'initial_proxy_evaluation.json')['rows']
  elif group=='control':official=load(run/'control_final_proxy_evaluation.json')['rows']
  else:official=load(run/f"checkpoint_{int(group[-1]):02d}/proxy_evaluation.json")['rows']
  for row in rows:
   m=next(x for x in official if x['sample_id']==row['sample_id']);inputs.append({'group':group,'method':'proxy','variant':group,'sample_id':row['sample_id'],'measurement':m})
 assert len(inputs)==42
 state.update(status='running_loss_allocation',detector_sha256=sha(weights),source_run=str(run),source_result_sha256=sha(run/'development_result.json'),confidence_bins=BINS.tolist(),source_protocol_sha256=sha(NEW/'docs/CACHE_DIAG_PROTOCOL.md'));persist()
 for sid in CAMERAS:
  path=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
  with Image.open(path) as im:mask=torch.from_numpy(np.array(im.convert('L'),copy=True))[None].float()/255
  target=letterbox_target(mask_target_box(mask),(1080,1920),640);arrays={};metrics={}
  for index,row in enumerate([x for x in inputs if x['sample_id']==sid]):
   m=row['measurement'];p=Path(m['png']);assert sha(p)==m['png_sha256'];key=sid+'_'+row['method']+'_'+row['group']+'_'+str(index)
   if m['png_sha256'] in cached:
    c=cached[m['png_sha256']];assert sha(c['raw_npz'])==c['raw_sha256'];z=np.load(c['raw_npz']);ar={k:z[k] for k in z.files};reuse=True
   else:
    with Image.open(p) as im:a=np.array(im.convert('RGB'),copy=True)
    with torch.inference_mode():
     x=torch.from_numpy(a).permute(2,0,1)[None].float()/255;pred=model(letterbox_tensor(x,640));cls,loc,_,_,_=all_class_iop_loss(pred,target,80,.6,.45)
     assert abs(float(cls+.01*loc)-m['loss'])<2e-4,(key,float(cls+.01*loc),m['loss'])
     v=(pred[0] if isinstance(pred,(tuple,list)) else pred)[0].T;b=v[:,:4];boxes=torch.cat([b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2],-1);iop,iou=box_overlap(boxes,target);scores=v[:,4:]
     ar={k:t.cpu().numpy() for k,t in {'boxes':boxes,'scores':scores,'iop':iop,'iou':iou,'selected':iop>.6,'localized':iou>.45,'class_terms':-torch.log1p(-scores.clamp(max=1-1e-6))}.items()};reuse=False
   file=OUT/(key+'.npz');np.savez_compressed(file,**ar);s=ar['selected'];terms=ar['class_terms'].astype(float);a_terms=terms.sum(1);top=ar['scores'].max(1);vehicle=ar['scores'][:,[2,5,7]].max(1);bins=np.clip(np.digitize(top,BINS,right=False)-1,0,5)
   total=float(a_terms[s].sum());loc=float(ar['iou'][ar['localized']].astype(float).sum()*.01)
   assert abs(total+loc-m['loss'])<2e-4
   mass=[{'range':[float(BINS[k]),float(BINS[k+1])],'anchors':int(np.sum(s&(bins==k))),'class_loss':float(a_terms[s&(bins==k)].sum())} for k in range(6)]
   record={k:row[k] for k in ['group','method','variant','sample_id']};record.update(png=str(p),png_sha256=m['png_sha256'],official_measurement=m,class_loss=total,weighted_localization=loc,selected_count=int(s.sum()),max_all_candidate=float(top[s].max()) if s.any() else 0.,max_vehicle_candidate=float(vehicle[s].max()) if s.any() else 0.,bins=mass,top1_anchor_loss=float(np.sort(a_terms[s])[-1:].sum()),top10_anchor_loss=float(np.sort(a_terms[s])[-10:].sum()),raw_npz=str(file),raw_sha256=sha(file),reused_old_decoded_cache=reuse)
   state['rows'].append(record);arrays[row['method'],row['group'],row['variant']]=ar;metrics[row['method'],row['group'],row['variant']]=record;persist()
  for method in ('actual_ue','proxy'):
   refs=[(k,a) for k,a in arrays.items() if k[0]==method and k[1]=='initial'];assert len(refs)==(2 if method=='actual_ue' else 1)
   reference=next(a for k,a in refs if k[2] in ('initial','initial_repeat')) if method=='actual_ue' else refs[0][1]
   # Explicit first-initial binning; the two-reference mass is averaged within those fixed bins.
   if method=='actual_ue':reference=arrays['actual_ue','initial','initial']
   frozen_bins=np.clip(np.digitize(reference['scores'].max(1),BINS,right=False)-1,0,5)
   base=sum(a['class_terms'].astype(float)*a['selected'][:,None] for k,a in refs)/len(refs);base_loc=sum(float(a['iou'][a['localized']].astype(float).sum()*.01) for k,a in refs)/len(refs)
   base_maxall=sum(float(a['scores'][a['selected']].max()) for k,a in refs)/len(refs);base_maxveh=sum(float(a['scores'][a['selected']][:,[2,5,7]].max()) for k,a in refs)/len(refs)
   for key,a in arrays.items():
    if key[0]!=method or key[1]=='initial':continue
    delta=a['class_terms'].astype(float)*a['selected'][:,None]-base;row={'sample_id':sid,'method':method,'group':key[1],'variant':key[2],'class_loss_delta':float(delta.sum()),'localization_delta':float(a['iou'][a['localized']].astype(float).sum()*.01)-base_loc,'initial_max_all':base_maxall,'max_all_delta':float(a['scores'][a['selected']].max())-base_maxall,'initial_max_vehicle':base_maxveh,'max_vehicle_delta':float(a['scores'][a['selected']][:,[2,5,7]].max())-base_maxveh,'delta_by_initial_confidence_bin':[float(delta[frozen_bins==k].sum()) for k in range(6)],'initial_weak_lt025_delta':float(delta[frozen_bins<3].sum()),'initial_strong_ge025_delta':float(delta[frozen_bins>=3].sum())};assert abs(sum(row['delta_by_initial_confidence_bin'])-row['class_loss_delta'])<1e-9;state['changes'].append(row)
  persist();print('completed allocation',sid,flush=True)
 assert len(state['rows'])==42
 state.update(status='completed_cached_loss_allocation',cached_reuses=sum(x['reused_old_decoded_cache'] for x in state['rows']),fresh_cpu_forward_count=sum(not x['reused_old_decoded_cache'] for x in state['rows']));persist()
if __name__=='__main__':
 try:main()
 except BaseException:state.update(status='failed_stopped',error=traceback.format_exc());persist();raise
