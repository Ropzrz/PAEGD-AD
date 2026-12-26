"""Bounded CPU detector decomposition on existing PNGs; no UE or PRN execution."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,hashlib,traceback
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');sys.path.insert(0,str(R/'code'))
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO,__version__
from attack_lit_gray_texture import letterbox_tensor
from attack_losses import all_class_iop_loss,box_overlap,mask_target_box,letterbox_target,region_detections
from check_attack_baseline import match_detections

CAMERAS=('0007','3365','2128','1636')
OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=False)
MAP=json.loads((R/'archive/cleanup_20261030/plan.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def resolve(old):
 p=Path(old)
 if p.exists():return p
 rel=str(p.relative_to(R))
 for row in sorted(MAP['directory_moves'],key=lambda x:len(x['old']),reverse=True):
  if rel.startswith(row['old']+'/'):
   p=R/(row['new']+rel[len(row['old']):]);assert p.is_file(),p;return p
 raise FileNotFoundError(old)
def save(name,obj):
 p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def read(p):
 with Image.open(p) as im:a=np.array(im.convert('RGB'),copy=True)
 assert a.shape==(1080,1920,3)
 return a
report={'status':'starting','created_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'source_sha256':sha(__file__),'rows':[],'decompositions':[],'counterfactuals':[],'ue_renders':0,'prn_updates':0,'final6_images_read':0}
def persist():save('status.json',report)

def main():
 torch.set_num_threads(4)
 assert __version__=='8.4.183'
 weights=R/'yolov8x.pt';assert sha(weights)=='3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8'
 detector=YOLO(str(weights)).model.float().cpu().eval();detector.requires_grad_(False);nms=YOLO(str(weights))
 native=R/'experiments/sampling_response_20261030/evidence/supplement_stage2/20261030_051454_UTC/native'
 source=native/'finite_response_evaluation/review.json';old=json.loads(source.read_text())
 seal=native/'supplement_response_final_review.json'
 assert sha(seal)=='22fc959d8d92d8fc3727ee6a67a3787dfa792065af05f229aa096e52b4f9d831'
 assert len(old['rows'])==40
 report.update(status='running_original_png_decomposition',detector_sha256=sha(weights),old_review_sha256=sha(source),old_seal_sha256=sha(seal),source_bindings={str(p):sha(p) for p in [Path(__file__),Path(__file__).parents[1]/'docs/CACHED_LOSS_DIAGNOSTIC_PROTOCOL.md',R/'code/attack_losses.py',R/'code/attack_lit_gray_texture.py',R/'code/check_attack_baseline.py']});persist()
 rawdir=OUT/'candidate_arrays';rawdir.mkdir();cfdir=OUT/'counterfactual_png';cfdir.mkdir()
 @torch.inference_mode()
 def measure(a,target,bbox,key):
  x=torch.from_numpy(a.copy()).permute(2,0,1)[None].float()/255
  pred=detector(letterbox_tensor(x,640));cls,loc,_,count,nloc=all_class_iop_loss(pred,target,80,.6,.45)
  pred=pred[0] if isinstance(pred,(tuple,list)) else pred
  v=pred[0].T;xywh=v[:,:4];boxes=torch.cat([xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2],-1)
  iop,iou=box_overlap(boxes,target);scores=v[:,4:];terms=-torch.log1p(-scores.clamp(max=1-1e-6))
  ar={k:t.cpu().numpy() for k,t in {'boxes':boxes,'scores':scores,'class_terms':terms,'iop':iop,'iou':iou,'selected':iop>.6,'localized':iou>.45}.items()}
  p=rawdir/(key+'.npz');np.savez_compressed(p,**ar)
  d=nms.predict(source=Image.fromarray(a),imgsz=640,rect=False,conf=.25,iou=.45,device='cpu',verbose=False)[0];b=d.boxes
  detections=[{'xyxy':xy,'confidence':float(c),'class_name':d.names[int(k)]} for xy,c,k in zip(b.xyxy.tolist(),b.conf.tolist(),b.cls.tolist())]
  record={'key':key,'loss':float(cls+.01*loc),'class_loss':float(cls),'localization':float(loc),'weighted_localization':float(.01*loc),'iop_candidates':count,'localized_candidates':nloc,'near_iop_boundary_01':int((abs(iop-.6)<.01).sum()),'near_iou_boundary_01':int((abs(iou-.45)<.01).sum()),'matched':match_detections(detections,bbox.tolist(),.5),'region':region_detections(detections,bbox.tolist(),.6),'raw_npz':str(p),'raw_sha256':sha(p)}
  return ar,record
 def decompose(a,b):
  out={}
  for name,mask,values,scale in [('class','selected','class_terms',1.),('localization','localized','iou',.01)]:
   m0,m1=a[mask],b[mask];shared=m0&m1;enter=(~m0)&m1;exit=m0&(~m1)
   t0,t1=a[values].astype(np.float64),b[values].astype(np.float64)
   common=(t1[shared]-t0[shared]).sum(axis=0)*scale;added=t1[enter].sum(axis=0)*scale;removed=-t0[exit].sum(axis=0)*scale
   total=t1[m1].sum()*scale-t0[m0].sum()*scale
   assert abs(float(common.sum()+added.sum()+removed.sum())-total)<1e-8
   fixed=(t1[m0]-t0[m0]).sum()*scale
   out[name]={'delta':float(total),'shared_score_or_geometry':float(common.sum()),'entered':float(added.sum()),'exited':float(removed.sum()),'shared_count':int(shared.sum()),'entered_count':int(enter.sum()),'exited_count':int(exit.sum()),'anchor_fixed_candidates_delta':float(fixed)}
   if name=='class':
    out[name]['per_class']=[{'id':i,'name':detector.names[i],'shared':float(common[i]),'entered':float(added[i]),'exited':float(removed[i]),'total':float(common[i]+added[i]+removed[i])} for i in range(80)]
  out['total_delta']=out['class']['delta']+out['localization']['delta'];out['fixed_anchor_candidates_total_delta']=out['class']['anchor_fixed_candidates_delta']+out['localization']['anchor_fixed_candidates_delta']
  return out
 for sid in CAMERAS:
  # Read this camera's mask only; avoid dataset-wide metadata/image loading.
  maskpath=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
  with Image.open(maskpath) as im:mask=torch.from_numpy(np.array(im.convert('L'),copy=True))[None].float()/255
  bbox=mask_target_box(mask);target=letterbox_target(bbox,(1080,1920),640)
  arrays={};images={};measurements={}
  selected=[x for x in old['rows'] if x['sample_id']==sid]
  assert len(selected)==10
  for row in selected:
   method,variant=row['method'],row['variant'];e=row['measurement'];p=resolve(e['png']);assert sha(p)==e['png_sha256']
   a=read(p);key=sid+'_'+method+'_'+variant;ar,m=measure(a,target,bbox,key)
   assert abs(m['loss']-e['loss'])<2e-4,(key,m['loss'],e['loss'])
   assert m['iop_candidates']==e['iop_candidates'],key
   m.update(sample_id=sid,method=method,variant=variant,source_png=str(p),source_png_sha256=sha(p),cached_loss=e['loss'],replication_abs_error=abs(m['loss']-e['loss']))
   arrays[method,variant]=ar;images[method,variant]=a;measurements[method,variant]=m;report['rows'].append(m);persist()
  for (method,variant),ar in arrays.items():
   if variant=='anchor':continue
   d=decompose(arrays[method,'anchor'],ar);d.update(sample_id=sid,method=method,variant=variant)
   assert abs(d['total_delta']-(measurements[method,variant]['loss']-measurements[method,'anchor']['loss']))<2e-4
   report['decompositions'].append(d)
  u=images['actual_ue','anchor'].astype(np.int16);p=images['corrected','anchor'].astype(np.int16)
  for variant in ('descent','ascent'):
   du=images['actual_ue',variant].astype(np.int16)-u;dp=images['corrected',variant].astype(np.int16)-p
   for mode,base,delta,base_method in [('ue_base_proxy_delta',u,dp,'actual_ue'),('proxy_base_ue_delta',p,du,'corrected')]:
    raw=base+delta;a=raw.clip(0,255).astype(np.uint8);key=sid+'_'+variant+'_'+mode;file=cfdir/(key+'.png');Image.fromarray(a).save(file)
    ar,m=measure(a,target,bbox,key);m.update(sample_id=sid,variant=variant,mode=mode,diagnostic_only=True,png=str(file),png_sha256=sha(file),clipped_component_fraction=float(np.mean((raw<0)|(raw>255))),delta_from_base=m['loss']-measurements[base_method,'anchor']['loss'],decomposition=decompose(arrays[base_method,'anchor'],ar))
    report['counterfactuals'].append(m);persist()
  print('completed camera',sid,flush=True)
 assert len(report['rows'])==40 and len(report['counterfactuals'])==16 and len(report['decompositions'])==28
 report.update(status='completed_cached_loss_diagnostic',completed_utc=datetime.now(timezone.utc).isoformat(),max_replication_abs_error=max(x['replication_abs_error'] for x in report['rows']));persist()
 lines=['# 缓存损失分解结果','', '全部原图及固定反事实已完成同CPU检测。反事实只用于诊断。旧失败结论不变。','', '|相机|方向|UE变化|修正代理变化|UE基底+代理变化|代理基底+UE变化|','|---|---|---:|---:|---:|---:|']
 for sid in CAMERAS:
  for v in ('descent','ascent'):
   def delta(method):return next(x['total_delta'] for x in report['decompositions'] if x['sample_id']==sid and x['variant']==v and x['method']==method)
   cf={x['mode']:x['delta_from_base'] for x in report['counterfactuals'] if x['sample_id']==sid and x['variant']==v}
   lines.append(f"|{sid}|{v}|{delta('actual_ue'):.6f}|{delta('corrected'):.6f}|{cf['ue_base_proxy_delta']:.6f}|{cf['proxy_base_ue_delta']:.6f}|")
 lines+=['','分类、定位及候选进入退出的完整拆分见status.json；每候选80类概率与盒保存在candidate_arrays。下一步应基于真实UE接受／拒绝，不能以代理下降替代真实收益。反事实饱和与检测器非线性仍可能影响归因，不能由此唯一归因于PRN。']
 (OUT/'RESULT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 try:main()
 except BaseException:
  report.update(status='failed_stopped',error=traceback.format_exc());persist();raise
