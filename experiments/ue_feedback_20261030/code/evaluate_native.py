"""Official CPU scoring of already captured, hash-bound development PNGs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import sys,json,hashlib
R=Path('/data/zhurunze/TACO_Reproduction');sys.path.insert(0,str(R/'code'))
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO,__version__
from attack_losses import mask_target_box,letterbox_target,all_class_iop_loss,region_detections
from attack_lit_gray_texture import letterbox_tensor
from check_attack_baseline import match_detections
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
class Evaluator:
 def __init__(self):
  torch.set_num_threads(4);assert __version__=='8.4.183'
  self.weights=R/'yolov8x.pt';assert sha(self.weights)=='3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8'
  self.detector=YOLO(str(self.weights)).model.float().cpu().eval();self.detector.requires_grad_(False);self.nms=YOLO(str(self.weights))
 @torch.inference_mode()
 def measure(self,p,sid):
  assert sid in ('3365','2128','1636'),'Development evaluator forbids final6'
  maskpath=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
  with Image.open(maskpath) as im:mask=torch.from_numpy(np.array(im.convert('L'),copy=True))[None].float()/255
  bbox=mask_target_box(mask);target=letterbox_target(bbox,(1080,1920),640)
  with Image.open(p) as im:im=im.convert('RGB');a=np.array(im,copy=True)
  assert a.shape==(1080,1920,3)
  x=torch.from_numpy(a).permute(2,0,1)[None].float()/255
  cls,loc,_,count,nloc=all_class_iop_loss(self.detector(letterbox_tensor(x,640)),target,80,.6,.45)
  d=self.nms.predict(source=Image.fromarray(a),imgsz=640,rect=False,conf=.25,iou=.45,device='cpu',verbose=False)[0];b=d.boxes
  detections=[{'xyxy':xy,'confidence':float(c),'class_name':d.names[int(k)]} for xy,c,k in zip(b.xyxy.tolist(),b.conf.tolist(),b.cls.tolist())]
  return {'png':str(p),'png_sha256':sha(p),'loss':float(cls+.01*loc),'class_loss':float(cls),'localization':float(loc),'weighted_localization':float(.01*loc),'matched':match_detections(detections,bbox.tolist(),.5),'region':region_detections(detections,bbox.tolist(),.6),'iop_candidates':count,'localized_candidates':nloc,'target_box':bbox.tolist(),'mask_sha256':sha(maskpath)}
def evaluate(folder):
 folder=Path(folder);out=folder/'official_evaluation.json';assert not out.exists(),'No silent reevaluation/overwrite'
 plan=json.loads((folder/'plan.json').read_text());state=json.loads((folder/'status.json').read_text())
 assert state['status']=='completed_awaiting_quality_and_memory_review' and state['plan_sha256']==sha(folder/'plan.json')
 assert len(state['results'])==len(plan['jobs'])
 evaluator=Evaluator();rows=[]
 for j in plan['jobs']:
  sid=j['sample_id'];label=j['label'];result=state['results'][label];p=Path(result['png']);assert sha(p)==result['sha256']
  native=json.loads((folder/(label+'_editor_result.json')).read_text());binding=json.loads((folder/(label+'_texture_binding.json')).read_text())
  assert native['status']=='completed' and native['native_success'] and not native['errors'] and native['plan_sha256']==state['plan_sha256'] and native['profile_sha256']==plan['profile_sha256']
  assert binding['png_sha256']==j['texture_replay']['png_sha256']==sha(j['texture_replay']['png'])
  assert binding['srgb'] and binding['address']=='repeat' and not binding['assets_saved'] and {x['slot'] for x in binding['bindings']}=={0,3}
  row=evaluator.measure(p,sid);row.update(sample_id=sid,variant=j['variant'],label=label,texture_sha256=binding['png_sha256']);rows.append(row)
 report={'status':'completed_official_cpu_development_evaluation','rows':rows,'source_sha256':sha(__file__),'detector_sha256':sha(evaluator.weights),'plan_sha256':sha(folder/'plan.json'),'profile_sha256':plan['profile_sha256'],'ue_renders_used':len(rows),'prn_updates':0,'final6_images_read':0,'manual_visual_review_required':True}
 if {x['variant'] for x in rows}=={'initial','initial_repeat'}:
  assert len(rows)==6
  calibration=[]
  for sid in ('3365','2128','1636'):
   a=next(x for x in rows if x['sample_id']==sid and x['variant']=='initial');b=next(x for x in rows if x['sample_id']==sid and x['variant']=='initial_repeat');r=abs(a['loss']-b['loss'])
   calibration.append({'sample_id':sid,'B':(a['loss']+b['loss'])/2,'R':r,'e':max(.10,3*r),'initial_both_vehicle_detected':a['matched']['vehicle']>0 and b['matched']['vehicle']>0,'initial_both_region_nonempty':a['region']['count']>0 and b['region']['count']>0,'initial_any_vehicle_detected':a['matched']['vehicle']>0 or b['matched']['vehicle']>0,'initial_any_region_nonempty':a['region']['count']>0 or b['region']['count']>0})
  report['calibration']=calibration;report['E']=max(.10,float(np.mean([x['e'] for x in calibration])))
 dump(out,report);return report
if __name__=='__main__':print(json.dumps(evaluate(sys.argv[1]),indent=2))
