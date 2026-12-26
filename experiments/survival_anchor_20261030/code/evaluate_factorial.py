"""Same official loss/NMS with additional raw strongest-candidate diagnostics."""
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';sys.path[:0]=[str(R/'code'),str(OLD/'code')]
import numpy as np
from PIL import Image
import torch
import evaluate_native as legacy
from feedback_common import CAMERAS,sha,load,save
from attack_losses import mask_target_box,letterbox_target,all_class_iop_loss,box_overlap,region_detections
from attack_lit_gray_texture import letterbox_tensor
from check_attack_baseline import match_detections
class Evaluator(legacy.Evaluator):
 @torch.inference_mode()
 def measure(self,p,sid):
  assert sid in CAMERAS,'Final6 forbidden in this stage'
  maskpath=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
  with Image.open(maskpath) as im:mask=torch.from_numpy(np.array(im.convert('L'),copy=True))[None].float()/255
  bbox=mask_target_box(mask);target=letterbox_target(bbox,(1080,1920),640)
  with Image.open(p) as im:a=np.array(im.convert('RGB'),copy=True)
  assert a.shape==(1080,1920,3)
  x=torch.from_numpy(a).permute(2,0,1)[None].float()/255;raw=self.detector(letterbox_tensor(x,640));cls,loc,_,count,nloc=all_class_iop_loss(raw,target,80,.6,.45)
  v=(raw[0] if isinstance(raw,(tuple,list)) else raw)[0].T;xywh=v[:,:4];boxes=torch.cat([xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2],-1);iop,iou=box_overlap(boxes,target);selected=iop>.6;scores=v[:,4:]
  def strongest(classes):
   indices=torch.where(selected)[0]
   if not len(indices):return {'confidence':0.,'candidate':None,'class_id':None,'xyxy':None}
   values=scores[indices][:,classes];flat=int(values.argmax());row,col=divmod(flat,len(classes));index=int(indices[row]);c=classes[col]
   return {'confidence':float(scores[index,c]),'candidate':index,'class_id':int(c),'xyxy':boxes[index].tolist(),'iop':float(iop[index]),'iou':float(iou[index])}
  allbest=strongest(list(range(80)));vehicle=strongest([2,5,7])
  d=self.nms.predict(source=Image.fromarray(a),imgsz=640,rect=False,conf=.25,iou=.45,device='cpu',verbose=False)[0];b=d.boxes
  detections=[{'xyxy':xy,'confidence':float(c),'class_name':d.names[int(k)]} for xy,c,k in zip(b.xyxy.tolist(),b.conf.tolist(),b.cls.tolist())]
  return {'png':str(p),'png_sha256':sha(p),'loss':float(cls+.01*loc),'class_loss':float(cls),'localization':float(loc),'weighted_localization':float(.01*loc),'matched':match_detections(detections,bbox.tolist(),.5),'region':region_detections(detections,bbox.tolist(),.6),'iop_candidates':count,'localized_candidates':nloc,'target_box':bbox.tolist(),'mask_sha256':sha(maskpath),'max_all_candidate':allbest['confidence'],'max_vehicle_candidate':vehicle['confidence'],'strongest_all':allbest,'strongest_vehicle':vehicle,'strongest_scope':'All current IoP>.6 decoded candidates; no frozen training-set restriction'}
def evaluate(folder):
 legacy.Evaluator=Evaluator;folder=Path(folder);report=legacy.evaluate(folder)
 report['metric_extension_source_sha256']=sha(__file__)
 if 'calibration' in report:
  for c in report['calibration']:
   rows=[x for x in report['rows'] if x['sample_id']==c['sample_id']];assert len(rows)==2
   for key,letter in [('max_all_candidate','S'),('max_vehicle_candidate','V')]:
    vals=[x[key] for x in rows];c[letter]=sum(vals)/2;c['R'+letter]=abs(vals[0]-vals[1]);c['e'+letter]=max(.01,3*c['R'+letter])
   c['eL']=c['e']
  report['GS']=max(.03,float(np.mean([x['eS'] for x in report['calibration']])));report['GV']=max(.03,float(np.mean([x['eV'] for x in report['calibration']])))
 save(folder/'official_evaluation.json',report);return report
if __name__=='__main__':
 r=evaluate(sys.argv[1]);print({'status':r['status'],'rows':len(r['rows']),'GS':r.get('GS'),'GV':r.get('GV')})
