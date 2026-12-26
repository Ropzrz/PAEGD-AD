"""Unchanged formal CPUFP32 detector contract, with new-stage test access gate."""
from pathlib import Path
import hashlib,json,sys
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103'
sys.path.insert(0,str(R/'code'))
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO,__version__
from attack_losses import mask_target_box,letterbox_target,all_class_iop_loss,box_overlap,region_detections
from attack_lit_gray_texture import letterbox_tensor
from check_attack_baseline import match_detections
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())

def allow_view(sid):
    design=load(B/'design_freeze.json')
    assert sid in design['optimization_ids']+design['development_ids']+design['final_pool_ids']
    if sid in design['final_pool_ids']:
        selection=load(B/'selected_texture_freeze.json');gate=load(B/'final_technical_QA_freeze.json')
        assert selection['updates_completed']==64 and selection['method_frozen'] and sha(selection['png'])==selection['png_sha256']
        assert gate['actual_visual_review_complete'] and sid in gate['valid_ids']
        assert sha(B/'final_technical_QA_freeze.json')==selection['technical_QA_freeze_sha256']

class Evaluator:
    def __init__(self):
        assert __version__=='8.4.183';torch.set_num_threads(4)
        self.detector=YOLO(str(R/'yolov8x.pt')).model.float().cpu().eval();self.detector.requires_grad_(False);self.nms=YOLO(str(R/'yolov8x.pt'))
    @torch.inference_mode()
    def measure(self,p,sid):
        allow_view(sid)
        maskpath=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
        with Image.open(maskpath) as im:mask=torch.from_numpy(np.array(im.convert('L'),copy=True))[None].float()/255
        bbox=mask_target_box(mask);target=letterbox_target(bbox,(1080,1920),640)
        with Image.open(p) as im:a=np.array(im.convert('RGB'),copy=True)
        assert a.shape==(1080,1920,3);x=torch.from_numpy(a).permute(2,0,1)[None].float()/255
        raw=self.detector(letterbox_tensor(x,640));cls,loc,_,count,nloc=all_class_iop_loss(raw,target,80,.6,.45)
        v=(raw[0] if isinstance(raw,(tuple,list)) else raw)[0].T;wh=v[:,:4];boxes=torch.cat([wh[:,:2]-wh[:,2:]/2,wh[:,:2]+wh[:,2:]/2],-1)
        iop,iou=box_overlap(boxes,target);scores=v[:,4:];indices=torch.where(iop>.6)[0]
        def best(classes):
            if not len(indices):return {'confidence':0.,'candidate':None,'class_id':None,'xyxy':None}
            values=scores[indices][:,classes];row,col=divmod(int(values.argmax()),len(classes));ix=int(indices[row]);cl=classes[col]
            return {'confidence':float(scores[ix,cl]),'candidate':ix,'class_id':int(cl),'xyxy':boxes[ix].tolist(),'iop':float(iop[ix]),'iou':float(iou[ix])}
        allbest=best(list(range(80)));vehicle=best([2,5,7])
        d=self.nms.predict(source=Image.fromarray(a),imgsz=640,rect=False,conf=.25,iou=.45,device='cpu',verbose=False)[0]
        q=d.boxes;dets=[{'xyxy':xy,'confidence':float(c),'class_name':d.names[int(k)]} for xy,c,k in zip(q.xyxy.tolist(),q.conf.tolist(),q.cls.tolist())]
        return {'sample_id':sid,'png':str(p),'png_sha256':sha(p),'loss':float(cls+.01*loc),'class_loss':float(cls),'localization':float(loc),
                'matched':match_detections(dets,bbox.tolist(),.5),'region':region_detections(dets,bbox.tolist(),.6),'detections':dets,
                'iop_candidates':count,'localized_candidates':nloc,'target_box':bbox.tolist(),'mask_sha256':sha(maskpath),
                'max_all_candidate':allbest['confidence'],'max_vehicle_candidate':vehicle['confidence'],'strongest_all':allbest,'strongest_vehicle':vehicle,
                'configuration':{'conf':.25,'nms_iou':.45,'region_iop':.6,'vehicle_iou':.5,'imgsz':640,'rect':False,'device':'cpu','precision':'FP32'}}
