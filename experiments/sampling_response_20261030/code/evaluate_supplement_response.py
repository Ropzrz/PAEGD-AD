"""Same-CPU detector and fixed-mask response evaluation for the future frozen F plan.

Input contract: predictions.json status=completed_frozen_finite_proxy_predictions;
rows contain sample_id, variant(anchor/descent/ascent), method(baseline_mip0/corrected),
scene_png/scene_sha256, input_png/input_sha256, editable_mask/editable_mask_sha256,
texture_png_sha256. This module never selects a method or opens final six views.
"""
import os,sys,json,argparse
from pathlib import Path
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
from supplement_response_metrics import compare_delta,direction_gate,independent_gate

CAMERAS={'0007':('middle','development'),'3365':('near','independent'),'2128':('middle','independent'),'1636':('far','independent')}
VARIANTS=['anchor','descent','ascent','anchor_repeat'];METHODS=['baseline_mip0','corrected']
def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)
def read(path):
    with Image.open(path) as im:a=np.array(im.convert('RGB'),dtype=np.float32)/255
    assert a.shape==(1080,1920,3),path
    return a

def evaluate(folder,predictions):
    # No GPU allocation even if a calling shell has CUDA devices visible.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from scipy.ndimage import minimum_filter,uniform_filter
    from ultralytics import YOLO,__version__
    from dataset import TACODataset
    from attack_lit_gray_texture import letterbox_tensor
    from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target,region_detections
    from check_attack_baseline import match_detections
    plan=load(folder/'plan.json');native=load(folder/'status.json');proxy=load(predictions)
    assert native['status']=='completed_awaiting_quality_and_memory_review'
    assert native['plan_sha256']==sha(folder/'plan.json')
    assert len(plan['jobs'])==len(native['results'])==16
    assert {(j['sample_id'],j['variant']) for j in plan['jobs']}=={(sid,v) for sid in CAMERAS for v in VARIANTS}
    assert len({j['label'] for j in plan['jobs']})==16
    assert all(sha(f)==h for f,h in plan['bound_dependencies'].items())
    assert all(sha(f)==h for f,h in plan['protected_asset_sha256'].items())
    assert proxy['status']=='completed_frozen_finite_proxy_predictions' and proxy['prn_updates']==0 and proxy['optimizer_steps']==0
    checkpoint=R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt'
    assert sha(checkpoint)==proxy['checkpoint_sha256']=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
    assert all(sha(f)==h for f,h in proxy['bound_dependencies'].items())
    assert len(proxy['rows'])==24 and {(x['sample_id'],x['variant'],x['method']) for x in proxy['rows']}=={(sid,v,m) for sid in CAMERAS for v in VARIANTS[:3] for m in METHODS}
    assert sha(proxy['method_manifest'])==proxy['method_manifest_sha256']
    assert sha(plan['response_protocol_file'])==plan['response_protocol_sha256']==proxy['protocol_sha256']
    weights=R/'yolov8x.pt';assert sha(weights)=='3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8' and __version__=='8.4.183'
    torch.set_num_threads(4)
    detector=YOLO(str(weights)).model.float().cpu().eval();detector.requires_grad_(False);nms=YOLO(str(weights))
    data=TACODataset(R/'MovieRenders',R/'images',ue_units_per_obj_unit=100.)
    out=folder/'finite_response_evaluation';out.mkdir(exist_ok=False)
    report={'status':'running_same_cpu_finite_response_evaluation','source_sha256':sha(__file__),'metrics_source_sha256':sha(Path(__file__).with_name('supplement_response_metrics.py')),
        'plan_sha256':sha(folder/'plan.json'),'predictions_sha256':sha(predictions),'checkpoint_sha256':sha(checkpoint),'detector_sha256':sha(weights),
        'protocol_sha256':plan['response_protocol_sha256'],'method_manifest_sha256':proxy['method_manifest_sha256'],
        'rows':[],'response_rows':[],'camera_gates':[],'attack_expansion_gate_accepted':False,'final6_images_read':0,
        'limits':'One same-PNG repeat difference per camera is an observed fluctuation, not a variance/confidence estimate. Raw input is unlit; use pre/post attribution with that limitation. Image metrics do not replace actual visual, pose, codec and provenance review.'}
    def persist():save(out/'review.json',report)
    @torch.no_grad()
    def measure(path,s):
        with Image.open(path) as im:image=im.convert('RGB');a=np.array(image,copy=True)
        x=torch.from_numpy(a).permute(2,0,1)[None].float()/255
        bbox=mask_target_box(s['mask']);target=letterbox_target(bbox,(1080,1920),640)
        cls,iou,_,count,_=all_class_iop_loss(detector(letterbox_tensor(x,640)),target,80,.6,.45)
        d=nms.predict(source=image,imgsz=640,rect=False,conf=.25,iou=.45,device='cpu',verbose=False)[0];b=d.boxes
        detections=[{'xyxy':xy,'confidence':float(c),'class_name':d.names[int(k)]} for xy,c,k in zip(b.xyxy.tolist(),b.conf.tolist(),b.cls.tolist())]
        return {'png':str(path),'png_sha256':sha(path),'loss':float(cls+.01*iou),'matched':match_detections(detections,bbox.tolist(),.5),'region':region_detections(detections,bbox.tolist(),.6),'iop_candidates':int(count)}
    def bands(x):
        l5=uniform_filter(x,size=(5,5,1),mode='mirror');l31=uniform_filter(x,size=(31,31,1),mode='mirror')
        return {'raw':x,'coarse_color':l31,'structure':l5-l31,'fine_texture':x-l5}
    persist()
    for sid,(group,role) in CAMERAS.items():
        s=data[int(sid)];assert s['sample_id']==sid
        actual={};scores={};pn={};ps={};masks=[];texturehash={}
        for variant in VARIANTS:
            job=next(j for j in plan['jobs'] if j['sample_id']==sid and j['variant']==variant);label=job['label']
            row=native['results'][label];result=load(folder/(label+'_editor_result.json'));binding=load(folder/(label+'_texture_binding.json'))
            assert result['status']=='completed' and result['native_success'] and not result['errors'] and result['plan_sha256']==sha(folder/'plan.json') and result['profile_sha256']==plan['profile_sha256']
            assert sha(row['png'])==row['sha256'] and binding['png_sha256']==job['texture_replay']['png_sha256']==sha(job['texture_replay']['png'])
            assert binding['srgb'] and binding['address']=='repeat' and not binding['assets_saved'] and {x['slot'] for x in binding['bindings']}=={0,3}
            texturehash[variant]=binding['png_sha256'];actual[variant]=read(row['png']);scores[variant]=measure(row['png'],s)
            report['rows'].append({'sample_id':sid,'role':role,'variant':variant,'method':'actual_ue','measurement':scores[variant]});persist()
        assert texturehash['anchor']==texturehash['anchor_repeat']
        for method in METHODS:
            for variant in VARIANTS[:3]:
                row=next(x for x in proxy['rows'] if x['sample_id']==sid and x['variant']==variant and x['method']==method)
                assert row['texture_png_sha256']==texturehash[variant]
                for p,k in [('scene_png','scene_sha256'),('input_png','input_sha256'),('editable_mask','editable_mask_sha256')]:assert sha(row[p])==row[k]
                mask=np.load(row['editable_mask']).astype(bool);assert mask.shape==(1080,1920);masks.append(mask)
                pn[method,variant]={'frozen_prn':read(row['scene_png']),'raw_input':read(row['input_png'])}
                ps[method,variant]=measure(row['scene_png'],s)
                report['rows'].append({'sample_id':sid,'role':role,'variant':variant,'method':method,'measurement':ps[method,variant]});persist()
        assert all(np.array_equal(masks[0],x) for x in masks[1:]),'Sampling correction must preserve geometry/editable visibility mask'
        interior=minimum_filter(masks[0].astype(np.uint8),size=31,mode='constant',cval=0).astype(bool);assert interior.any()
        maskfile=out/(sid+'_interior15.npy');np.save(maskfile,interior.astype(np.uint8))
        repeat=actual['anchor_repeat']-actual['anchor'];repeat_rms=float(np.sqrt(np.mean(repeat[interior].astype(np.float64)**2)))
        repeat_loss=scores['anchor_repeat']['loss']-scores['anchor']['loss'];main={}
        for variant in ['descent','ascent']:
            ue=bands(actual[variant]-actual['anchor'])
            for method in METHODS:
                for stage in ['raw_input','frozen_prn']:
                    delta=bands(pn[method,variant][stage]-pn[method,'anchor'][stage])
                    for band in ue:
                        value=compare_delta(ue[band],delta[band],interior)
                        report['response_rows'].append({'sample_id':sid,'role':role,'distance_group':group,'direction':variant,'method':method,'stage':stage,'band':band,'interior_mask_sha256':sha(maskfile),**value})
                        if stage=='frozen_prn' and band=='raw':main[method,variant]=value
            gate=direction_gate(corrected=main['corrected',variant],baseline=main['baseline_mip0',variant],distance_group=group,repeat_rms=repeat_rms,
                actual_loss_delta=scores[variant]['loss']-scores['anchor']['loss'],proxy_loss_delta=ps['corrected',variant]['loss']-ps['corrected','anchor']['loss'],repeat_loss_delta=repeat_loss,direction=variant)
            report['camera_gates'].append({'sample_id':sid,'role':role,**gate});persist()
        print('measured',sid,flush=True)
    assert len(report['rows'])==40 and len(report['response_rows'])==128 and len(report['camera_gates'])==8
    numeric=independent_gate([x for x in report['camera_gates'] if x['role']=='independent'])
    report.update(numeric,status='completed_finite_response_measurements_pending_actual_visual_and_provenance',prn_updates=0,optimizer_steps=0)
    assert sha(checkpoint)==proxy['checkpoint_sha256'] and all(sha(f)==h for f,h in proxy['bound_dependencies'].items())
    persist()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plan-dir',type=Path,required=True);parser.add_argument('--predictions',type=Path,required=True);args=parser.parse_args()
    evaluate(args.plan_dir.resolve(),args.predictions.resolve())
