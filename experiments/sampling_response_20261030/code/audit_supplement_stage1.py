"""Same-CPU loss corroboration and same-PNG/quantization audit, development0007 only."""
import os,sys,json
from pathlib import Path
import numpy as np
from PIL import Image
os.environ['CUDA_VISIBLE_DEVICES']=''
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def main():
    import torch
    from ultralytics import YOLO,__version__
    from dataset import TACODataset
    from attack_lit_gray_texture import letterbox_tensor
    from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target
    f=Path((R/'sampling_supplement_stage1_latest.txt').read_text().strip());p=load(f/'predictions.json');g=load(f/'generation_status.json');state=load(f/'codec_proxy_status.json')
    assert state['status'] in ['completed_stage1_ready_for_contract_review_not_native','rejected_stage1_stop_no_independent_or_native_or_attack']
    assert p['status']=='completed_frozen_finite_proxy_predictions' and len(p['rows'])==6 and len(p['codec_records'])==3
    assert {x['sample_id'] for x in p['rows']}=={'0007'} and len(g['rows'])==1 and g['new_gradients_computed']==0 and g['dose_candidates']==1
    assert all(sha(k)==h for k,h in p['bound_dependencies'].items())
    old=S/'finite_response/20261030_044848_UTC';assert sha(old/'finite_rejection_audit_v2.json')=='27ec34d50b5ba64e3e9898e88ef2d0c5fd3c91550da20da6e87632ef72c5b856'
    assert sha(old/'predictions.json')=='35d936cdf15cfa91a7f59990a7de28d9afd46851a2f68f031a2fd8e9b4a9a2c5'
    weights=R/'yolov8x.pt';assert sha(weights)=='3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8' and __version__=='8.4.183'
    torch.set_num_threads(4);detector=YOLO(str(weights)).model.float().cpu().eval();detector.requires_grad_(False)
    data=TACODataset(R/'MovieRenders',R/'images',ue_units_per_obj_unit=100.);s=data[7];assert s['sample_id']=='0007'
    target=letterbox_target(mask_target_box(s['mask']),(1080,1920),640)
    expected={'anchor':g['anchor_sha256'],**{k:v['png_sha256'] for k,v in g['rows'][0]['textures'].items()}}
    rows=[];losses={};gpu_losses={}
    for method in ['baseline_mip0','corrected']:
        for variant in ['anchor','descent','ascent']:
            row=next(x for x in p['rows'] if x['method']==method and x['variant']==variant)
            assert row['texture_png_sha256']==expected[variant]
            for path,h in [('scene_png','scene_sha256'),('input_png','input_sha256'),('editable_mask','editable_mask_sha256')]:assert sha(row[path])==row[h]
            with Image.open(row['scene_png']) as im:
                assert im.mode=='RGB' and im.size==(1920,1080)
                a=np.array(im,copy=True);assert a.dtype==np.uint8
            x=torch.from_numpy(a).permute(2,0,1)[None].float()/255
            with torch.no_grad():cls,iou,_,_,_=all_class_iop_loss(detector(letterbox_tensor(x,640)),target,80,.6,.45);value=float(cls+.01*iou)
            losses[method,variant]=value;gpu_losses[method,variant]=row['quantized_scene_gpu_loss']
            rows.append({'method':method,'variant':variant,'texture_png_sha256':expected[variant],'scene_png':row['scene_png'],'scene_sha256':row['scene_sha256'],'cpu_loss':value,'gpu_loss':row['quantized_scene_gpu_loss'],'cpu_minus_gpu':value-row['quantized_scene_gpu_loss']})
    changes={m:{v:losses[m,v]-losses[m,'anchor'] for v in ['descent','ascent']} for m in ['baseline_mip0','corrected']}
    cpu_pass=changes['corrected']['descent']<-.1 and changes['corrected']['ascent']>.1
    approved=bool(p['all_proxy_finite_directions_passed'] and cpu_pass)
    report={'status':'passed_stage1_and_user_contract_ready_for_conditional_stage2' if approved else 'rejected_stage1_stop_no_independent_or_native_or_attack',
        'source_sha256':sha(__file__),'predictions_sha256':sha(f/'predictions.json'),'generation_sha256':sha(f/'generation_status.json'),'protocol_sha256':sha(S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md'),
        'rows':rows,'loss_changes_same_new_pngs_and_own_anchor':changes,'gpu_finite_sign_pass':p['all_proxy_finite_directions_passed'],'cpu_corroboration_pass':cpu_pass,
        'initial_positive_negative_same_quantization':True,'quantization':'actual RGB uint8 exported scene PNG then /255 for every loss, no old continuous anchor reuse',
        'detector_settings':{'weights_sha256':sha(weights),'version':__version__,'precision':'FP32 eval','cpu_all_six':True,'letterbox':640,'rect':False,'bilinear_align_corners':False,'classes':80,'iop':.6,'iou':.45,'beta':.01},
        'same_new_pngs_for_baseline_and_corrected':True,'cross_dose_improvement_computed':False,'old_rejection_preserved_sha256':sha(old/'finite_rejection_audit_v2.json'),
        'recomputed_gradients':0,'dose_candidates':1,'independent_stage2_responses_read':0,'new_ue_frames':0,'final6_images_read':0,'attack_autostart_permitted':False,
        'decision':'Proceed only under user staged protocol if all prerequisite checks pass; otherwise immediate stop without other doses.'}
    out=f/'stage1_contract_review.json';assert not out.exists();out.write_text(json.dumps(report,indent=2));print(json.dumps({'status':report['status'],'changes':changes,'review_sha256':sha(out)},indent=2))
if __name__=='__main__':main()
