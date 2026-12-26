"""CPU corroboration for the fixed independent three; no method selection."""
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
    f=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip());p=load(f/'predictions.json');g=load(f/'generation_status.json');state=load(f/'codec_proxy_status.json')
    stage1=Path((R/'sampling_supplement_stage1_latest.txt').read_text().strip());c1=load(stage1/'stage1_contract_review.json')
    assert c1['status']=='passed_stage1_and_user_contract_ready_for_conditional_stage2'
    assert state['status']=='completed_stage2_proxy_ready_for_merged_contract_not_native' and p['all_proxy_finite_directions_passed']
    assert len(p['rows'])==18 and {x['sample_id'] for x in p['rows']}=={'3365','2128','1636'} and len(p['codec_records'])==7
    assert all(sha(k)==h for k,h in p['bound_dependencies'].items())
    weights=R/'yolov8x.pt';assert sha(weights)=='3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8' and __version__=='8.4.183'
    torch.set_num_threads(4);detector=YOLO(str(weights)).model.float().cpu().eval();detector.requires_grad_(False);data=TACODataset(R/'MovieRenders',R/'images',ue_units_per_obj_unit=100.)
    rows=[];checks=[]
    for r in g['rows']:
        sid=r['sample_id'];s=data[int(sid)];assert s['sample_id']==sid
        target=letterbox_target(mask_target_box(s['mask']),(1080,1920),640);values={}
        expected={'anchor':g['anchor_sha256'],**{k:v['png_sha256'] for k,v in r['textures'].items()}}
        for method in ['baseline_mip0','corrected']:
            for v in ['anchor','descent','ascent']:
                x=next(x for x in p['rows'] if x['sample_id']==sid and x['method']==method and x['variant']==v)
                assert x['texture_png_sha256']==expected[v]
                for path,key in [('scene_png','scene_sha256'),('input_png','input_sha256'),('editable_mask','editable_mask_sha256')]:assert sha(x[path])==x[key]
                with Image.open(x['scene_png']) as im:assert im.mode=='RGB' and im.size==(1920,1080);a=np.array(im,copy=True)
                tensor=torch.from_numpy(a).permute(2,0,1)[None].float()/255
                with torch.no_grad():cls,iou,_,_,_=all_class_iop_loss(detector(letterbox_tensor(tensor,640)),target,80,.6,.45);loss=float(cls+.01*iou)
                values[method,v]=loss;rows.append({'sample_id':sid,'method':method,'variant':v,'texture_sha256':expected[v],'scene_sha256':x['scene_sha256'],'cpu_loss':loss,'gpu_loss':x['quantized_scene_gpu_loss']})
        descent=values['corrected','descent']-values['corrected','anchor'];ascent=values['corrected','ascent']-values['corrected','anchor']
        checks.append({'sample_id':sid,'descent_delta':descent,'ascent_delta':ascent,'passed':descent<-.1 and ascent>.1})
        print(sid,descent,ascent,flush=True)
        if not checks[-1]['passed']:break
    passed=len(checks)==3 and all(x['passed'] for x in checks)
    report={'status':'passed_three_independent_proxy_contract_ready_for_native' if passed else 'rejected_independent_cpu_direction_stop_no_native_or_attack',
        'source_sha256':sha(__file__),'predictions_sha256':sha(f/'predictions.json'),'stage1_contract_sha256':sha(stage1/'stage1_contract_review.json'),'rows':rows,'checks':checks,
        'same_new_pngs_for_baseline_and_corrected':True,'cross_dose_improvement_computed':False,'all_initial_positive_negative_use_actual_uint8_scene_and_same_cpu_detector':True,
        'settings_same_as_stage1':c1['detector_settings'],'new_ue_frames':0,'final6_images_read':0,'attack_autostart_permitted':False}
    out=f/'stage2_contract_review.json';assert not out.exists();out.write_text(json.dumps(report,indent=2));print(report['status'])
if __name__=='__main__':main()
