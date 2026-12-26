"""CPU-only evidence audit of the fixed rejected finite PNGs; no new experiment."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
from ue_codec_client import decode_bc1
f=Path((R/'sampling_finite_response_latest.txt').read_text().strip());gen=load(f/'generation_status.json');pred=load(f/'predictions.json');state=load(f/'codec_proxy_status.json')
assert state['status']=='rejected_proxy_finite_direction_stop_no_native_or_attack'
assert sha(f/'predictions.json')==state['predictions_sha256'] and pred['status']=='completed_frozen_finite_proxy_predictions'
assert len(pred['rows'])==24 and len(pred['codec_records'])==9 and all(sha(p)==h for p,h in pred['bound_dependencies'].items())
assert gen['checkpoint_state_unchanged'] and pred['checkpoint_state_unchanged'] and not pred['all_proxy_finite_directions_passed']
with Image.open(gen['anchor_png']) as im:anchor=np.array(im.convert('RGB'),dtype=np.float64)/255
rows=[]
def mip(key,level):
    cr=next(x for x in pred['codec_records'] if x['key']==key);req=load(cr['request']);resp=load(cr['response']);assert resp['request_sha256']==sha(cr['request']) and req['png_sha256']==resp['png_sha256']==cr['png_sha256']
    m=resp['metadata']['mips'][level];assert sha(m['file'])==cr['mip_sha256'][level]
    return decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height'])[0].permute(1,2,0).numpy().astype(np.float64)
for r in gen['rows']:
    sid=r['sample_id'];level=r['level'];g=np.load(r['gradient_file']).astype(np.float64);assert sha(r['gradient_file'])==r['gradient_sha256']
    base=mip('anchor',level)
    for variant,t in r['textures'].items():
        assert sha(t['png'])==t['png_sha256']
        with Image.open(t['png']) as im:x=np.array(im.convert('RGB'),dtype=np.float64)/255
        delta=x-anchor;coded=mip(sid+'_'+variant,level)-base
        # Adjoint of declared area-average STE: nearest-repeat the actual mip delta.
        lifted=np.repeat(np.repeat(coded,2**level,axis=0),2**level,axis=1)
        before=float(np.sum(g*delta));after=float(np.sum(g*lifted))
        assert before<0 if variant=='descent' else before>0
        a=next(x for x in pred['rows'] if x['sample_id']==sid and x['method']=='corrected' and x['variant']=='anchor')
        b=next(x for x in pred['rows'] if x['sample_id']==sid and x['method']=='corrected' and x['variant']==variant)
        rows.append({'sample_id':sid,'variant':variant,'level':level,'png_sha256':t['png_sha256'],'quantized_rms':float(np.sqrt(np.mean(delta**2))),
            'max_integer_delta':int(np.abs(np.rint(delta*255)).max()),'gradient_dot_png_delta':before,'gradient_dot_actual_coded_mip_delta_lifted_via_declared_ste':after,
            'quantized_proxy_actual_loss_delta':b['quantized_scene_gpu_loss']-a['quantized_scene_gpu_loss'],
            'continuous_anchor_to_quantized_scene_loss_difference':a['quantized_scene_gpu_loss']-r['anchor_proxy_continuous_loss']})
assert all(abs(x['quantized_rms']-8/255)/(8/255)<=.01 and x['max_integer_delta']<=32 for x in rows)
oldfail=Path('/data/zhurunze/ue-gray-migration/coarse_delta_control/20261029_104944_120544_UTC/coarse_delta_response_final_review.json')
assert sha(oldfail)=='52ced9fd12d0514bc355547a2dc1a1e0fe93db60ae4f4b7b2f53e5da6c2def24'
reserved=load(R/'scale_response_reserved_views_20261029.json');assert reserved['status']=='reserved_metadata_only_no_images_or_detector_read'
assert sha(R/'prn_region_adapt/run_20261026_aligned/plan.json')=='d5fba4cb581303ae89cb9f7400cba5d129b723912776f6be2689fd5645448567'
assert sha(R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json')=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
assert sha(R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt')=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
for x in pred['rows']:
    assert x['sample_id'] in ['0007','0491','3146','1272']
    for p,k in [('scene_png','scene_sha256'),('input_png','input_sha256'),('editable_mask','editable_mask_sha256')]:assert sha(x[p])==x[k]
assert not (f/'native').exists(),'No F native directory may exist on this rejected prerequisite branch'
report={'status':'sealed_pre_native_finite_direction_rejection','source_sha256':sha(__file__),'generation_sha256':sha(f/'generation_status.json'),'predictions_sha256':sha(f/'predictions.json'),'codec_proxy_status_sha256':sha(f/'codec_proxy_status.json'),
    'method_manifest_sha256':sha(f/'method_manifest.json'),'rows':rows,'finite_sign_checks':pred['finite_sign_checks'],
    'prn_updates':0,'optimizer_steps':0,'new_ue_frames_D':3,'new_ue_frames_F':0,'native_response_validation_completed':False,'attack_expansion_gate_accepted':False,'actual_ue_attack_transfer_validated':False,'final6_images_read':0,
    'original_split_sha256':sha(R/'prn_region_adapt/run_20261026_aligned/plan.json'),'gray_manifest_sha256':sha(R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json'),'old_sigma8_rejection_sha256':sha(oldfail),
    'decision':'Honor predeclared finite-proxy sign stop. No new dose/direction/texture, no F16 or60step attack. Independent UE finite-direction agreement remains unmeasured; rejection is a prerequisite failure, not a measured UE-transfer failure.',
    'limits':'Gradient-dot checks use declared area STE and cannot recover the true codec Jacobian or prove a unique cause. CPU arithmetic audits cached gradients/mip payloads only; loss deltas remain those actually measured on GPU1.'}
out=f/'finite_rejection_audit_v2.json';assert not out.exists();out.write_text(json.dumps(report,indent=2));print(json.dumps({'audit':str(out),'sha256':sha(out),'rows':len(rows)}))
