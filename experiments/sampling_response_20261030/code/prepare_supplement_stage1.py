"""CPU only: export exactly one approved dose from the original0007 gradient."""
import sys,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
from finite_delta import finite_pair
def main():
    old=S/'finite_response/20261030_044848_UTC';g=load(old/'generation_status.json');r=next(x for x in g['rows'] if x['sample_id']=='0007')
    assert sha(r['gradient_file'])==r['gradient_sha256']
    assert sha(old/'finite_rejection_audit_v2.json')=='27ec34d50b5ba64e3e9898e88ef2d0c5fd3c91550da20da6e87632ef72c5b856'
    assert sha(g['anchor_png'])==g['anchor_sha256']=='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f'
    with Image.open(g['anchor_png']) as im:a=np.array(im.convert('RGB'),dtype=np.float64)/255
    pairs=finite_pair(a,np.load(r['gradient_file']),target=1/255,maximum=4/255)
    out=S/'supplement_stage1'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out.mkdir(parents=True,exist_ok=False)
    anchor=out/'anchor.png';anchor.write_bytes(Path(g['anchor_png']).read_bytes());textures={}
    for name,x in pairs.items():
        array=x.pop('array');p=out/(name+'.png');Image.fromarray(array).save(p)
        # Independent integer/norm checks of the exported PNG dose.
        d=array.astype(np.float64)/255-a;assert np.max(np.abs(np.rint(d*255)))<=4 and abs(np.linalg.norm(d.ravel())/np.sqrt(d.size)-1/255)/(1/255)<=.01
        textures[name]={**x,'png':str(p),'png_sha256':sha(p)}
    protocol=S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md'
    bound={str(p):sha(p) for p in [Path(__file__),S/'finite_delta.py',protocol,old/'generation_status.json',old/'finite_rejection_audit_v2.json',Path(r['gradient_file']),R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt',R/'yolov8x.pt',R/'renderer.py',R/'uv_sampling.py',R/'editable_regions.py',S/'localization_math.py']}
    method=out/'method_manifest.json';method.write_text(json.dumps({'status':'approved_supplement_development_only_original_gradient','protocol_file':str(protocol),'protocol_sha256':sha(protocol),'method':'resident_base_mip','level':2,'initial_loss_source':'new quantized scene from new actual-coded anchor, never old continuous loss','old_rejection_retained':True,'stage2_authorized_only_after_stage1_and_contract_pass':True,'attack_autostart_permitted':False},indent=2));bound[str(method)]=sha(method)
    row={'sample_id':'0007','level':2,'gradient_file':r['gradient_file'],'gradient_sha256':r['gradient_sha256'],'textures':textures}
    state={'status':'completed_cached_gradient_supplemental_development_pair_pending_codec','rows':[row],'anchor_png':str(anchor),'anchor_sha256':sha(anchor),'bound_dependencies':bound,
        'checkpoint_sha256':sha(R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt'),'method_manifest_sha256':sha(method),'checkpoint_state_unchanged':True,'prn_updates':0,'optimizer_steps':0,'new_gradients_computed':0,'dose_candidates':1,'new_ue_frames':0,'new_independent_responses_read':0,'final6_images_read':0}
    (out/'generation_status.json').write_text(json.dumps(state,indent=2));(R/'sampling_supplement_stage1_latest.txt').write_text(str(out));print(json.dumps({'folder':str(out),'dose_pairs':1,'textures':textures},indent=2))
if __name__=='__main__':main()
