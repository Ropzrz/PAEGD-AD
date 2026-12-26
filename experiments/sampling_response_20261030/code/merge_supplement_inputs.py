"""Manifest-only merge after both staged CPU contracts pass; no new inference."""
import sys,json
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
f1=Path((R/'sampling_supplement_stage1_latest.txt').read_text().strip());f2=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip())
assert load(f1/'stage1_contract_review.json')['status']=='passed_stage1_and_user_contract_ready_for_conditional_stage2'
assert load(f2/'stage2_contract_review.json')['status']=='passed_three_independent_proxy_contract_ready_for_native'
p1=load(f1/'predictions.json');p2=load(f2/'predictions.json');g1=load(f1/'generation_status.json');g2=load(f2/'generation_status.json')
assert p1['all_proxy_finite_directions_passed'] and p2['all_proxy_finite_directions_passed'] and p1['checkpoint_sha256']==p2['checkpoint_sha256'] and p1['protocol_sha256']==p2['protocol_sha256']
assert g1['anchor_sha256']==g2['anchor_sha256']
bound={**p1['bound_dependencies'],**p2['bound_dependencies']}
for f in [f1/'predictions.json',f2/'predictions.json',f1/'stage1_contract_review.json',f2/'stage2_contract_review.json',f1/'generation_status.json',f2/'generation_status.json',Path(__file__)]:bound[str(f)]=sha(f)
assert all(sha(p)==h for p,h in bound.items())
method=f2/'merged_method_manifest.json';assert not method.exists()
method.write_text(json.dumps({'status':'staged_supplement_merged_for_frozen16_native_response','source_method_manifests':[p1['method_manifest'],p2['method_manifest']],
    'protocol_file':str(S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md'),'protocol_sha256':p1['protocol_sha256'],'levels':{'0007':2,'3365':0,'2128':2,'1636':2},'quantized_dose_rms':1/255,'max_delta':4/255,'loss_comparison':'same new PNGs per method and own new quantized anchor; no cross-dose improvement','attack_autostart_permitted':False},indent=2));bound[str(method)]=sha(method)
pred={**p2,'rows':p1['rows']+p2['rows'],'codec_records':p1['codec_records']+p2['codec_records'],'finite_sign_checks':p1['finite_sign_checks']+p2['finite_sign_checks'],
    'bound_dependencies':bound,'method_manifest':str(method),'method_manifest_sha256':sha(method),'source_sha256':sha(__file__),'note':'Metadata merge only; six stage1 and18 stage2 scenes retain original file hashes.'}
assert len(pred['rows'])==24 and {x['sample_id'] for x in pred['rows']}=={'0007','3365','2128','1636'}
gen={**g2,'rows':g1['rows']+g2['rows'],'source_sha256':sha(__file__),'bound_dependencies':bound,'method_manifest_sha256':sha(method)}
for name,value in [('combined_predictions.json',pred),('combined_generation_status.json',gen)]:
    out=f2/name;assert not out.exists();out.write_text(json.dumps(value,indent=2))
print(json.dumps({'folder':str(f2),'rows':24,'cameras':4,'new_inference':0}))
