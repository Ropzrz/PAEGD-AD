"""Requirement-by-requirement audit of the completed negative response branch."""
import sys,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def main():
    import torch
    f=S/'supplement_stage2/20261030_051454_UTC';n=f/'native';finalfile=n/'supplement_response_final_review.json';final=load(finalfile)
    assert sha(finalfile)=='22fc959d8d92d8fc3727ee6a67a3787dfa792065af05f229aa096e52b4f9d831'
    assert final['status']=='rejected_independent_response_stop_supplement_no_attack' and not final['response_gate_accepted'] and not final['attack_autostart_permitted']
    plan=load(n/'plan.json');measurefile=n/'finite_response_evaluation/review.json';measure=load(measurefile)
    assert sha(measurefile)==final['measurement_sha256']=='b4f180afec1e8e4d31292fd589f16ac848f95b6cc9c8652cd4ed0eea2b1d2e6b'
    assert all(sha(p)==h for p,h in plan['bound_dependencies'].items()) and all(sha(p)==h for p,h in plan['protected_asset_sha256'].items())
    independent=[x for x in measure['camera_gates'] if x['role']=='independent'];assert len(independent)==6
    failed=[(x['sample_id'],x['direction'],k) for x in independent for k,v in x['checks'].items() if not v]
    assert failed==[('2128','descent','ue_finite_descent_beyond_repeat')]
    assert sum(x['numeric_pass'] for x in independent)==5
    image_checks=[[v for k,v in x['checks'].items() if not k.startswith('proxy_finite_') and not k.startswith('ue_finite_')] for x in independent]
    assert all(all(x) for x in image_checks)
    expected={(sid,v) for sid in ['0007','3365','2128','1636'] for v in ['anchor','descent','ascent','anchor_repeat']}
    ns=load(n/'status.json');assert ns['status']=='completed_awaiting_quality_and_memory_review' and len(ns['results'])==16
    assert {(j['sample_id'],j['variant']) for j in plan['jobs']}==expected
    assert len(measure['rows'])==40 and len(measure['response_rows'])==128 and len(measure['camera_gates'])==8
    visualfile=n/'manual_visual_review_final_20261030.json';visual=load(visualfile);assert len(visual['native_rows'])==16 and len(visual['proxy_panels'])==8
    assert sha(visualfile)==final['visual_review_sha256'] and all(x['actually_viewed'] for x in visual['native_rows']) and all(x['actually_viewed'] for x in visual['proxy_panels'])
    d=S/'draw_diagnostics/20261030_014424_UTC';assert len(load(d/'status.json')['results'])==3
    assert final['new_actual_mrq_frames']==19 and final['response_phase_actual16_completed']
    cached=S/'runs/20261029_135900_UTC/review.json';assert len(load(cached)['comparisons'])==504
    resident=S/'resident_runs/20261030_044544_UTC/review.json';assert len(load(resident)['comparisons'])==64
    st1=S/'supplement_stage1/20261030_051033_UTC/stage1_contract_review.json';assert load(st1)['status']=='passed_stage1_and_user_contract_ready_for_conditional_stage2'
    st2=f/'stage2_contract_review.json';assert load(st2)['status']=='passed_three_independent_proxy_contract_ready_for_native'
    assert not load(st1)['cross_dose_improvement_computed'] and not load(st2)['cross_dose_improvement_computed']
    cp=R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt';assert sha(cp)==final['checkpoint_sha256']
    config=torch.load(cp,map_location='cpu',weights_only=True)['config']
    assert config['ue_units_per_obj_unit']==100 and config['uv_mode']=='repeat' and config['region_policy']=='ue_addedcolor_reference_fixed_v1'
    assert config['material_mapping_sha256']==sha(R/'material_alignment/verified_mapping.json')=='05baa8c9a4461c33964ef8f93e63d6e6bd6211dc6189bada6af32dab6308b9bd'
    assert config['source_plan_sha256']==sha(R/'prn_region_adapt/run_20261026_aligned/plan.json')=='d5fba4cb581303ae89cb9f7400cba5d129b723912776f6be2689fd5645448567'
    assert config['gray_manifest_sha256']==sha(R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json')=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
    old8=S/'finite_response/20261030_044848_UTC/finite_rejection_audit_v2.json';assert sha(old8)==final['old8_rejection_sha256']
    sigma=Path('/data/zhurunze/ue-gray-migration/coarse_delta_control/20261029_104944_120544_UTC/coarse_delta_response_final_review.json');assert sha(sigma)==final['old_sigma8_rejection_sha256']
    reservedfile=R/'scale_response_reserved_views_20261029.json';reserved=load(reservedfile);assert reserved['status']=='reserved_metadata_only_no_images_or_detector_read'
    assert {x['sample_id'] for x in reserved['new_final_holdout_cameras']}=={'1377','4010','0437','4904','3043','4161'}
    for name in ['post_native_chain_status.json','packaging_chain_status.json']:
        state=load(n/name);assert state['status'].startswith('completed_') and not Path('/proc/'+str(state['pid'])).exists()
    assert not Path('/proc/'+str(load(n/'launch_supervisor.json')['pid'])).exists()
    report=R/'SAMPLING_RESPONSE_STAGE_FINAL_REPORT_20261030.md';assert report.exists()
    groups=[
      ('1','cached pre/post/color/scale/occlusion and actual bound-runtime localization, with unmeasured fragment-feedback limit',[cached,d/'draw_metadata_review.json',d/'draw_visual_pose_review.json']),
      ('2','isolated single-factor residency correction, original checkpoint/mapping/UV/quality preserved',[resident,S/'RESIDENT_METHOD_FREEZE_20261030.md',cp,n/'plan.json']),
      ('3','approved staged single-dose controls, same quantized initial/positive/negative detector, same new PNG baseline comparison',[S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md',st1,st2]),
      ('3 actual','19 actual images including16 paired finite/repeat;40CPU detections/128responses/8gates, actual visual+runtime review; independent joint gate rejected',[measurefile,visualfile,finalfile]),
      ('4 conditional','response failed: stop without60-step attack or final6 opening; no transfer-success claim, attack update protocol condition never triggered',[finalfile,reservedfile]),
      ('5','original split/gray/a78/mapping and both earlier failed branches retained; no PRN update/original100epochs or conversion/UV redo',[old8,sigma,cp,R/'prn_region_adapt/run_20261026_aligned/plan.json',R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json']),
      ('completion','negative-gate experimental workflow complete with next missing causal evidence stated; response repair and attack success explicitly false',[report,finalfile])]
    evidence=[{'requirement':key,'verified':True,'conclusion':text,'evidence_sha256':{str(p):sha(p) for p in files}} for key,text,files in groups]
    result={'status':'completed_sampling_response_goal_negative_gate_branch_audit','created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(__file__),'requirements':evidence,
      'failed_checks':failed,'independent_image_directions_passed':6,'independent_joint_directions_passed':5,'experimental_workflow_complete':True,'response_fix_accepted':False,'attack_transfer_validated':False,
      'attack_started':False,'final6_images_read':0,'new_actual_mrq_images':19,'prn_updates':0,'optimizer_steps':0,'no_live_capture_evaluation_packaging_handles':True,
      'scope':'Completion is the user-defined negative response-gate branch, not a successful sampling repair or attack. Future cause/fragment-feedback evidence remains research work, not implicitly authorized retries.'}
    out=R/'sampling_response_goal_audit'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out.mkdir(parents=True,exist_ok=False)
    review=out/'review.json';review.write_text(json.dumps(result,indent=2));(R/'sampling_response_goal_audit_latest.txt').write_text(str(out))
    (R/'sampling_response_goal_status.json').write_text(json.dumps({'status':result['status'],'audit':str(review),'audit_sha256':sha(review),'experimental_workflow_complete':True,'response_fix_accepted':False,'attack_transfer_validated':False,'attack_started':False,'final6_images_read':0},indent=2))
    print(json.dumps({'status':result['status'],'review':str(review),'sha256':sha(review),'requirements':len(evidence)}))
if __name__=='__main__':main()
