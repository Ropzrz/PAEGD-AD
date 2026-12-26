"""Seal fixed19-frame response branch only after actual visual/provenance review."""
import sys,json,argparse
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
from supplement_response_metrics import independent_gate
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--visual-review',type=Path,required=True);a=parser.parse_args()
    f=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip());n=f/'native';plan=load(n/'plan.json');state=load(n/'status.json')
    reportfile=n/'finite_response_evaluation/review.json';r=load(reportfile);pred=load(f/'combined_predictions.json');gen=load(f/'combined_generation_status.json')
    assert state['status']=='completed_awaiting_quality_and_memory_review' and len(state['results'])==len(plan['jobs'])==16
    assert state['plan_sha256']==r['plan_sha256']==sha(n/'plan.json')
    assert r['status']=='completed_finite_response_measurements_pending_actual_visual_and_provenance' and len(r['rows'])==40 and len(r['response_rows'])==128 and len(r['camera_gates'])==8
    assert r['predictions_sha256']==sha(f/'combined_predictions.json') and r['prn_updates']==r['optimizer_steps']==0
    assert sha(plan['response_protocol_file'])==plan['response_protocol_sha256']==r['protocol_sha256']==pred['protocol_sha256']
    assert sha(plan['method_manifest'])==plan['method_manifest_sha256']==pred['method_manifest_sha256']
    assert plan['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
    assert all(sha(p)==h for p,h in plan['bound_dependencies'].items()) and all(sha(p)==h for p,h in plan['protected_asset_sha256'].items())
    assert all(sha(p)==h for p,h in pred['bound_dependencies'].items())
    checkpoint=R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt'
    assert sha(checkpoint)==r['checkpoint_sha256']=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
    assert sha(R/'prn_region_adapt/run_20261026_aligned/plan.json')=='d5fba4cb581303ae89cb9f7400cba5d129b723912776f6be2689fd5645448567'
    assert sha(R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json')=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
    expected={(sid,v) for sid in ['0007','3365','2128','1636'] for v in ['anchor','descent','ascent','anchor_repeat']}
    assert {(j['sample_id'],j['variant']) for j in plan['jobs']}==expected
    for j in plan['jobs']:
        label=j['label'];x=state['results'][label];binding=load(n/(label+'_texture_binding.json'));er=load(n/(label+'_editor_result.json'))
        assert sha(x['png'])==x['sha256'] and sha(j['texture_replay']['png'])==j['texture_replay']['png_sha256']==binding['png_sha256']
        assert er['status']=='completed' and er['native_success'] and not er['errors'] and er['profile_sha256']==plan['profile_sha256'] and er['plan_sha256']==sha(n/'plan.json')
        assert binding['srgb'] and binding['address']=='repeat' and not binding['assets_saved'] and {b['slot'] for b in binding['bindings']}=={0,3}
        measured=next(q for q in r['rows'] if q['sample_id']==j['sample_id'] and q['variant']==j['variant'] and q['method']=='actual_ue')['measurement']
        assert measured['png_sha256']==x['sha256']
    assert len(pred['rows'])==24
    for x in pred['rows']:
        for path,key in [('scene_png','scene_sha256'),('input_png','input_sha256'),('editable_mask','editable_mask_sha256')]:assert sha(x[path])==x[key]
        row=next(y for y in gen['rows'] if y['sample_id']==x['sample_id'])
        expected_sha=gen['anchor_sha256'] if x['variant']=='anchor' else row['textures'][x['variant']]['png_sha256']
        assert x['texture_png_sha256']==expected_sha
    runtimefiles=sorted((n/'runtime_metadata_package').glob('*.json'));complete=[p for p in runtimefiles if load(p)['all16_completed']];assert complete
    runtimefile=complete[-1];runtime=load(runtimefile);assert len(runtime['rows'])==16 and runtime['completed_rows_pose_match']
    assert {(x['sample_id'],x['variant']) for x in runtime['rows']}==expected
    for x in runtime['rows']:assert sha(x['png'])==x['png_sha256'] and x['camera_origin_matches']
    indexfile=n/'visual_review_package/index.json';index=load(indexfile);assert len(index['originals'])==40 and len(index['panels'])==16
    for x in index['originals']:assert sha(x['png'])==x['sha256']
    for x in index['panels']:assert sha(x['panel'])==x['panel_sha256']
    visual=load(a.visual_review)
    assert visual['status']=='completed_actual16_native_and_proxy_panel_visual_review' and visual['index_sha256']==sha(indexfile)
    assert len(visual['native_rows'])==16 and {x['label'] for x in visual['native_rows']}=={j['label'] for j in plan['jobs']}
    for x in visual['native_rows']:
        assert x['actually_viewed'] and x['png_sha256']==state['results'][x['label']]['sha256']
    assert len(visual['proxy_panels'])==8 and {(x['sample_id'],x['method']) for x in visual['proxy_panels']}=={(sid,m) for sid in ['0007','3365','2128','1636'] for m in ['baseline_mip0','corrected']}
    for x in visual['proxy_panels']:assert x['actually_viewed'] and sha(x['panel'])==x['panel_sha256']
    assert visual['final6_images_read']==0
    numeric=independent_gate([x for x in r['camera_gates'] if x['role']=='independent'])
    assert numeric['all_six_independent_numeric_checks_passed']==r['all_six_independent_numeric_checks_passed']
    good_visual=bool(visual['no_obvious_body_occlusion_or_camera_material_issue'])
    accepted=bool(numeric['all_six_independent_numeric_checks_passed'] and good_visual and runtime['completed_rows_residency_rule_match'])
    old=S/'finite_response/20261030_044848_UTC/finite_rejection_audit_v2.json';assert sha(old)=='27ec34d50b5ba64e3e9898e88ef2d0c5fd3c91550da20da6e87632ef72c5b856'
    sigma=Path('/data/zhurunze/ue-gray-migration/coarse_delta_control/20261029_104944_120544_UTC/coarse_delta_response_final_review.json');assert sha(sigma)=='52ced9fd12d0514bc355547a2dc1a1e0fe93db60ae4f4b7b2f53e5da6c2def24'
    reserved=load(R/'scale_response_reserved_views_20261029.json');assert reserved['status']=='reserved_metadata_only_no_images_or_detector_read'
    d=S/'draw_diagnostics/20261030_014424_UTC';assert len(load(d/'status.json')['results'])==3
    result={'status':'accepted_independent_response_pending_separate_attack_protocol' if accepted else 'rejected_independent_response_stop_supplement_no_attack',
        'created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(__file__),'plan_sha256':sha(n/'plan.json'),'measurement_sha256':sha(reportfile),'runtime_package_sha256':sha(runtimefile),
        'visual_review_sha256':sha(a.visual_review),'visual_index_sha256':sha(indexfile),'checkpoint_sha256':sha(checkpoint),'old8_rejection_sha256':sha(old),'old_sigma8_rejection_sha256':sha(sigma),
        'all_six_independent_numeric_checks_passed':numeric['all_six_independent_numeric_checks_passed'],'actual_visual_review_completed':True,'actual_visual_quality_passed':good_visual,
        'actual_residency_matches_frozen_rule_all16':runtime['completed_rows_residency_rule_match'],'response_gate_accepted':accepted,'attack_autostart_permitted':False,
        'new_actual_mrq_frames':19,'response_phase_actual16_completed':True,'same_png_repeat_per_camera':1,'prn_updates':0,'optimizer_steps':0,'final6_images_read':0,
        'actual_per_fragment_mip_selection_measured':False,'camera_gates':r['camera_gates'],
        'decision':'A separate finite-range-coordinated60-step update/check/stop protocol is required before any attack.' if accepted else 'Stop this branch. No further dose/view/threshold changes, PRN training or60-step attack. Retain negative result and identify missing evidence.',
        'limits':'One observed repeat difference is not a variance estimate. Runtime RHI residency bounds sampling but is not per-fragment feedback. Passing finite responses on this fixed cohort would not establish reliable60-step accumulation or general attack transfer.'}
    out=n/'supplement_response_final_review.json';assert not out.exists();out.write_text(json.dumps(result,indent=2));print(json.dumps({'status':result['status'],'review':str(out),'sha256':sha(out)}))
if __name__=='__main__':main()
