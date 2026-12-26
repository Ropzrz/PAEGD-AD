"""Read-only snapshot of completed F images, actual draw residency/pose and memory."""
import sys,json,math
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def main():
    f=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip());native=f/'native';plan=load(native/'plan.json');state=load(native/'status.json')
    assert state['plan_sha256']==sha(native/'plan.json') and len(plan['jobs'])==16
    assert all(sha(p)==h for p,h in plan['protected_asset_sha256'].items())
    rows=[]
    for label,result in state['results'].items():
        job=next(j for j in plan['jobs'] if j['label']==label);sid=job['sample_id']
        assert sha(result['png'])==result['sha256']
        bindingfile=native/(label+'_texture_binding.json');binding=load(bindingfile);er=load(native/(label+'_editor_result.json'))
        assert er['status']=='completed' and er['native_success'] and not er['errors'] and er['profile_sha256']==plan['profile_sha256']
        assert binding['png_sha256']==sha(job['texture_replay']['png'])==job['texture_replay']['png_sha256'] and binding['srgb'] and binding['address']=='repeat' and not binding['assets_saved']
        assert {x['slot'] for x in binding['bindings']}=={0,3}
        tracefile=native/(label+'_draw_trace.jsonl');trace=[json.loads(x) for x in tracefile.read_text().splitlines()]
        full=[x for x in trace if x['unscaled_view_width']==1920 and x['unscaled_view_height']==1080];assert len(full)>=32
        last=full[-32:];meta=R/'MovieRenders'/sid/('LS_TruckRendering_'+sid+'.json');position=load(meta)['camera_position']
        origin_error=max(math.dist(position,[x['origin_x'],x['origin_y'],x['origin_z']]) for x in last)
        widths=sorted({x['rhi_width'] for x in last});mips=sorted({x['resource_current_mips'] for x in last});biases=sorted({x['view_material_texture_mip_bias'] for x in last})
        expected=job['frozen_resident_base_mip'];width=512//2**expected
        memoryfile=native/(label+'_memory.jsonl');memory=[json.loads(x) for x in memoryfile.read_text().splitlines()]
        owned=[x['owned_ue_used_mib'] for x in memory if x.get('owned_ue_used_mib') is not None]
        rows.append({'sample_id':sid,'variant':job['variant'],'label':label,'png':result['png'],'png_sha256':result['sha256'],'texture_png_sha256':binding['png_sha256'],
            'binding_sha256':sha(bindingfile),'trace_sha256':sha(tracefile),'metadata_sha256':sha(meta),'full_resolution_views':len(full),'last32_origin_max_error_ue_units':origin_error,
            'last32_widths':widths,'last32_mip_counts':mips,'last32_view_biases':biases,'frozen_predicted_base_mip':expected,
            'actual_residency_matches_frozen_rule':widths==[width] and mips==[10-expected],'camera_origin_matches':origin_error<1e-5,
            'post_draw':load(native/(label+'_post_draw.json')),'memory_sha256':sha(memoryfile),'peak_owned_ue_mib':max(owned) if owned else None,
            'minimum_observed_free_mib':min(x['free_mib'] for x in memory),'physical_gpu':result['gpu']['physical_index'],'original_png_visually_reviewed':False})
    complete=len(rows)==16
    report={'status':'completed16_runtime_pose_package_pending_visual' if complete else 'partial_runtime_pose_package_not_acceptance','created_utc':datetime.now(timezone.utc).isoformat(),
        'source_sha256':sha(__file__),'plan_sha256':sha(native/'plan.json'),'completed_labels_at_snapshot':list(state['results']),'rows':rows,'all16_completed':complete,
        'completed_rows_pose_match':all(x['camera_origin_matches'] for x in rows),'completed_rows_residency_rule_match':all(x['actual_residency_matches_frozen_rule'] for x in rows),
        'actual_per_fragment_mip_usage_measured':False,'actual_visual_review_passed':False,'attack_expansion_gate_accepted':False,'final6_images_read':0,
        'limits':'Snapshot only reads completed result records. RHI residency is not per-fragment mip selection. Camera origin does not alone prove orientation; original PNG visual review remains required. Partial or numeric package is not response acceptance.'}
    folder=native/'runtime_metadata_package';folder.mkdir(exist_ok=True);out=folder/(datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')+'.json')
    out.write_text(json.dumps(report,indent=2));print(json.dumps({'report':str(out),'rows':len(rows),'pose_match':report['completed_rows_pose_match'],'residency_match':report['completed_rows_residency_rule_match']}))
if __name__=='__main__':main()
