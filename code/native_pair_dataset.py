"""Strict per-frame evidence for merging successful originals and recovery outputs."""
from pathlib import Path
from review_lit_gray_adaptation import load,sha

def verified_rows(manifest_file):
    manifest=load(manifest_file)
    if manifest['status']!='verified_native_response_pairs':raise ValueError('Pair acceptance missing')
    identity_file=Path(manifest['pair_identity_file'])
    assert sha(identity_file)==manifest['pair_identity_sha256']
    identity=load(identity_file);expected={(sid,v) for sid in identity['train_camera_ids'] for v in identity['texture_variants']}
    assert len(expected)==6 and len(manifest['frames'])==6
    actual=set();records=[]
    for entry in manifest['frames']:
        folder=Path(entry['source_folder']);label=entry['source_label']
        assert sha(folder/'plan.json')==entry['source_plan_sha256']
        plan=load(folder/'plan.json');state=load(folder/'status.json')
        # A failed overall plan can still contain individually verified successful frames.
        job=next(j for j in plan['jobs'] if j['label']==label)
        result=state['results'][label];native=load(folder/(label+'_editor_result.json'))
        binding=load(folder/(label+'_texture_binding.json'))
        assert native['status']=='completed' and native['native_success'] and not native['errors']
        assert native['plan_sha256']==entry['source_plan_sha256'] and native['profile_sha256']==manifest['profile_sha256']
        assert sha(result['png'])==result['sha256']==entry['native_png_sha256']
        assert sha(job['texture_replay']['png'])==job['texture_replay']['png_sha256']==binding['png_sha256']
        assert binding['srgb'] and binding['address']=='repeat' and not binding['assets_saved']
        assert {r['slot'] for r in binding['bindings']}=={0,3}
        assert all(sha(f)==h for f,h in plan['protected_asset_sha256'].items())
        assert all(sha(f)==h for f,h in plan['bound_dependencies'].items())
        key=(job['sample_id'],job['variant']);assert key in expected and key not in actual;actual.add(key)
        job=dict(job,label=job['sample_id']+'_'+job['variant'])
        records.append((job,folder,result,label))
    assert actual==expected
    # The cache-only recovery must first have a separate accepted same-PNG control.
    review=Path(manifest['cache_control_review']);assert sha(review)==manifest['cache_control_review_sha256']
    assert load(review)['status']=='accepted_filesystem_cache_control_for_missing_frames'
    return records
