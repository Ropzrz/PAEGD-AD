"""Derive moved-view neutral jobs from the verified production UE profile."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    stage = root / 'experiments/full_texture_multiposition'
    assets_path = stage / 'moved_asset_preparation/results.json'
    pool = stage / 'moved_view_plan.json'
    assets = read(assets_path)
    assert assets['plan_sha256'] == sha(pool) and not assets['original_assets_saved']
    previous = root / 'experiments/ue_surface_gradient_20261105/independent_T02/attempt_01'
    source = previous / 'final_2796_BF_r1/plan.json'
    previous_plan = read(source)
    original_job, = previous_plan['jobs']
    original_queue = Path(original_job['manifest'])
    assert sha(original_queue) == original_job['manifest_sha256']
    profile = previous_plan['profile']
    digest = hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert digest == previous_plan['profile_sha256']
    png = root / 'experiments/prn_ue_loop_20261103/frozen/neutral127.png'
    content = Path(previous_plan['project']).parent / 'Content'
    output = args.output.resolve()
    common = (source, original_queue, png, assets_path, pool, Path(__file__).resolve())
    output.mkdir(exist_ok=False)
    for row in assets['rows']:
        sid = row['view_id']
        folder = output / sid
        folder.mkdir()
        old_sequence = '/Game/TACOReplay/LitGrayNativeSurfaceGradient_20261105_FinalPool24/LS_Gray_2796.LS_Gray_2796'
        queue = original_queue.read_text(encoding='utf-8')
        assert queue.count(old_sequence) == 1 and queue.count('TACO_LitGray_2796') == 1
        queue = queue.replace(old_sequence, row['sequence']).replace('TACO_LitGray_2796', 'TACO_LitGray_' + sid)
        queue = queue.replace(chr(92) * 2 + '2796"', chr(92) * 2 + sid + '"')
        manifest = folder / 'queue.utxt'
        manifest.write_text(queue, encoding='utf-8')
        read(manifest)
        asset_paths = [row['sequence'], *assets['materials'].values()]
        protected = {str(path): sha(path) for path in
                     (content / Path(x.split('.')[0].removeprefix('/Game/')).with_suffix('.uasset')
                      for x in asset_paths)}
        bindings = {**previous_plan['bound_dependencies'], **protected}
        dependencies = (*common, manifest, root / row['source_metadata'])
        bindings.update({str(path): sha(path) for path in dependencies})
        assert bindings[str(root / row['source_metadata'])] == row['source_metadata_sha256']
        job = {**original_job, 'label': sid + '_neutral', 'sample_id': sid,
               'variant': 'neutral_gray', 'manifest': str(manifest), 'manifest_sha256': sha(manifest)}
        job['texture_replay'] = {**job['texture_replay'], 'png': str(png), 'png_sha256': sha(png),
                                 'materials': assets['materials'],
                                 'transient_namespace': '/Game/TACOReplay/LitAttackTransient_Moved_' + sid}
        protocol = stage / 'EXECUTION.md'
        plan = {**previous_plan, 'jobs': [job], 'bound_dependencies': bindings,
                'protected_asset_sha256': {**previous_plan['protected_asset_sha256'], **protected},
                'stage_request': row, 'response_protocol_file': str(protocol),
                'response_protocol_sha256': sha(protocol)}
        write(folder / 'plan.json', plan)
    write(output / 'queue.json', {'views': [row['view_id'] for row in assets['rows']],
                                 'pool_sha256': sha(pool), 'production_profile_sha256': digest})


if __name__ == '__main__':
    main()
