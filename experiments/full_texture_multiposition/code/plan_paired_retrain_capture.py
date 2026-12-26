"""Freeze training-only texture/position Cartesian product for native supervision."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from portable_native_bindings import portable_bindings, portable_driver

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def write(p, value):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    stage = root / 'experiments/full_texture_multiposition'
    source = stage / 'moved_training_gap_sightlines'
    technical = source / 'training_technical_review_complete.json'
    holdout = stage / 'next_holdout_gray_QA/holdout_reserve24_frozen.json'
    split = root / 'prn_weights_paperloss100_tmux/split_by_texture.json'
    prior_plan = root / 'experiments/legacy_runs/prn_paired_response_adapt/20261028_130431_UTC/plan.json'
    inputs = root / 'experiments/ue_surface_gradient_20261105/input_freeze.json'
    old_f = stage / 'execution_main/final_delivery/F.png'
    review, held, old, partition = map(read, (technical, holdout, prior_plan, split))
    assert review['technical_QA_complete'] and review['detector_results_read'] == 0
    ids = sorted(review['admitted'])
    assert ids == ['train_new_0486','train_new_2499','train_new_2643','train_new_3216','train_new_3410']
    assert all(s[-4:] in old['sample_ids']['train'] for s in ids)
    assert not ({s[-4:] for s in ids} & {str(v['source_camera_id']).zfill(4) for v in held['views'].values()})
    assert not out.exists()
    out.mkdir(parents=True)
    texture_dir = out / 'textures'
    texture_dir.mkdir()
    textures = {}
    for sid in ids:
        camera = sid[-4:]
        metadata = root / f'MovieRenders/{camera}/LS_TruckRendering_{camera}.json'
        asset = read(metadata)['texture_id']
        assert asset in partition['train_texture_ids'] and asset not in partition['validation_texture_ids']
        rel = asset.split('/images/', 1)[1].split('.', 1)[0]
        original = root / 'images' / (rel + '.jpg')
        destination = texture_dir / f'ordinary_{camera}.png'
        with Image.open(original) as image:
            image.convert('RGB').resize((512,512), Image.Resampling.BILINEAR).save(destination)
        textures[f'ordinary_{camera}'] = {'png': str(destination), 'png_sha256': sha(destination),
            'source': str(original), 'source_sha256': sha(original), 'metadata_sha256': sha(metadata),
            'texture_id': asset, 'transform': 'Pillow RGB bilinear 512x512, matching TACODataset'}
    inherited = read(inputs)
    for name, item in [('attack_initial', inherited['initial_texture']), ('attack_prior_final', {'png': str(old_f), 'png_sha256': sha(old_f)})]:
        assert sha(item['png']) == item['png_sha256']
        textures[name] = item
    queue = []
    for sid in ids:
        template_path = source / 'plans' / sid / 'plan.json'
        template = read(template_path)
        assert template['stage_request']['role'] == 'train_new'
        for variant, texture in textures.items():
            label = f'{sid}_{variant}_r1'
            folder = out / label
            folder.mkdir()
            job, = template['jobs']
            replay = {**job['texture_replay'], 'png': texture['png'], 'png_sha256': texture['png_sha256'],
                      'transient_namespace': '/Game/TACOReplay/LitAttackTransient_PairedRetrain_' + label}
            job = {**job, 'label': label, 'variant': variant, 'texture_replay': replay}
            deps = portable_bindings(template['bound_dependencies'])
            for path in (template_path, technical, holdout, split, prior_plan, inputs, Path(texture['png']), Path(__file__)):
                deps[str(path.resolve())] = sha(path)
            request = {**template['stage_request'], 'condition': variant, 'repeat': 1, 'role': 'train_new'}
            plan = {**template, 'driver_sha256': portable_driver(template), 'jobs': [job],
                    'stage_request': request, 'bound_dependencies': deps}
            plan_path = folder / 'plan.json'
            write(plan_path, plan)
            queue.append({'view_id': sid, 'condition': variant, 'repeat': 1, 'plan': str(plan_path), 'plan_sha256': sha(plan_path)})
    write(out / 'queue.json', {'kind': 'paired_retrain_capture', 'planned_native_frames': len(queue),
        'views': ids, 'selected_textures': textures, 'holdout_sha256': sha(holdout),
        'training_technical_sha256': sha(technical), 'queue': queue})

if __name__ == '__main__':
    main()
