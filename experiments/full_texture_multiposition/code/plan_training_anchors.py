"""Plan moved I captures and fixed B checkpoint refreshes on production UE."""
import argparse
from portable_native_bindings import portable_bindings, portable_driver
from pathlib import Path

from plan_final_production import read, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('step', type=int, choices=(0, 1000, 2000, 3000))
    parser.add_argument('inputs', type=Path, help='Moved technical review for step 0; frozen execution otherwise.')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    e = root / 'experiments'
    stage = e / 'full_texture_multiposition'
    old = e / 'ue_surface_gradient_20261105'
    inputs = read(args.inputs)
    source_inputs = old / 'input_freeze.json'
    inherited = read(source_inputs)
    historical_refresh = old / 'run/checkpoint_0320/anchor_refresh.json'
    if args.step:
        checkpoint = read(args.checkpoint)
        assert checkpoint['route'] == 'B' and checkpoint['step'] == args.step
        assert checkpoint['execution_sha256'] == sha(args.inputs)
        assert sha(checkpoint['codec_entry']) == checkpoint['codec_entry_sha256']
        assert read(checkpoint['codec_entry'])['png_sha256'] == checkpoint['png_sha256']
        texture = {key: checkpoint[key] for key in ('png', 'png_sha256')}
        ids = inputs['anchor_ids']
        contexts = {sid: inputs['training_rows'][sid] for sid in ids}
        assert not set(ids).intersection(inputs['heldout_ids'] + inputs['development_ids'])
        original = read(historical_refresh)['anchor_rows']
    else:
        assert args.checkpoint is None
        assert inputs['role'] == 'train_new_only' and inputs['technical_QA_complete']
        contexts = {}
        for sid, row in inputs['admitted'].items():
            assert row['visual_QA_passed']
            assert sha(row['context']) == row['context_sha256']
            context = read(row['context'])
            assert context['sample_id'] == sid and context['role'] == 'train_new' and context['numeric_QA_passed']
            contexts[sid] = context
        ids = list(contexts)
        texture = inherited['initial_texture']
    assert len(ids) == len(set(ids)) and 0 < len(ids) <= (16 if args.step else 12)
    assert sha(texture['png']) == texture['png_sha256']
    condition = f'C{args.step:04d}' if args.step else 'I'
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    records = []
    for sid in ids:
        context = contexts[sid]
        assert context['role'] in ('train', 'train_new')
        if context['role'] == 'train_new':
            template_path = stage / 'native_gray_plans' / sid / 'plan.json'
            template = read(template_path)
            assert template['stage_request']['role'] == 'train_new'
            camera = template['stage_request']['camera_location_cm']
            assert context['camera_location_cm'] == camera
        else:
            source = original[sid]
            template_path = Path(source['png']).parents[2] / 'plan.json'
            assert sha(template_path) == source['plan_sha256']
            template = read(template_path)
            camera = source['camera_position']
        job, = template['jobs']
        assert template['profile_sha256'] == inherited['production_profile_sha256'] and job['sample_id'] == sid
        assert sha(job['manifest']) == job['manifest_sha256']
        label = f'{sid}_{condition}_r1'
        folder = out / label
        folder.mkdir()
        request = {'role': 'training_anchor', 'view_id': sid, 'camera_location_cm': camera,
                   'condition': condition, 'repeat': 1, 'step': args.step}
        job = {**job, 'label': label, 'variant': condition,
               'texture_replay': {**job['texture_replay'], **texture,
                                  'transient_namespace': '/Game/TACOReplay/LitAttackTransient_Anchor_' + label}}
        binding_sources = [source_inputs, template_path, args.inputs, Path(__file__), Path(texture['png'])]
        if args.step:
            binding_sources.extend((args.checkpoint, historical_refresh, Path(checkpoint['codec_entry'])))
        bindings = {**portable_bindings(template['bound_dependencies']),
                    **{str(path.resolve()): sha(path) for path in binding_sources}}
        path = folder / 'plan.json'
        write(path, {**template, 'driver_sha256': portable_driver(template), 'jobs': [job], 'stage_request': request, 'bound_dependencies': bindings})
        records.append({'view_id': sid, 'condition': condition, 'repeat': 1,
                        'plan': str(path), 'plan_sha256': sha(path)})
    write(out / 'queue.json', {'kind': 'training_anchors', 'step': args.step, 'queue': records,
                              'inputs_sha256': sha(args.inputs), 'selected_textures': {condition: texture},
                              'checkpoint_sha256': sha(args.checkpoint) if args.step else None,
                              'planned_native_frames': len(records), 'reserved_native_frames': 16 if args.step else 12})


if __name__ == '__main__':
    main()
