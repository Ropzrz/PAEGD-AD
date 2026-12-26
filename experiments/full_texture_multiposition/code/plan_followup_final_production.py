"""Freeze the two-round production UE queue after position QA and development selection."""
import argparse
import hashlib
import json
from portable_native_bindings import portable_bindings, portable_driver
from pathlib import Path

from evaluate_pairs import CONDITIONS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('holdout_freeze', type=Path)
    parser.add_argument('development_choice', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    stage = root / 'experiments/full_texture_multiposition'
    bases = {'reserve_2': stage / 'next_holdout_gray_QA/plans_dell',
             'reserve_4': stage / 'reserve4_sightlines/plans'}
    holdout = read(args.holdout_freeze)
    choice = read(args.development_choice)
    assert holdout['frozen_before_optimization'] and holdout['final_attack_results_read'] == 0
    assert choice['mode'] == 'final_texture_selection'
    assert not set(holdout['views']).intersection(choice['development_ids'])
    stage_inputs = root / 'experiments/ue_surface_gradient_20261105/input_freeze.json'
    inherited = read(stage_inputs)
    textures = {'BF': inherited['original_bf'], 'I': inherited['initial_texture'],
                'F': {'png': choice['selected']['png'], 'png_sha256': choice['F_png_sha256']}}
    for texture in textures.values():
        assert sha(texture['png']) == texture['png_sha256']
    assert choice['selected']['png_sha256'] == textures['F']['png_sha256']
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    queue, missing = [], {}
    views = holdout['views']
    assert len(views) == 24 and {row['role'] for row in views.values()} == set(bases)
    for role in bases:
        n = sum(row['role'] == role for row in views.values())
        assert holdout['coverage'][role]['n'] == n
        missing[role] = max(0, 12 - n)
    assert all(row['visual_and_numeric_QA_passed'] for row in views.values())
    for repeat, order in ((1, CONDITIONS), (2, ('F', 'BF', 'I'))):
        view_order = list(views) if repeat == 1 else list(reversed(views))
        for sid in view_order:
            row = views[sid]
            assert sid.startswith(row['role'] + '_') and sid[-4:] == row['source_camera_id']
            template_path = bases[row['role']] / sid / 'plan.json'
            assert sha(template_path) == row['production_plan_sha256']
            template = read(template_path)
            assert template['stage_request']['role'] == row['role']
            assert template['stage_request']['view_id'] == sid
            assert template['profile_sha256'] == inherited['production_profile_sha256']
            original_job, = template['jobs']
            for condition in order:
                label = f'{sid}_{condition}_r{repeat}'
                folder = output / label
                folder.mkdir()
                texture = textures[condition]
                job = {**original_job, 'label': label, 'variant': condition,
                       'texture_replay': {**original_job['texture_replay'], **texture,
                                          'transient_namespace': '/Game/TACOReplay/LitAttackTransient_Final_' + label}}
                sources = (template_path, args.holdout_freeze, args.development_choice,
                           stage_inputs, Path(__file__), Path(texture['png']))
                bindings = {**portable_bindings(template['bound_dependencies']), **{str(path.resolve()): sha(path) for path in sources}}
                request = {**template['stage_request'], 'condition': condition, 'repeat': repeat}
                plan = {**template, 'driver_sha256': portable_driver(template), 'jobs': [job], 'stage_request': request, 'bound_dependencies': bindings}
                path = folder / 'plan.json'
                write(path, plan)
                queue.append({'view_id': sid, 'condition': condition, 'repeat': repeat,
                              'plan': str(path), 'plan_sha256': sha(path)})
    assert len(queue) == 144
    write(output / 'queue.json', {'holdout_freeze_sha256': sha(args.holdout_freeze),
                                 'development_choice_sha256': sha(args.development_choice),
                                 'selected_textures': textures, 'reserved_native_frames': 144,
                                 'planned_native_frames': len(queue), 'missing_views_by_position': missing,
                                 'coverage_by_position': holdout['coverage'],
                                 'queue': queue})


if __name__ == '__main__':
    main()
