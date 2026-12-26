"""Plan and score only the two PRN-shortlisted textures on the fixed UE development views."""
import argparse
from portable_native_bindings import portable_bindings, portable_driver
from pathlib import Path
import sys

from plan_final_production import read, sha, write
from select_development_texture import ROUTES


def plan_queue(root, shortlist, shortlist_path, out):
    old = root / 'experiments/ue_surface_gradient_20261105'
    frozen = old / 'input_freeze.json'
    history_path = old / 'run/checkpoint_0320/development_result.json'
    inherited, history = read(frozen), read(history_path)
    ids = shortlist['development_ids']
    assert shortlist['mode'] == 'proxy_shortlist' and ids == inherited['development_ids']
    assert len(ids) == len(set(ids)) == 8 and set(shortlist['choices']) == set(ROUTES)
    textures = {route: {k: shortlist['choices'][route][k] for k in ('png', 'png_sha256')} for route in ROUTES}
    assert all(sha(row['png']) == row['png_sha256'] for row in textures.values())
    out.mkdir(exist_ok=False)
    queue = []
    for sid in ids:
        source = history['native'][sid]
        template_path = Path(source['png']).parents[2] / 'plan.json'
        assert sha(template_path) == source['plan_sha256']
        template = read(template_path)
        assert template['profile_sha256'] == inherited['production_profile_sha256']
        prior, = template['jobs']
        assert prior['sample_id'] == sid and sha(prior['manifest']) == prior['manifest_sha256']
        for route in ROUTES:
            texture = textures[route]
            label = f'{sid}_{route}_r1'
            folder = out / label
            folder.mkdir()
            job = {**prior, 'label': label, 'variant': route,
                   'texture_replay': {**prior['texture_replay'], **texture,
                                      'transient_namespace': '/Game/TACOReplay/LitAttackTransient_DevMulti_' + label}}
            request = {'role': 'development_shortlist', 'view_id': sid,
                       'camera_location_cm': source['camera_position'], 'condition': route, 'repeat': 1}
            sources = (template_path, shortlist_path, history_path, frozen, Path(texture['png']), Path(__file__))
            bindings = {**portable_bindings(template['bound_dependencies']), **{str(path.resolve()): sha(path) for path in sources}}
            path = folder / 'plan.json'
            write(path, {**template, 'driver_sha256': portable_driver(template), 'jobs': [job], 'stage_request': request, 'bound_dependencies': bindings})
            queue.append({'view_id': sid, 'condition': route, 'repeat': 1,
                          'plan': str(path), 'plan_sha256': sha(path)})
    assert len(queue) == 16
    write(out / 'queue.json', {'kind': 'development_shortlist', 'shortlist_sha256': sha(shortlist_path),
                              'selected_textures': textures, 'queue': queue, 'planned_native_frames': 16,
                              'reserved_native_frames': 16})


def score(root, shortlist, shortlist_path, proxy_path, queue_path, visual_path, out):
    old = root / 'experiments/ue_surface_gradient_20261105'
    sys.path.insert(0, str(old / 'code'))
    from surface_metrics import evaluator

    proxy, queue, review = map(read, (proxy_path, queue_path, visual_path))
    queue_sha = sha(queue_path)
    assert queue['kind'] == 'development_shortlist' and queue['shortlist_sha256'] == sha(shortlist_path)
    assert review['queue_sha256'] == queue_sha and review['actual_visual_QA_complete']
    assert shortlist['input_sha256'] == sha(proxy_path) and proxy['role'] == 'fixed_development_only'
    ids = proxy['development_ids']
    assert ids == shortlist['development_ids'] == read(old / 'input_freeze.json')['development_ids']
    state_path = queue_path.parent / 'production_worker.json'
    state = read(state_path)
    assert state['queue_sha256'] == queue_sha and state['status'] == 'finished_pending_final_visual_QA'
    assert set(review['observations']) == set(state['frames'])
    measure = evaluator()
    output = {route: {} for route in ROUTES}
    for row in queue['queue']:
        sid, route = row['view_id'], row['condition']
        assert sid in ids and route in ROUTES and sid not in output[route]
        label = f'{sid}_{route}_r1'
        observation = review['observations'][label]
        assert observation['passed']
        production = state['frames'][label]
        assert production['status'] == 'rendered_pending_visual_QA'
        receipt_path = Path(production['receipt'])
        assert sha(receipt_path) == production['receipt_sha256'] == observation['receipt_sha256']
        receipt = read(receipt_path)
        assert receipt['plan_sha256'] == row['plan_sha256'] and receipt['queue_sha256'] == queue_sha
        assert receipt['texture_sha256'] == shortlist['choices'][route]['png_sha256']
        assert receipt['view_id'] == sid and receipt['condition'] == route and receipt['domain'] == 'UE'
        path = Path(receipt['png'])
        assert sha(path) == receipt['sha256']
        metric = measure.measure(path, sid)
        output[route][sid] = {**metric, 'view_id': sid, 'texture_sha256': receipt['texture_sha256'],
                              'official_detections': metric['detections'], 'receipt_sha256': sha(receipt_path)}
    assert all(set(rows) == set(ids) for rows in output.values())
    write(out, {'role': 'fixed_development_only', 'development_ids': ids, 'baselines': proxy['baselines'],
                'baseline_texture_sha256': proxy['baseline_texture_sha256'], 'UE_shortlisted': output,
                'shortlist_sha256': sha(shortlist_path),
                'sources': {str(p.resolve()): sha(p) for p in (proxy_path, queue_path, visual_path, state_path)}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('shortlist', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--proxy-inputs', type=Path)
    parser.add_argument('--queue', type=Path)
    parser.add_argument('--visual-review', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    shortlist = read(args.shortlist)
    scoring_inputs = (args.proxy_inputs, args.queue, args.visual_review)
    if any(scoring_inputs):
        assert all(scoring_inputs)
        score(root, shortlist, args.shortlist, *scoring_inputs, args.output)
    else:
        plan_queue(root, shortlist, args.shortlist, args.output.resolve())


if __name__ == '__main__':
    main()
