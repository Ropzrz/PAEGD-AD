"""Seal independent moved-position views using only technical QA and geometric coverage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose(rows, limit=12):
    """Prefer new azimuths, then balance distance bins, with a fixed ID tie-break."""
    selected = []
    azimuths, distances = Counter(), Counter()
    pending = dict(rows)
    while pending and len(selected) < limit:
        def rank(sid):
            row = pending[sid]
            return (azimuths[row['azimuth_bin']], distances[row['distance_bin']],
                    hashlib.sha256(('holdout-v1:' + sid).encode()).hexdigest())

        sid = min(pending, key=rank)
        row = pending.pop(sid)
        selected.append(sid)
        azimuths[row['azimuth_bin']] += 1
        distances[row['distance_bin']] += 1
    return selected, {'azimuth_counts': dict(azimuths), 'distance_counts': dict(distances)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plans', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    queue_path = args.plans / 'queue.json'
    queue = read(queue_path)
    candidates = {sid: args.plans / sid / 'plan.json' for sid in queue['views']
                  if read(args.plans / sid / 'plan.json')['stage_request']['role'] in ('heldout_1', 'heldout_2')}
    review = read(args.review)
    assert review['queue_sha256'] == sha(queue_path) and review['detector_results_read'] == 0
    assert set(review['views']) == set(candidates) and len(candidates) == 32
    rows = {}
    excluded = {}
    locations = {}
    for sid, plan_path in candidates.items():
        plan = read(plan_path)
        request = plan['stage_request']
        role = request['role']
        location = request['truck_location_cm']
        assert location == locations.setdefault(role, location)
        decision = review['views'][sid]
        if not decision['passed']:
            assert decision['reason']
            excluded[sid] = decision['reason']
            continue
        assert decision['visual_review_complete']
        context_path = Path(decision['context'])
        assert sha(context_path) == decision['context_sha256']
        context = read(context_path)
        assert context['sample_id'] == request['view_id'] == sid
        assert context['numeric_QA_passed'] and context['role'] == role
        assert context['camera_location_cm'] == request['camera_location_cm']
        assert context['truck_location_cm'] == location
        assert context['source_bindings'][str(plan_path.resolve())] == sha(plan_path)
        rows[sid] = {**request, 'visual_and_numeric_QA_passed': True,
                     'production_plan_sha256': sha(plan_path), 'context': str(context_path),
                     'context_sha256': decision['context_sha256'], 'mask': context['inputs']['target_mask'],
                     'position': role}
    assert len({tuple(location) for location in locations.values()}) == 2
    chosen, coverage = {}, {}
    for role in locations:
        selected, distribution = choose({sid: row for sid, row in rows.items() if row['role'] == role})
        chosen.update({sid: rows[sid] for sid in selected})
        coverage[role] = {**distribution, 'n': len(selected), 'missing_to_12': 12 - len(selected)}
    result = {'frozen_before_optimization': True, 'final_attack_results_read': 0,
              'queue_sha256': sha(queue_path), 'technical_review_sha256': sha(args.review),
              'views': chosen, 'coverage': coverage, 'excluded': excluded,
              'technically_valid_reserve': sorted(set(rows) - set(chosen))}
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2)


if __name__ == '__main__':
    main()
