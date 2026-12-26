"""Recount actual PRN and UE exposures from each committed optimization chain."""
import argparse
from collections import Counter
from pathlib import Path

from plan_final_production import read, sha, write


def audit(folder, route, spec, execution_sha, schedule):
    commit = read(folder / 'commit.json')
    assert commit['step'] == len(schedule) == 4000
    counts = {'PRN': Counter(), 'UE': Counter()}
    checked_checkpoints = []
    anchors = {}
    for expected in reversed(schedule):
        step, views = expected['step'], expected['views']
        assert commit['step'] == step and commit['route'] == route and commit['execution_sha256'] == execution_sha
        observed = Counter((row['view'], row['domain']) for row in commit['evaluations'])
        required = Counter((sid, 'PRN') for sid in views)
        if route == 'B':
            required.update((sid, 'UE') for sid in views if sid in spec['anchor_ids'])
            assert commit['anchor_sha256']
            base = (step - 1) // 1000 * 1000
            assert anchors.setdefault(base, commit['anchor_sha256']) == commit['anchor_sha256']
        else:
            assert commit['anchor_sha256'] is None
        assert observed == required
        for sid, domain in observed:
            counts[domain][sid] += observed[sid, domain]
        if step % 1000 == 0:
            assert read(folder / f'checkpoint_{step:04d}.json') == commit
            for key, digest in (('state', 'state_sha256'), ('png', 'png_sha256'),
                                ('codec_entry', 'codec_entry_sha256')):
                assert sha(commit[key]) == commit[digest]
            checked_checkpoints.append({'step': step, 'png_sha256': commit['png_sha256']})
        previous = commit['previous_receipt']
        if step == 1:
            assert previous is None
        else:
            path = Path(previous['path']).resolve()
            assert path.is_relative_to(folder.resolve()) and sha(path) == previous['sha256']
            commit = read(path)
    return {'steps': len(schedule), 'exposures': {d: sum(c.values()) for d, c in counts.items()},
            'per_view': {d: dict(c) for d, c in counts.items()}, 'checkpoints': checked_checkpoints,
            'anchor_hash_by_segment': anchors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('execution', type=Path)
    parser.add_argument('route_A', type=Path)
    parser.add_argument('route_B', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    spec = read(args.execution)
    assert sha(spec['schedule']) == spec['schedule_sha256']
    schedule = read(spec['schedule'])
    execution_sha = sha(args.execution)
    result = {route: audit(folder, route, spec, execution_sha, schedule['schedule'])
              for route, folder in (('A', args.route_A), ('B', args.route_B))}
    assert result['A']['per_view']['PRN'] == result['B']['per_view']['PRN'] == schedule['exposures']
    assert result['A']['exposures']['PRN'] == result['B']['exposures']['PRN'] == 8000
    assert result['B']['exposures']['UE'] == schedule['B_UE_auxiliary_exposures']
    write(args.output, {'execution_sha256': execution_sha, 'routes': result,
                        'scope': 'Committed optimizer updates; abandoned attempts are retained separately.'})


if __name__ == '__main__':
    main()
