"""One proxy shortlist per route, then one choice using the fixed UE development views."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluate_pairs import present


STEPS = (1000, 2000, 3000, 4000)
ROUTES = ('A', 'B')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def bind_rows(rows, ids, texture_sha):
    assert set(rows) == set(ids)
    for sid, row in rows.items():
        assert row['view_id'] == sid and row['texture_sha256'] == texture_sha
    return rows


def outcomes(ids, baseline, prediction, domains):
    scores = {}
    for endpoint in ('vehicle', 'region'):
        eligible = [sid for sid in ids if all(present(baseline['BF'][d][sid], endpoint) for d in domains)]
        init = {sid for sid in eligible if all(not present(baseline['I'][d][sid], endpoint) for d in domains)}
        final = {sid for sid in eligible if all(not present(prediction[d][sid], endpoint) for d in domains)}
        scores[endpoint] = {'BF_denominator': eligible, 'cleared': sorted(final),
                            'added': sorted(final - init), 'lost': sorted(init - final),
                            'retained': sorted(final & init), 'net': len(final) - len(init)}
    return scores


def rank(result, step, route):
    vehicle, region = result['vehicle'], result['region']
    return (-len(vehicle['cleared']), -len(region['cleared']), -vehicle['net'], -region['net'],
            -len(vehicle['retained']), -len(region['retained']), step, route)


def baselines(data, ids, domains):
    return {
        condition: {d: bind_rows(data['baselines'][condition][d], ids,
                                 data['baseline_texture_sha256'][condition]) for d in domains}
        for condition in ('BF', 'I')
    }


def shortlist(data):
    ids = data['development_ids']
    baseline = baselines(data, ids, ('PRN',))
    indexed = {}
    for row in data['candidates']:
        key = row['route'], row['step']
        assert key not in indexed and key[0] in ROUTES and key[1] in STEPS
        assert sha(row['png']) == row['png_sha256']
        proxy = bind_rows(row['PRN'], ids, row['png_sha256'])
        result = outcomes(ids, baseline, {'PRN': proxy}, ('PRN',))
        indexed[key] = {**row, 'proxy_outcomes': result,
                        'proxy_rank': rank(result, row['step'], row['route'])}
    assert set(indexed) == {(route, step) for route in ROUTES for step in STEPS}
    return {'mode': 'proxy_shortlist', 'development_ids': ids,
            'choices': {route: min((row for (r, _), row in indexed.items() if r == route),
                                   key=lambda row: row['proxy_rank']) for route in ROUTES},
            'all_proxy_ranks': [{k: row[k] for k in ('route', 'step', 'png_sha256', 'proxy_outcomes', 'proxy_rank')}
                                for row in indexed.values()]}


def final(data, proposal):
    ids = data['development_ids']
    assert proposal['mode'] == 'proxy_shortlist' and proposal['development_ids'] == ids
    baseline = baselines(data, ids, ('PRN', 'UE'))
    choices = {}
    for route in ROUTES:
        row = proposal['choices'][route]
        assert sha(row['png']) == row['png_sha256']
        native = bind_rows(data['UE_shortlisted'][route], ids, row['png_sha256'])
        result = outcomes(ids, baseline, {'PRN': row['PRN'], 'UE': native}, ('PRN', 'UE'))
        choices[route] = {'route': route, 'step': row['step'], 'png': row['png'],
                          'png_sha256': row['png_sha256'], 'dual_outcomes': result,
                          'dual_rank': rank(result, row['step'], route)}
    selected = min(choices.values(), key=lambda row: row['dual_rank'])
    return {'mode': 'final_texture_selection', 'development_ids': ids, 'choices': choices,
            'selected': selected, 'F_png_sha256': selected['png_sha256'],
            'A_proxy_choice': {k: proposal['choices']['A'][k] for k in ('step', 'png_sha256', 'proxy_outcomes')}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--shortlist', type=Path)
    args = parser.parse_args()
    data = read(args.inputs)
    assert data['role'] == 'fixed_development_only'
    ids = data['development_ids']
    assert len(ids) == len(set(ids)) == 8
    if args.shortlist:
        assert sha(args.shortlist) == data['shortlist_sha256']
        result = final(data, read(args.shortlist))
    else:
        result = shortlist(data)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump({**result, 'input_sha256': sha(args.inputs)}, stream, indent=2)


if __name__ == '__main__':
    main()
