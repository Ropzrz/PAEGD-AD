"""Select fixed cached color-response pairs using capture identity and chronology."""

import json
from pathlib import Path

from freeze_inputs import PREVIOUS, STAGE, checked, load, sha


def describe(record):
    request = record['request']
    folder = Path(record['folder'])
    png, = record['raw_pngs']
    checked(png['png'], png['sha256'])
    checked(request['png'], request['png_sha256'])
    contract_file = folder / 'stage_contract_review.json'
    row, = load(contract_file)['rows']
    assert row['sample_id'] == request['sample_id'] and row['texture_sha256'] == request['png_sha256']
    assert row['png'] == png['png'] and row['png_sha256'] == png['sha256']
    return {'texture': request['png'], 'texture_sha256': request['png_sha256'],
            'rgb': row['png'], 'rgb_sha256': row['png_sha256'], 'level': row['resident_level'],
            'contract': str(contract_file), 'contract_sha256': sha(contract_file)}


def main():
    inputs = STAGE / 'input_freeze.json'
    frozen = load(inputs)
    ledger = PREVIOUS / 'data/native_budget_ledger.json'
    checked(ledger, frozen['source_hashes'][str(ledger)])
    by_index = {row['index']: row for row in load(ledger)['records']}
    rows = []
    for sid in frozen['optimization_ids'][:8]:
        ordered = sorted((p for p in frozen['historical_response_pairs'] if p['sample_id'] == sid),
                         key=lambda p: p['step'])
        assert len(ordered) >= 3
        for index, pair in enumerate(ordered[:3]):
            minus = describe(by_index[pair['minus_ledger_index']])
            plus = describe(by_index[pair['plus_ledger_index']])
            assert minus['level'] == plus['level']
            rows.append({'sample_id': sid, 'step': pair['step'],
                         'role': 'fit' if index < 2 else 'validation',
                         'minus': minus, 'plus': plus})
    result = {'input_freeze_sha256': sha(inputs), 'source_ledger_sha256': sha(ledger),
              'source_sha256': sha(__file__), 'rows': rows, 'fit_pairs': 16, 'validation_pairs': 8,
              'logical_texture_encodes_required': 48, 'new_native_images': 0, 'scores_read': 0}
    with (STAGE / 'cached_response_pair_freeze.json').open('x') as out:
        json.dump(result, out, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
