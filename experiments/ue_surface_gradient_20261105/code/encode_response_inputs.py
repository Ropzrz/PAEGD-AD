"""Encode only the predeclared cached response pairs and two color probes."""

import argparse
import json
from pathlib import Path

from freeze_inputs import STAGE, checked, load, sha
from run_aux_capture import idle_gpu, save
from surface_codec import CodecSession


def planned_inputs():
    pairs = load(STAGE / 'cached_response_pair_freeze.json')
    probes = load(STAGE / 'color_probes/probe_freeze.json')
    order = []
    for row in pairs['rows']:
        for sign in ('minus', 'plus'):
            source = row[sign]
            order.append({'label': f'{row["sample_id"]}_{row["step"]:04d}_{sign}',
                          'png': source['texture'], 'sha256': source['texture_sha256']})
    for sign in probes['sign_order']:
        order.append({'label': 'probe_' + sign, **probes['textures'][sign]})
    assert len(order) == 50 and len({row['label'] for row in order}) == 50
    for row in order:
        checked(row['png'], row['sha256'])
    return order


def run(folder):
    order = planned_inputs()
    folder.mkdir(exist_ok=False)
    entry_dir = folder / 'entries'
    entry_dir.mkdir()
    save(folder / 'encode_plan.json', {'requests': order, 'count': len(order),
                                        'input_pair_freeze_sha256': sha(STAGE / 'cached_response_pair_freeze.json'),
                                        'probe_freeze_sha256': sha(STAGE / 'color_probes/probe_freeze.json')})
    gpu = idle_gpu(folder)
    worker = CodecSession(folder / 'codec', len(order), gpu=gpu)
    try:
        entries = {}
        for row in order:
            path = entry_dir / (row['label'] + '.json')
            encoded = worker.encode(Path(row['png']), path)
            assert encoded['png_sha256'] == row['sha256']
            entries[row['label']] = {'path': str(path), 'sha256': sha(path)}
        worker.completed()
    except BaseException:
        worker.abort()
        raise
    result = {'status': 'completed_fixed_response_encodes', 'entries': entries, 'logical_requests': len(order),
              'new_native_images': 0, 'encode_plan_sha256': sha(folder / 'encode_plan.json')}
    save(folder / 'encoded_entries.json', result)
    print(json.dumps({'logical_requests': len(entries), 'new_native_images': 0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-inputs-only', action='store_true')
    args = parser.parse_args()
    if args.check_inputs_only:
        inputs = planned_inputs()
        print(json.dumps({'logical_requests_planned': len(inputs),
                          'unique_texture_pngs': len({row['sha256'] for row in inputs})}))
    else:
        if args.output is None or args.output.resolve().parent != STAGE:
            parser.error('Specify an output folder inside the active stage')
        run(args.output)
