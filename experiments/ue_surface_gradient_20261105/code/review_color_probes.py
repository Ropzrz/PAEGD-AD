"""Record actual production probe correspondence alongside numeric response QA."""

import argparse
import importlib.util
import json
from pathlib import Path

from calibrate_response import measured_probe_pairs
from freeze_inputs import PREVIOUS, STAGE, checked, load, sha


def panels(receipts, output):
    pairs = measured_probe_pairs(receipts)
    source = PREVIOUS / 'code/make_pool_QA_panels.py'
    spec = importlib.util.spec_from_file_location('color_probe_panels_private', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output.mkdir(exist_ok=False)
    by_view = {row['sample_id']: [(sign, row[sign]['rgb']) for sign in ('minus', 'plus')] for row in pairs}
    for row in pairs:
        for sign in ('minus', 'plus'):
            checked(row[sign]['rgb'], row[sign]['rgb_sha256'])
    sheets = module.panels(output / 'pairs', list(by_view), by_view)
    record = {'panels': sheets, 'receipt_bindings': {str(p): sha(p) for p in receipts},
              'actual_review_complete': False, 'source_sha256': sha(__file__)}
    with (output / 'panel_manifest.json').open('x') as out:
        json.dump(record, out, indent=2)


def record(manifest, observations):
    color = STAGE / 'color_response_review.json'
    assert load(color)['passed']
    source, review = load(manifest), load(observations)
    assert review['panel_manifest_sha256'] == sha(manifest)
    bindings = {str(manifest): sha(manifest), str(observations): sha(observations), **source['receipt_bindings']}
    expected = set()
    image_count = 0
    for sheet in source['panels']:
        checked(sheet['panel'], sheet['sha256'])
        bindings[sheet['panel']] = sheet['sha256']
        for sid, files in sheet['source_images'].items():
            assert sid not in expected and len(files) == 2
            expected.add(sid)
            note = review['rows'][sid]
            assert note['viewed_full_frame_and_ROI'] and note['render_correspondence_passed'] and note['note'].strip()
            assert note['panel_sha256'] == sheet['sha256']
            for file in files:
                checked(file['png'], file['sha256'])
                bindings[file['png']] = file['sha256']
                image_count += 1
    assert len(expected) == 4 and set(review['rows']) == expected and image_count == 8
    for path, digest in bindings.items():
        checked(path, digest)
    with (STAGE / 'color_probe_actual_review.json').open('x') as out:
        json.dump({'all_eight_probe_images_actually_reviewed': True, 'views': sorted(expected),
                   'color_response_sha256': sha(color), 'source_bindings': bindings,
                   'source_sha256': sha(__file__), 'observations': review['rows']}, out, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('panels')
    create.add_argument('--receipts', type=Path, nargs=8, required=True)
    create.add_argument('--output', type=Path, required=True)
    review = sub.add_parser('record-actual-review')
    review.add_argument('--manifest', type=Path, required=True)
    review.add_argument('--observations', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'panels':
        panels(args.receipts, args.output)
    else:
        record(args.manifest, args.observations)
