"""Bind reviewed original-position geometry and measure editable UV coverage."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(stream)


def _digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Hash mismatch: {path}')


def coverage(geometry):
    editable = geometry['region'].squeeze().bool()
    uv = geometry['uv'].squeeze(0)[editable][:, 0, :]
    if not len(uv) or not torch.isfinite(uv).all():
        raise ValueError('Missing finite editable UVs')
    side = 8
    bins = (uv.remainder(1) * side).long().clamp(0, side - 1)
    return torch.bincount(bins[:, 1] * side + bins[:, 0], minlength=side**2).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    experiments = args.root / 'experiments'
    prior = experiments / 'shared_corrector_20261102'
    stage = experiments / 'full_texture_multiposition'
    inventory = stage / 'source_inventory.json'
    original = prior / 'data/original_anchor_manifest.json'
    review = prior / 'data/original_anchor_actual_QA.json'
    independent = prior / 'data/original_anchor_independent_review.json'
    cache = prior / 'original_anchor_cache_20261102_023638_UTC/manifest.json'
    history = experiments / 'ue_surface_gradient_20261105/input_freeze.json'
    t02 = history.parent / 'independent_T02/attempt_01/final_technical_QA_freeze.json'
    roles = load(inventory)['views']
    original_rows = {row['sample_id']: row for row in load(original)['rows']}
    qa = load(review)
    check = load(independent)
    checked(original, check['original_input_manifest_sha256'])
    checked(cache, check['original_anchor_manifest_sha256'])
    checked(cache, qa['source_anchor_manifest_sha256'])
    assert qa['actual_visual_review_complete'] and not qa['decision_uses_detector_scores']
    assert set(original_rows) == {sid for sid, row in roles.items() if row['role'] == 'train'}
    reviewed = {row['sample_id'] for sheet in qa['sheets'] for row in sheet['source_bindings']}
    assert reviewed == set(original_rows)
    history_data = load(history)
    labels = defaultdict(list)
    for key in ('optimization_ids', 'development_ids', 'excluded_historical_ids'):
        for sid in history_data[key]:
            labels[sid].append(key)
    for sid in load(t02)['valid_ids']:
        labels[sid].append('T02_final')
    held_for_development = set(history_data['development_ids'])
    rows, excluded = {}, {}
    for row in load(cache)['rows']:
        sid = row['sample_id']
        assert sid in original_rows and row['original_PRN_role'] == 'train'
        if sid in qa['technical_quarantine'] or sid in held_for_development:
            excluded[sid] = qa['technical_quarantine'].get(sid, 'reserved for fixed development')
            continue
        assert row['geometry_iou'] >= 0.9
        checked(row['geometry'], row['geometry_sha256'])
        inputs = original_rows[sid]['inputs']
        for item in inputs.values():
            checked(item['path'], item['sha256'])
        assert inputs['gray']['sha256'] == roles[sid]['gray_sha256']
        assert inputs['metadata']['sha256'] == roles[sid]['metadata_sha256']
        geometry = torch.load(row['geometry'], map_location='cpu', weights_only=True)
        rows[sid] = {**roles[sid], 'inputs': inputs, 'geometry': row['geometry'],
                     'geometry_sha256': row['geometry_sha256'], 'geometry_iou': row['geometry_iou'],
                     'editable_uv_histogram_8x8': coverage(geometry), 'history': labels[sid]}
    assert rows.keys() | excluded.keys() == original_rows.keys()
    counts = Counter((r['azimuth_bin'], r['distance_bin']) for r in rows.values())
    result = {'status': 'reviewed_original_position_inputs_bound',
              'sources': {str(path): sha(path) for path in (inventory, original, review, independent, cache, history, t02)},
              'rows': rows, 'excluded': excluded,
              'cell_counts': [{'azimuth_bin': a, 'distance_bin': d, 'count': n}
                              for (a, d), n in sorted(counts.items())],
              'development_ids': history_data['development_ids'],
              'residency': 'Historical geometry only. Attack mip is bound separately.'}
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
