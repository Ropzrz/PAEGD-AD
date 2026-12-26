"""Fit a fixed diagonal color Jacobian and verify held-out signed responses."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from freeze_inputs import R, STAGE, checked, load, sha

sys.path.insert(0, str(R / 'code'))
from surface_math import sample_visible
from ue_codec_client import decode_bc1


RIDGE = (1 / 255) ** 2
MIN_PIXELS = 1024


def image_delta(minus, plus, indices):
    rows = []
    for side in (minus, plus):
        checked(side['rgb'], side['rgb_sha256'])
        with Image.open(side['rgb']) as im:
            a = np.asarray(im.convert('RGB'))
            assert a.shape == (1080, 1920, 3)
            rows.append(torch.from_numpy(a.reshape(-1, 3)[indices].copy()).float() / 255)
    return rows


def encoded_tensor(side, encoded):
    info = encoded[side['encode_label']]
    checked(info['path'], info['sha256'])
    entry = load(info['path'])
    assert entry['png_sha256'] == side['texture_sha256']
    checked(entry['png'], entry['png_sha256'])
    checked(entry['response'], entry['response_sha256'])
    metadata = load(entry['response'])['metadata']
    assert metadata['encoder'] == 'UE5 Oodle Texture' and metadata['pixel_format'] == 'PF_DXT1'
    assert metadata['srgb'] and metadata['oodle_effort'] == 20 and metadata['oodle_rdo'] == 0
    mip = entry['mips'][side['level']]
    checked(mip['file'], mip['sha256'])
    return decode_bc1(Path(mip['file']).read_bytes(), mip['width'], mip['height'])


def moments(predictor, observed, selected):
    x, y = predictor[selected].double(), observed[selected].double()
    if not len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('Missing finite response support')
    return torch.stack((x.square().sum(0), (x * y).sum(0), y.square().sum(0))), len(x)


def response_moments(pair, surface, encoded, orientations):
    checked(surface['path'], surface['sha256'])
    with np.load(surface['path'], allow_pickle=False) as cache:
        indices = cache['indices']
        uv = torch.from_numpy(cache['uv'])
    assert len(indices) == len(uv) and len(indices) >= MIN_PIXELS
    minus, plus = pair['minus'], pair['plus']
    assert minus['level'] == plus['level']
    before, after = image_delta(minus, plus, indices)
    delta = after - before
    lo, hi = 4 / 255, 251 / 255
    dynamic = ((before > lo) & (before < hi) & (after > lo) & (after < hi)).all(dim=1)
    code_minus = encoded_tensor(minus, encoded)
    code_plus = encoded_tensor(plus, encoded)

    def difference(coords):
        return sample_visible(code_plus, coords) - sample_visible(code_minus, coords)

    actual = difference(uv)
    valid = dynamic & (actual.abs().amax(dim=1) >= 2 / 255)
    result, count = moments(actual, delta, valid)
    if count < MIN_PIXELS:
        raise ValueError(f'Insufficient color-response support on {pair["sample_id"]}')
    comparison = {}
    if orientations:
        for axis, name in enumerate(('flip_u', 'flip_v')):
            other = uv.clone()
            other[:, axis] = 1 - other[:, axis]
            comparison[name], _ = moments(difference(other), delta, valid)
    return result, count, comparison


def relative_sse(stats, gain):
    xx, xy, yy = stats
    if float(yy.sum()) <= 0:
        raise ValueError('Observed response has no signed signal')
    error = (yy - 2 * gain * xy + gain.square() * xx).sum()
    return float(error / yy.sum())


def measured_probe_pairs(receipt_list):
    probes = load(STAGE / 'color_probes/probe_freeze.json')
    rows = {}
    for file in receipt_list:
        record = load(file)
        request = record['request']
        sid, sign = request['sample_id'], request['condition']
        assert request['role'] == 'probe_upper_bound' and sid in probes['views'] and sign in ('minus', 'plus')
        assert record['texture_sha256'] == probes['textures'][sign]['sha256']
        row = rows.setdefault(sid, {})
        assert sign not in row
        row[sign] = {'texture_sha256': record['texture_sha256'], 'rgb': record['png'],
                     'rgb_sha256': record['png_sha256'], 'level': record['resident_level'],
                     'encode_label': 'probe_' + sign}
    assert set(rows) == set(probes['views']) and all(set(row) == {'minus', 'plus'} for row in rows.values())
    return [{'sample_id': sid, 'role': 'directional_probe', **rows[sid]} for sid in probes['views']]


def calibrate(encoded_path, surface_path, probe_receipts):
    frozen = load(STAGE / 'input_freeze.json')
    cached_path = STAGE / 'cached_response_pair_freeze.json'
    cached = load(cached_path)['rows']
    encoding = load(encoded_path)
    assert encoding['status'] == 'completed_fixed_response_encodes' and encoding['logical_requests'] == 50
    encoded = encoding['entries']
    surfaces = load(surface_path)
    assert surfaces['all16_numeric_and_visual_QA_passed'] and surfaces['ids'] == frozen['optimization_ids']
    for pair in cached:
        for sign in ('minus', 'plus'):
            side = pair[sign]
            checked(side['contract'], side['contract_sha256'])
            side['encode_label'] = f'{pair["sample_id"]}_{pair["step"]:04d}_{sign}'
    probes = measured_probe_pairs(probe_receipts)
    fit_stats = torch.zeros((3, 3), dtype=torch.float64)
    fit_count = 0
    rows = []
    validations = {'validation': [], 'directional_probe': []}
    mirrors = {'flip_u': [], 'flip_v': []}
    for pair in cached + probes:
        sid, role = pair['sample_id'], pair['role']
        value, count, other = response_moments(pair, surfaces['surfaces'][sid], encoded,
                                               orientations=role == 'directional_probe')
        if role == 'fit':
            fit_stats += value
            fit_count += count
        else:
            validations[role].append(value)
        for orientation, stat in other.items():
            mirrors[orientation].append(stat)
        rows.append(({'sample_id': sid, 'role': role, 'step': pair.get('step'), 'pixels': count}, value))

    raw = fit_stats[1] / (fit_stats[0] + RIDGE * fit_count)
    gain = raw.clamp(0, 2)
    errors = {role: relative_sse(torch.stack(group).sum(0), gain) for role, group in validations.items()}
    flipped = {name: relative_sse(torch.stack(group).sum(0), gain) for name, group in mirrors.items()}
    passed = (bool((raw > 0).all()) and errors['validation'] < 1 and errors['directional_probe'] < 1
              and all(errors['directional_probe'] < value for value in flipped.values()))
    return {'status': 'color_response_numeric_pass_pending_joint_visual_admission' if passed else 'color_response_failed',
            'passed': passed, 'fit_pixels': fit_count, 'ridge': RIDGE, 'unclipped_gain_RGB': raw.tolist(),
            'gain_RGB': gain.tolist(), 'relative_SSE_vs_zero_change': errors,
            'directional_probe_flipped_UV_relative_SSE': flipped,
            'rows': [{**row, 'relative_SSE_vs_zero_change': relative_sse(stats, gain)} for row, stats in rows],
            'source_bindings': {str(p): sha(p) for p in (cached_path, encoded_path, surface_path, *probe_receipts)},
            'source_sha256': sha(__file__), 'detector_calls': 0, 'new_native_images': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoded', required=True, type=Path)
    parser.add_argument('--visible-uv', required=True, type=Path)
    parser.add_argument('--probe-receipts', required=True, nargs=8, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    review = calibrate(args.encoded, args.visible_uv, args.probe_receipts)
    with args.output.open('x') as out:
        json.dump(review, out, indent=2)
    print(json.dumps({k: v for k, v in review.items() if k != 'rows'}, indent=2))
    raise SystemExit(0 if review['passed'] else 1)
