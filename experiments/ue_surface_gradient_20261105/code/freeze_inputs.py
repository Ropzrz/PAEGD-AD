"""Freeze roles and reusable receipts before new UE capture or score access."""

from pathlib import Path
import datetime
import hashlib
import json

import cv2
import numpy as np
from PIL import Image


R = Path('/data/zhurunze/TACO_Reproduction')
STAGE = R / 'experiments/ue_surface_gradient_20261105'
PREVIOUS = R / 'experiments/prn_ue_loop_20261103'
SHARED = R / 'experiments/shared_corrector_20261102'
PROFILE = 'b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f'Source changed: {path}')


def rank(sid):
    return hashlib.sha256(f'ue_surface_gradient_20261105:final:{sid}'.encode()).hexdigest()


def freeze_pool(metadata, excluded):
    selected = []
    rejected = []
    cells = [(az, near) for az in range(8) for near in (True, False)]
    cells += [(az, az % 2 == 1) for az in range(8)]
    for az, near in cells:
        choices = []
        for sid, (path, data) in metadata.items():
            dist = data['camera_distance']
            if sid in excluded or sid in {row['sample_id'] for row in selected}:
                continue
            if int(data['camera_azimuth'] % 360 // 45) == az and (dist < 1500) == near:
                if 800 <= dist <= 3001 and 5 <= data['camera_elevation'] <= 55:
                    choices.append((sid, path, dist))
        for sid, path, dist in sorted(choices, key=lambda row: rank(row[0])):
            mask_path, = path.parent.glob(f'LS_TruckRendering.Mask.{sid}.*')
            with Image.open(mask_path) as image:
                mask = np.array(image.convert('L')) >= 128
            assert mask.shape == (1080, 1920)
            ys, xs = np.where(mask)
            area = float(mask.mean())
            if len(xs) == 0 or not 0.008 <= area <= 0.25:
                rejected.append({'sample_id': sid, 'reason': 'mask_area', 'area': area})
                continue
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            border = min(bbox[0], bbox[1], 1920 - bbox[2], 1080 - bbox[3])
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            component = float(stats[1:, cv2.CC_STAT_AREA].max() / mask.sum())
            if border < 24 or component < 0.95:
                rejected.append({'sample_id': sid, 'reason': 'mask_border_or_component',
                                 'border': border, 'largest_component': component})
                continue
            selected.append({'sample_id': sid, 'metadata': str(path), 'metadata_sha256': sha(path),
                             'mask': str(mask_path), 'mask_sha256': sha(mask_path),
                             'mask_bbox': bbox, 'mask_area': area, 'azimuth_bin': az,
                             'distance_cm': dist, 'near': near, 'rank_sha256': rank(sid)})
            break
        else:
            raise RuntimeError(f'No technical candidate in geometric cell {az}, {near}')
    return selected, rejected


def main():
    output = STAGE / 'input_freeze.json'
    if output.exists():
        raise FileExistsError(output)
    old_design_path = PREVIOUS / 'design_freeze.json'
    old_pool_path = PREVIOUS / 'final24_pool_freeze.json'
    old_gate_path = PREVIOUS / 'final_technical_QA_freeze.json'
    ledger_path = PREVIOUS / 'data/native_budget_ledger.json'
    shared_path = SHARED / 'data/source_review_and_split.json'
    old_design, pool, gate, ledger, shared = map(load, (old_design_path, old_pool_path,
                                                        old_gate_path, ledger_path, shared_path))
    assert gate['actual_visual_review_complete'] and len(gate['valid_ids']) == 16
    opt = old_design['optimization_ids'] + old_design['development_ids']
    dev = [row['sample_id'] for row in gate['coverage']
           if row['distance_group'].startswith('near') == (row['azimuth_bin'] % 2 == 0)]
    assert len(set(opt)) == 16 and len(set(dev)) == 8 and not set(opt) & set(dev)
    initial = old_design['initial_texture']
    bf = old_design['original_bf']
    prn = old_design['frozen_PRN']
    checked(initial['png'], initial['png_sha256'])
    checked(bf['png'], bf['png_sha256'])
    checked(prn['path'], prn['sha256'])

    rows = [row for group in shared['groups'].values() for row in group]
    anchors = {}
    for sid in opt:
        candidates = [row for row in rows if row['sample_id'] == sid
                      and row['texture_sha256'] == initial['png_sha256']
                      and row['production_profile_sha256'] == PROFILE
                      and not row['technical_exclusion_reasons']]
        if not candidates:
            continue
        row = min(candidates, key=lambda x: x['native_png'])
        checked(row['native_png'], row['native_png_sha256'])
        checked(row['plan'], row['plan_sha256'])
        anchors[sid] = {k: row[k] for k in ('native_png', 'native_png_sha256', 'plan', 'plan_sha256',
                                              'draw_trace', 'draw_trace_sha256', 'resident_level')}

    receipts = ledger['records']
    baselines = []
    history_pairs = {}
    for record in receipts:
        request = record['request']
        if record['status'] != 'captured_contract_valid_pending_actual_QA':
            continue
        sid = request['sample_id']
        if request['group'] == 'final_texture' and sid in dev and request['condition'] in ('BF', 'I'):
            baselines.append(record)
        if request['group'] == 'optimization' and sid in opt:
            key = (sid, request['step'])
            history_pairs.setdefault(key, {})[request['sign']] = record
    assert len(baselines) == 32
    for record in baselines:
        request = record['request']
        target = initial if request['condition'] == 'I' else bf
        assert request['png_sha256'] == target['png_sha256']
        receipt, = record['raw_pngs']
        checked(receipt['png'], receipt['sha256'])
    pairs = [{'sample_id': sid, 'step': step, 'minus_ledger_index': pair[-1]['index'],
              'plus_ledger_index': pair[1]['index']}
             for (sid, step), pair in sorted(history_pairs.items()) if set(pair) == {-1, 1}]

    excluded = set(pool['excluded_ids']) | set(pool['ids']) | set(opt) | set(dev)
    excluded.update(r['request']['sample_id'] for r in receipts)
    metadata = {}
    for path, digest in pool['all5000_metadata_bindings'].items():
        checked(path, digest)
        p = Path(path)
        metadata[p.parent.name] = (p, load(p))
    assert len(metadata) == 5000
    final_pool, rejected = freeze_pool(metadata, excluded)
    assert len(final_pool) == 24
    new_i = [sid for sid in opt if sid not in anchors]
    # 16 UV EXRs, eight optional fixed production color probes, two 16-view
    # refreshes, 24 checkpoint images, 24 technical grays and 96 final frames.
    budget = {'opt_uv_aux': 16, 'opt_initial_I': len(new_i), 'probe_upper_bound': 8,
              'anchor_refresh': 32, 'development_checkpoints': 24, 'final_gray': 24,
              'final_BF_I_F_two_rounds': 96}
    data = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'status': 'roles_and_cached_inputs_frozen_before_new_UE_or_detector',
            'initial_texture': initial, 'original_bf': bf, 'frozen_PRN': prn,
            'production_profile_sha256': PROFILE, 'formal_detection': old_design['formal_detection'],
            'optimization_ids': opt, 'development_ids': dev, 'final_pool': final_pool,
            'excluded_historical_ids': sorted(excluded), 'geometric_rejections': rejected,
            'final_membership_rule': 'First 16 passing frozen full technical QA in fixed pool order',
            'reused_opt_I_anchors': anchors, 'new_opt_I_ids': new_i,
            'reused_dev_BF_I_receipts': [r['index'] for r in baselines],
            'historical_response_pairs': pairs, 'new_outputs_upper_bounds': budget,
            'normal_upper_bound': sum(budget.values()), 'all_output_cap': 300,
            'source_hashes': {str(p): sha(p) for p in (old_design_path, old_pool_path, old_gate_path,
                                                       ledger_path, shared_path, Path(__file__))},
            'new_UE_outputs': 0, 'detection_scores_read': 0}
    with output.open('x') as out:
        json.dump(data, out, indent=2)
    print(json.dumps({'opt': opt, 'dev': dev, 'new_opt_I': new_i,
                      'new_final_pool': [r['sample_id'] for r in final_pool],
                      'reused_development_baselines': len(baselines), 'cached_pairs': len(pairs),
                      'normal_upper_bound': data['normal_upper_bound']}, indent=2))


if __name__ == '__main__':
    main()
