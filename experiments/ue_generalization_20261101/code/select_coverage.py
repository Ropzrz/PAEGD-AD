"""One geometry-only selection. Never opens RGB, detector or attack results."""
from pathlib import Path
import collections
import hashlib
import json
import math
import datetime
import numpy as np
from PIL import Image
import cv2

R = Path('/data/zhurunze/TACO_Reproduction')
B = R / 'experiments/ue_generalization_20261101'
OLD = R / 'experiments/ue_calibrated_20261031'
GRAY = R / 'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: json.loads(Path(p).read_text())


def save(name, value):
    path = B / name
    assert not path.exists(), 'Selection/inventory already exists; do not reroll'
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    assert not (B / 'split_freeze.json').exists()
    gray = load(GRAY)
    assert len(gray['samples']) == 313 and sha(GRAY) == '6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
    gray_rows = {row['sample_id']: row for row in gray['samples']}
    metadata = {}
    groups = collections.defaultdict(list)
    bindings = {}
    for p in sorted((R / 'MovieRenders').glob('*/LS_TruckRendering_*.json')):
        d = load(p)
        sid = p.parent.name
        az, el = map(math.radians, [d['camera_azimuth'], d['camera_elevation']])
        dist = d['camera_distance']
        offset = [dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)]
        center = [x - y for x, y in zip(d['camera_position'], offset)]
        groups[str(d['position_index'])].append(center)
        metadata[sid] = (p, d)
        bindings[str(p)] = sha(p)
    centers = np.array([center for values in groups.values() for center in values])
    inventory = {'status': 'completed_geometric_world_center_inventory',
                 'metadata_count': len(metadata), 'metadata_bindings': bindings,
                 'nominal_position_indices': {k: len(v) for k, v in groups.items()},
                 'inferred_orbit_center_formula': 'camera_position - distance*[cos(elev)*cos(az),cos(elev)*sin(az),sin(elev)]',
                 'center_mean_cm': centers.mean(0).tolist(), 'center_range_cm': np.ptp(centers, axis=0).tolist(),
                 'world_inventory': str(R / 'ue_transfer/ue_inventory.json'),
                 'world_inventory_sha256': sha(R / 'ue_transfer/ue_inventory.json'),
                 'position_index_is_not_independent_world_location': True,
                 'claim_scope': 'same fixed vehicle world position and scene, cross-camera only; not cross-position paper reproduction',
                 'RGB_reads': 0, 'detector_calls': 0, 'source_sha256': sha(__file__)}
    assert np.max(np.abs(centers - [2250, -12970, -20])) < .001
    save('evidence/coverage_inventory.json', inventory)
    original12 = load(OLD / 'config.json')['development_ids']
    historical = set(original12) | set(load(OLD / 'new_test_ids_freeze.json')['ids']) | {'1377', '4010', '0437', '4904', '3043', '4161', '0007', '3365', '2128', '1636'}
    plan_bindings = {}
    for p in (R / 'experiments').rglob('plan.json'):
        if B in p.parents:
            continue
        d = load(p)
        if isinstance(d, dict) and isinstance(d.get('jobs'), list):
            ids = {str(j['sample_id']) for j in d['jobs'] if isinstance(j, dict) and 'sample_id' in j}
            historical.update(ids)
            if ids:
                plan_bindings[str(p)] = {'sha256': sha(p), 'sample_ids': sorted(ids)}
    cache = {}
    rejections = {}

    def geometry(sid, test=False):
        if sid not in cache:
            p, d = metadata[sid]
            distance, elevation, azimuth = float(d['camera_distance']), float(d['camera_elevation']), float(d['camera_azimuth']) % 360
            # Dataset distance range is approximately 500--3000cm, not 5500cm.
            if not (800 <= distance <= 3001 and 5 <= elevation <= 55):
                return None
            masks = list(p.parent.glob('LS_TruckRendering.Mask.' + sid + '.*'))
            assert len(masks) == 1
            with Image.open(masks[0]) as image:
                mask = np.array(image.convert('L')) >= 128
            assert mask.shape == (1080, 1920)
            ys, xs = np.nonzero(mask)
            if not len(xs):
                rejections[sid] = 'empty_mask'
                return None
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            border = min(box[0], box[1], 1920 - box[2], 1080 - box[3])
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            largest = float(stats[1:, cv2.CC_STAT_AREA].max() / mask.sum())
            cache[sid] = {'sample_id': sid, 'azimuth_bin': int(azimuth // 45), 'azimuth': azimuth,
                          'distance_cm': distance, 'distance_bin': 'near_800_1500' if distance < 1500 else 'far_1500_3001',
                          'elevation': elevation, 'elevation_bin': 'low_5_25' if elevation < 25 else 'high_25_55',
                          'mask_bbox': box, 'mask_area_fraction': float(mask.mean()),
                          'image_size_bin': 'small_lt_004' if mask.mean() < .04 else 'large_ge_004',
                          'minimum_border_pixels': border, 'largest_component_fraction': largest,
                          'metadata': str(p), 'metadata_sha256': sha(p), 'mask': str(masks[0]), 'mask_sha256': sha(masks[0]),
                          'nominal_position_index': d['position_index'], 'world_scene_group': 'CityStreets_truck_2250_-12970_-20'}
        row = cache[sid]
        minimum_border = 24 if test else 16
        max_area = .25 if test else .4
        if not (.008 <= row['mask_area_fraction'] <= max_area and row['minimum_border_pixels'] >= minimum_border and row['largest_component_fraction'] >= .95):
            rejections[sid] = 'frozen_mask_visibility'
            return None
        return row

    def rank(role, sid):
        return hashlib.sha256(('ue_generalization_20261101:' + role + ':' + sid).encode()).hexdigest()

    chosen = set(original12)
    train = list(original12)
    additions = []
    eligible_gray = [sid for sid in sorted(gray_rows) if sid not in historical and geometry(sid)]
    # 16 additions explicitly span 8 azimuth sectors x 2 distance ranges.
    for az in range(8):
        for distance in ['near_800_1500', 'far_1500_3001']:
            candidates = [sid for sid in eligible_gray if sid not in chosen and geometry(sid)['azimuth_bin'] == az and geometry(sid)['distance_bin'] == distance]
            assert candidates, ('No frozen training geometry cell', az, distance)
            sid = min(candidates, key=lambda s: rank('train_grid', s))
            additions.append(sid); chosen.add(sid)

    def feature(sid):
        d = metadata[sid][1]
        az = math.radians(d['camera_azimuth'])
        return np.array([math.cos(az), math.sin(az), math.log(d['camera_distance'] / 1500), d['camera_elevation'] / 45])

    # Four further views maximize geometric distance from all currently selected training views.
    for _ in range(4):
        candidates = [s for s in eligible_gray if s not in chosen]
        sid = min(candidates, key=lambda s: (-min(float(np.linalg.norm(feature(s) - feature(t))) for t in chosen), rank('train_fill', s)))
        additions.append(sid); chosen.add(sid)
    train += additions
    validation = []
    for az in range(8):
        distance = ['near_800_1500', 'far_1500_3001'][az % 2]
        candidates = [sid for sid in eligible_gray if sid not in chosen and geometry(sid)['azimuth_bin'] == az and geometry(sid)['distance_bin'] == distance]
        assert candidates, ('No frozen validation geometry cell', az, distance)
        sid = min(candidates, key=lambda s: rank('validation', s))
        validation.append(sid); chosen.add(sid)
    test = []
    excluded = historical | set(gray_rows) | chosen
    for az in range(8):
        for distance in ['near_800_1500', 'far_1500_3001']:
            candidates = [sid for sid in metadata if sid not in excluded and sid not in test
                          and int((metadata[sid][1]['camera_azimuth'] % 360) // 45) == az
                          and ('near_800_1500' if metadata[sid][1]['camera_distance'] < 1500 else 'far_1500_3001') == distance]
            for sid in sorted(candidates, key=lambda s: rank('test', s)):
                if geometry(sid, test=True):
                    test.append(sid)
                    break
            else:
                raise RuntimeError('No valid independent test in frozen geometry cell ' + str((az, distance)))
    assert (len(train), len(validation), len(test)) == (32, 8, 16)
    assert len(set(train + validation + test)) == 56 and not set(test) & excluded
    rows = {}
    for role, ids in [('training', train), ('validation', validation), ('test', test)]:
        for sid in ids:
            row = geometry(sid, test=role == 'test')
            if sid in original12 and row is None:
                p, d = metadata[sid]
                mask = next(p.parent.glob('LS_TruckRendering.Mask.' + sid + '.*'))
                row = {'sample_id': sid, 'legacy12_visibility_exception_retained_without_new_filtering': True,
                       'metadata': str(p), 'metadata_sha256': sha(p), 'mask': str(mask), 'mask_sha256': sha(mask),
                       'azimuth': d['camera_azimuth'] % 360, 'elevation': d['camera_elevation'], 'distance_cm': d['camera_distance'],
                       'world_scene_group': 'CityStreets_truck_2250_-12970_-20'}
            rows[sid] = {**row, 'role': role, 'gray_source': gray_rows.get(sid), 'ranking_hash': rank(role, sid)}
    save('split_freeze.json', {'status': 'frozen_32_training_8_validation_16_independent_geometry_only',
         'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'training': train,
         'training_original12': original12, 'training_additional20': additions, 'validation': validation, 'test': test,
         'rows': rows, 'source_sha256': sha(__file__), 'gray_manifest_sha256': sha(GRAY),
         'historical_plan_bindings': plan_bindings, 'excluded_test_ids': sorted(excluded),
         'geometry_rejections': rejections, 'inventory_sha256': sha(B / 'evidence/coverage_inventory.json'),
         'test_RGB_reads': 0, 'all_RGB_reads': 0, 'detector_or_proxy_calls': 0,
         'test_input_gate': 'method and final PNG freeze, then gray-only correspondence review before independent images',
         'scope': inventory['claim_scope']})
    print(json.dumps({'training': train, 'validation': validation, 'test': test, 'all_RGB_reads': 0}))


if __name__ == '__main__':
    main()
