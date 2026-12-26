"""Build one geometry-only camera pool for the three moved positions."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    roles_path = args.stage / 'position_roles_provisional.json'
    inventory = args.stage / 'source_inventory.json'
    history_path = args.root / 'experiments/ue_surface_gradient_20261105/input_freeze.json'
    history = load(history_path)
    excluded = set(load(inventory)['views'])
    for name in ('excluded_historical_ids', 'optimization_ids', 'development_ids'):
        excluded.update(history[name])
    excluded.update(row['sample_id'] for row in history['final_pool'])
    t02 = history_path.parent / 'independent_T02/attempt_01/final_technical_QA_freeze.json'
    excluded.update(load(t02)['valid_ids'])
    cells = defaultdict(list)
    for path in sorted((args.root / 'MovieRenders').glob('*/LS_TruckRendering_*.json')):
        sid = path.parent.name
        if sid in excluded:
            continue
        view = load(path)
        distance = view['camera_distance']
        if not (850 <= distance <= 2800 and 8 <= view['camera_elevation'] <= 42):
            continue
        cell = (int(view['camera_azimuth'] % 360 // 45), distance < 1500)
        cells[cell].append((sid, path, view))

    rows, used = [], set()
    for role, pose in load(roles_path)['positions'].items():
        for azimuth in range(8):
            for near in (True, False):
                if role == 'train_new' and azimuth in (1, 3, 5, 7) and near == (azimuth in (1, 5)):
                    continue
                candidates = sorted(cells[azimuth, near], key=lambda row: hashlib.sha256(
                    f'full_texture_multiposition:{role}:{row[0]}'.encode()).hexdigest())
                sid, path, view = next(row for row in candidates if row[0] not in used)
                used.add(sid)
                rows.append({
                    'view_id': f'{role}_{sid}',
                    'source_camera_id': sid,
                    'source_metadata': str(path.relative_to(args.root)),
                    'source_metadata_sha256': sha(path),
                    'role': role,
                    'azimuth_bin': azimuth,
                    'distance_bin': 'near' if near else 'far',
                    'truck_location_cm': pose['truck_location_cm'],
                    'camera_location_cm': [x + d for x, d in zip(view['camera_position'], pose['offset_cm'])],
                    'camera_rotation': view['camera_rotation'],
                    'camera_fov': 90.0,
                })
    result = {'status': 'geometry_pool_before_native_QA',
              'source_hashes': {p.name: sha(p) for p in (roles_path, inventory, history_path, t02)},
              'rows': rows}
    with (args.stage / 'moved_view_plan.json').open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
