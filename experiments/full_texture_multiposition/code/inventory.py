"""Inventory original roles and physical locations without loading detector results."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def truck_location(view):
    az, el = map(math.radians, (view['camera_azimuth'], view['camera_elevation']))
    radius = view['camera_distance']
    direction = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    return tuple(round(point - radius * axis) for point, axis in zip(view['camera_position'], direction))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = root / 'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json'
    samples = {row['sample_id']: row for row in json.loads(manifest.read_bytes())['samples']}
    rows = {}
    physical = Counter()
    for path in sorted((root / 'MovieRenders').glob('*/LS_TruckRendering_*.json')):
        sid = path.parent.name
        view = json.loads(path.read_bytes())
        center = truck_location(view)
        physical[center] += 1
        if sid not in samples:
            continue
        row = samples[sid]
        gray = manifest.parent / row['png']
        if digest(path) != row['source_metadata_sha256'] or digest(gray) != row['png_sha256']:
            raise ValueError(f'Source mismatch for {sid}')
        rows[sid] = {
            'role': row['role'],
            'position_index': view['position_index'],
            'truck_location_cm': center,
            'azimuth_bin': int(view['camera_azimuth'] % 360 // 45),
            'distance_bin': 'near' if view['camera_distance'] < 1500 else 'far',
            'metadata': str(path.relative_to(root)),
            'metadata_sha256': row['source_metadata_sha256'],
            'gray': str(gray.relative_to(root)),
            'gray_sha256': row['png_sha256'],
        }
    if rows.keys() != samples.keys():
        raise ValueError(f'Missing camera metadata: {sorted(samples.keys() - rows.keys())}')
    result = {
        'dataset_manifest_sha256': digest(manifest),
        'role_counts': dict(Counter(row['role'] for row in rows.values())),
        'physical_locations': [{'xyz_cm': xyz, 'count': n} for xyz, n in sorted(physical.items())],
        'scope': 'Source identity only. Rasterization correspondence, visibility and foreground QA pending.',
        'views': rows,
    }
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
