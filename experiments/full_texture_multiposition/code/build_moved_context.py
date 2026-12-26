"""Build a78 context from one moved view's actual gray, depth and stencil mask."""
import argparse
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('gray_receipt', type=Path)
    parser.add_argument('geometry_receipt', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root / 'code'), str(root / 'experiments/survival_anchor_20261030/code')]
    from bind_original_training import checked, coverage, sha
    from dataset import TACODataset
    from frozen_context import context
    from renderer import DifferentiableRenderer
    from PIL import Image
    import torch

    plan = read(args.plan)
    row = plan['stage_request']
    sid = row['view_id']
    gray = read(args.gray_receipt)
    auxiliary = read(args.geometry_receipt)
    assert gray['view_id'] == auxiliary['sample_id'] == sid
    assert gray['status'] == 'native_contract_pass_pending_visual_and_truck_QA'
    assert auxiliary['status'] == 'geometry_capture_pending_QA'
    assert gray['camera_location_cm'] == row['camera_location_cm']
    job, = plan['jobs']
    auxiliary_request_path = args.geometry_receipt.parent / 'request.json'
    auxiliary_request = read(auxiliary_request_path)
    assert auxiliary_request['sample_id'] == sid and auxiliary_request['mode'] == 'capture'
    assert auxiliary_request['manifest_sha256'] == job['manifest_sha256']
    checked(job['manifest'], job['manifest_sha256'])
    metadata = root / row['source_metadata']
    checked(metadata, row['source_metadata_sha256'])
    gray_path = Path(gray['png'])
    checked(gray_path, gray['sha256'])
    files = {}
    for entry in auxiliary['files']:
        path = Path(entry['path'])
        checked(path, entry['sha256'])
        kind = path.name.split('.')[0]
        assert kind in ('Depth', 'Mask') and kind not in files
        files[kind] = path
    assert set(files) == {'Depth', 'Mask'}
    for path in (gray_path, *files.values()):
        with Image.open(path) as image:
            assert image.size == (1920, 1080)
            image.verify()
    info = {**read(metadata), 'camera_position': row['camera_location_cm'],
            'camera_rotation': row['camera_rotation'], 'moved_position_role': row['role']}
    reader = TACODataset.__new__(TACODataset)
    reader.movie_dir = root / 'MovieRenders'
    reader.dtd_raw_dir = root / 'images'
    reader.texture_size = 512
    reader.ue_units_per_obj_unit = 100.
    reader.samples = [{'sample_id': sid, 'json_path': metadata, 'info': info,
                       'files': {'x_ref': gray_path, 'x_gray': gray_path,
                                 'mask': files['Mask'], 'x_d': files['Depth']},
                       'texture_path': reader._resolve_texture(info['texture_id'])}]
    sample = reader[0]
    device = args.device
    obj, mapping = root / 'Truck/Truck.obj', root / 'material_alignment/verified_mapping.json'
    renderer = DifferentiableRenderer(obj, device=device, image_size=(1080, 1920),
                                      ue_units_per_obj_unit=100., uv_mode='repeat',
                                      material_mapping=mapping).to(device).eval()
    with torch.inference_mode():
        geometry = {key: value.cpu() for key, value in context(renderer, sample).items()}
    target = sample['mask'][None] > .5
    alpha, edit = geometry['alpha'] > .5, geometry['region'] > .5
    iou = float((alpha & target).sum() / (alpha | target).sum().clamp_min(1))
    outside = int((edit & ~target).sum())
    edit_count = int(edit.sum())
    args.output.mkdir(exist_ok=False)
    geometry_path = args.output / 'geometry.pt'
    torch.save(geometry, geometry_path)
    moved_metadata = args.output / 'metadata.json'
    moved_metadata.write_text(json.dumps(info, indent=2))
    inputs = {
        'metadata': moved_metadata,
        'gray': gray_path,
        'reference': gray_path,
        'depth': files['Depth'],
        'target_mask': files['Mask'],
    }
    record = {**row, 'sample_id': sid, 'inputs': {key: {'path': str(path), 'sha256': sha(path)}
                                                 for key, path in inputs.items()},
              'geometry': str(geometry_path), 'geometry_sha256': sha(geometry_path),
              'geometry_iou': iou, 'editable_pixels': edit_count, 'editable_outside_target': outside,
              'numeric_QA_passed': iou >= .9 and outside == 0 and edit_count >= 1024,
              'actual_visual_QA_complete': False, 'resident_level': gray['resident_level'],
              'editable_uv_histogram_8x8': coverage(geometry) if edit_count else [0] * 64,
              'reference_policy': 'Production neutral RGB supplies fixed-region pixels for moved views.',
              'source_bindings': {str(path): sha(path) for path in
                                  (args.plan, args.gray_receipt, args.geometry_receipt, auxiliary_request_path,
                                   obj, mapping, Path(__file__))}}
    (args.output / 'context.json').write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
