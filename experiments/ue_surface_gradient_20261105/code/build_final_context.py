"""Build test-only camera geometry from production neutral grays, without scoring."""

import argparse
import json
import os
from pathlib import Path
import sys

from freeze_inputs import R, STAGE, checked, load, sha


def admitted_grays(frozen):
    ledger = load(STAGE / 'production_attempts.json')
    rows = {}
    for attempt in ledger:
        if attempt['request']['role'] != 'final_gray' or attempt['status'] != 'contract_valid_pending_visual_QA':
            continue
        folder = Path(attempt['folder'])
        receipt = folder / 'production_receipt.json'
        row = load(receipt)
        sid = row['sample_id']
        assert sid not in rows and row['request'] == attempt['request']
        checked(folder / 'plan.json', row['plan_sha256'])
        checked(row['png'], row['png_sha256'])
        rows[sid] = {'image': row, 'receipt': str(receipt), 'receipt_sha256': sha(receipt)}
    assert set(rows) <= {row['sample_id'] for row in frozen['final_pool']}
    return rows


def build(output, gpu):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['chosen']['uuid']
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F

    sys.path[:0] = [str(R / 'code'), str(R / 'experiments/survival_anchor_20261030/code')]
    from attack_lit_gray_texture import letterbox_tensor
    from dataset import TACODataset
    from frozen_context import context
    from renderer import DifferentiableRenderer

    frozen = load(STAGE / 'input_freeze.json')
    gray = admitted_grays(frozen)
    if len(gray) < 16:
        raise ValueError('Fewer than sixteen valid candidate gray captures')
    output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    obj = R / 'Truck/Truck.obj'
    mapping = R / 'material_alignment/verified_mapping.json'
    renderer = DifferentiableRenderer(obj, device='cuda:0', image_size=(1080, 1920),
                                      ue_units_per_obj_unit=100., uv_mode='repeat',
                                      material_mapping=mapping).cuda().eval().requires_grad_(False)
    reader = TACODataset.__new__(TACODataset)
    reader.movie_dir = R / 'MovieRenders'
    reader.dtd_raw_dir = R / 'images'
    reader.texture_size = 512
    reader.ue_units_per_obj_unit = 100.
    results = {}
    with torch.inference_mode():
        for view in frozen['final_pool']:
            sid = view['sample_id']
            if sid not in gray:
                continue
            meta = Path(view['metadata'])
            checked(meta, view['metadata_sha256'])
            info = load(meta)
            source = gray[sid]
            frame = source['image']
            files = {key: reader._resolve_pass_file(meta.parent, name, sid) for key, name in
                     (('x_ref', 'rgb'), ('x_d', 'Depth'), ('mask', 'Mask'))}
            checked(files['mask'], view['mask_sha256'])
            files['x_gray'] = Path(frame['png'])
            texture = reader._resolve_texture(info['texture_id'])
            reader.samples = [{'sample_id': sid, 'json_path': meta, 'info': info, 'files': files,
                               'texture_path': texture}]
            sample = reader[0]
            geometry = context(renderer, sample)
            alpha = geometry['alpha'] > .5
            target = sample['mask'][None].cuda() > .5
            edit = geometry['region'] > .5
            iou = float((alpha & target).sum() / (alpha | target).sum().clamp_min(1))
            outside = int((edit & ~target).sum())
            edit_count = int(edit.sum())
            camera_cache = {'gray': letterbox_tensor(sample['x_gray'][None], 640),
                            'depth': letterbox_tensor(sample['x_d'][None], 640).repeat(1, 3, 1, 1),
                            'editable': F.pad(F.interpolate(edit.float().cpu(), size=(360, 640), mode='nearest'),
                                              (0, 0, 140, 140)),
                            'reference': letterbox_tensor(sample['x_ref'][None], 640)}
            cf, gf = output / f'{sid}_camera.pt', output / f'{sid}_geometry.pt'
            torch.save(camera_cache, cf)
            torch.save({key: value.cpu() for key, value in geometry.items()}, gf)
            with Image.open(files['x_d']) as image:
                depth = np.asarray(image.convert('L'))
            em = edit.squeeze().cpu().numpy()
            inputs = {key: {'path': str(path), 'sha256': sha(path)} for key, path in
                      (('metadata', meta), ('reference', files['x_ref']), ('depth', files['x_d']),
                       ('target_mask', files['mask']), ('gray', files['x_gray']))}
            results[sid] = {'sample_id': sid, 'inputs': inputs, 'camera_cache': str(cf),
                            'camera_cache_sha256': sha(cf), 'geometry': str(gf), 'geometry_sha256': sha(gf),
                            'resident_level': frame['resident_level'], 'geometry_iou': iou,
                            'editable_outside_original_mask': outside, 'editable_pixels': edit_count,
                            'numeric_geometry_gate_passed': iou >= .9 and outside == 0 and edit_count > 0,
                            'depth_foreground_diagnostic': {'cutoff': 150,
                                'editable_fraction': float(((depth < 150) & em).sum() / max(edit_count, 1)),
                                'not_ground_truth_or_automatic_QA_decision': True},
                            'gray_receipt': source['receipt'], 'gray_receipt_sha256': source['receipt_sha256']}
    result = {'status': 'technical_contexts_pending_actual_review',
              'pool_ids': [row['sample_id'] for row in frozen['final_pool']], 'rows': results,
              'actual_visual_review_complete': False, 'final_attack_results_read': 0,
              'detector_or_PRN_calls': 0, 'gpu': gpu['chosen'],
              'source_bindings': {str(p): sha(p) for p in (obj, mapping, Path(__file__), STAGE / 'input_freeze.json')}}
    with (STAGE / 'pool_context_manifest.json').open('x') as out:
        json.dump(result, out, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gpu-preflight', required=True, type=Path)
    args = parser.parse_args()
    build(args.output, load(args.gpu_preflight))
