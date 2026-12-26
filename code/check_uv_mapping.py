"""Compare legacy clamped UVs and periodic UVs with existing UE captures.

No PRN or detector is loaded. Repeat mapping is a candidate to verify against
UE; it does not by itself identify UV channels, material transforms or slots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from audit_prn import crop_box, panel_image, tensor_image, write_json


def inspect_obj_uv(path: Path) -> dict:
    uvs = []
    faces = defaultdict(list)
    material = 'unassigned'
    missing = 0
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'vt':
                uvs.append([float(v) for v in fields[1:3]])
            elif fields[0] == 'usemtl':
                material = fields[1]
            elif fields[0] == 'f':
                ids = []
                for field in fields[1:]:
                    parts = field.split('/')
                    if len(parts) < 2 or not parts[1]:
                        missing += 1
                        ids = []
                        break
                    value = int(parts[1])
                    ids.append(value - 1 if value > 0 else len(uvs) + value)
                for k in range(1, len(ids) - 1):
                    faces[material].append([ids[0], ids[k], ids[k + 1]])
    values = np.asarray(uvs, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Missing or non-finite OBJ UVs')
    result = {'uv_count': len(values), 'min': values.min(0).tolist(), 'max': values.max(0).tolist(),
              'outside_unit_square_fraction': float(((values < 0) | (values > 1)).any(1).mean()),
              'faces_missing_uv': missing, 'materials': {}}
    for name, indices in faces.items():
        coords = values[np.asarray(indices)]
        span = np.ptp(coords[..., 0], axis=1)
        clamped_span = np.ptp(coords.clip(0, 1)[..., 0], axis=1)
        result['materials'][name] = {
            'triangles': len(indices), 'min': coords.min((0, 1)).tolist(), 'max': coords.max((0, 1)).tolist(),
            'outside_corner_fraction': float(((coords < 0) | (coords > 1)).any(-1).mean()),
            'u_collapsed_by_clamping_face_fraction': float(((span > 1e-6) & (clamped_span < 1e-6)).mean()),
        }
    return result


def alignment_overlay(reference, mask, alpha):
    pixels = np.array(tensor_image(reference), copy=True)
    for binary, color in ((mask[0].numpy() > 0.5, (255, 40, 40)),
                          (alpha[0].numpy() > 0.5, (40, 255, 40))):
        edge = binary.copy()
        edge[1:-1, 1:-1] &= ~(binary[:-2, 1:-1] & binary[2:, 1:-1]
                              & binary[1:-1, :-2] & binary[1:-1, 2:])
        pixels[edge] = color
    return Image.fromarray(pixels)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--movie-dir', type=Path, default=Path('MovieRenders'))
    p.add_argument('--texture-dir', type=Path, default=Path('images'))
    p.add_argument('--obj', type=Path, default=Path('Truck/Truck.obj'))
    p.add_argument('--indices', default='3681,4816,2774,4904,97,4386,4804,599')
    p.add_argument('--ue-units-per-obj-unit', type=float, default=100.0)
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    ids = [int(v) for v in args.indices.split(',') if v.strip()]
    if not ids:
        raise ValueError('No sample indices supplied')
    args.output_dir = args.output_dir or Path('uv_mapping_check') / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')
    if args.output_dir.exists():
        raise FileExistsError(f'Report already exists: {args.output_dir}')
    stats = inspect_obj_uv(args.obj)
    print('Original UV range:', stats['min'], stats['max'], flush=True)
    print('UVs outside [0,1]:', f"{stats['outside_unit_square_fraction']:.2%}", flush=True)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f'Requested {device}; available CUDA devices: {torch.cuda.device_count()}')
        torch.cuda.set_device(device)
    from dataset import TACODataset
    from renderer import DifferentiableRenderer

    dataset = TACODataset(args.movie_dir, args.texture_dir, ue_units_per_obj_unit=args.ue_units_per_obj_unit)
    for index in ids:
        if not 0 <= index < len(dataset):
            raise IndexError(f'Sample index outside dataset: {index}')
    first = dataset[ids[0]]
    renderers = {mode: DifferentiableRenderer(str(args.obj), device=device,
        image_size=tuple(first['x_ref'].shape[-2:]), ue_units_per_obj_unit=args.ue_units_per_obj_unit,
        uv_mode=mode).to(device).eval() for mode in ('legacy_clamp', 'repeat')}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'obj_uv_statistics': stats,
              'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'mesh_sha256': hashlib.sha256(args.obj.read_bytes()).hexdigest(), 'samples': [], 'errors': [],
              'note': 'No PRN weights loaded or changed. Confirm pattern geometry, not lighting/color accuracy. '
                      'Existing PRN was trained with legacy_clamp; do not silently switch its input mapping.'}
    write_json(args.output_dir / 'summary.json', report)
    for index in ids:
        sample = dataset[index]
        sid = sample['sample_id']
        try:
            with torch.no_grad():
                texture = sample['texture'].unsqueeze(0).to(device)
                eye = sample['camera_params']['eye'].unsqueeze(0).to(device)
                at = sample['camera_params']['at'].unsqueeze(0).to(device)
                images, alphas = {}, {}
                for mode, renderer in renderers.items():
                    image, alpha = renderer(texture, eye, at, return_alpha=True)
                    if not torch.isfinite(image).all():
                        raise ValueError(f'Non-finite render in {mode}')
                    images[mode], alphas[mode] = image[0].cpu(), alpha[0].cpu()
                alpha_diff = float((alphas['legacy_clamp'] - alphas['repeat']).abs().max())
                if alpha_diff > 1e-6:
                    raise RuntimeError('UV change unexpectedly changed silhouette; do not trust this comparison')
                mask = sample['mask'] > 0.5
                if not mask.any():
                    raise ValueError('Empty UE mask')
                pred = alphas['repeat'] > 0.5
                iou = float((pred & mask).sum()) / max(int((pred | mask).sum()), 1)
                box = crop_box(sample['mask'], alphas['repeat'])
                panels = [tensor_image(images['legacy_clamp']), tensor_image(images['repeat']), tensor_image(sample['x_ref'])]
                labels = ['Old: clamped UV', 'Candidate: repeat UV', 'UE reference']
                h, w = sample['x_ref'].shape[-2:]
                panel_image(panels, labels, (640, round(640 * h / w))).save(args.output_dir / f'{sid}_overview.png')
                panel_image([v.crop(box) for v in panels], labels, (512, 384)).save(args.output_dir / f'{sid}_crop.png')
                alignment_overlay(sample['x_ref'], sample['mask'], alphas['repeat']).save(args.output_dir / f'{sid}_alignment.png')
                row = {'sample_id': sid, 'silhouette_iou': iou, 'alpha_max_difference': alpha_diff,
                       'texture_id': sample['texture_id'], 'alignment_review': iou < 0.9}
                for mode in renderers:
                    row[f'{mode}_foreground_rgb_mae_not_acceptance_gate'] = float(
                        ((images[mode] - sample['x_ref']).abs() * mask).sum()) / (3 * int(mask.sum()))
                report['samples'].append(row)
                print(f'sample={sid} IoU={iou:.4f} alpha_difference={alpha_diff:.1g} saved={sid}_crop.png', flush=True)
        except Exception as exc:
            report['errors'].append({'sample_id': sid, 'error': f'{type(exc).__name__}: {exc}'})
            print(f'sample={sid} ERROR {exc}', flush=True)
        write_json(args.output_dir / 'summary.json', report)
    report['status'] = 'completed_with_errors' if report['errors'] else 'completed'
    write_json(args.output_dir / 'summary.json', report)
    print('Report:', args.output_dir.resolve(), flush=True)
    if report['errors']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
