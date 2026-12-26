"""Compare one frozen PRN checkpoint with legacy and corrected UV inputs.

This is an input-mapping transfer diagnostic, not PRN training or an attack.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from audit_prn import (aggregate, check_image, crop_box, panel_image,
                       reconstruction_metrics, response_check, save_contact_sheet,
                       sha256, split_indices, tensor_image, write_json)


@torch.no_grad()
def compare_sample(sample, renderers, model, device):
    model.eval()
    model.requires_grad_(False)
    gray = sample['x_gray'].unsqueeze(0).to(device)
    depth = sample['x_d'].unsqueeze(0).to(device)
    check_image(gray, 'gray')
    check_image(depth, 'depth')
    texture = sample['texture'].unsqueeze(0).to(device)
    eye = sample['camera_params']['eye'].unsqueeze(0).to(device)
    at = sample['camera_params']['at'].unsqueeze(0).to(device)
    target = sample['x_ref'].to(device)
    mask = sample['mask'].to(device)
    images, metrics, alphas = {}, {}, {}
    for mode in ('legacy_clamp', 'repeat'):
        renderer = renderers[mode].eval()
        renderer.requires_grad_(False)
        raw, alpha = renderer(texture, eye, at, return_alpha=True)
        prediction = model(raw, gray, depth)
        metrics[mode] = reconstruction_metrics(raw[0], prediction[0], target, mask, alpha[0])
        images[mode] = (raw[0].cpu(), prediction[0].cpu())
        alphas[mode] = alpha[0].cpu()
    if float((alphas['legacy_clamp'] - alphas['repeat']).abs().max()) > 1e-6:
        raise ValueError('UV mode unexpectedly changes silhouette')
    return metrics, images, alphas['repeat']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('prn_weights_paperloss100_tmux/best.pt'))
    p.add_argument('--split-file', type=Path)
    p.add_argument('--movie-dir', type=Path, default=Path('MovieRenders'))
    p.add_argument('--texture-dir', type=Path, default=Path('images'))
    p.add_argument('--obj', type=Path, default=Path('Truck/Truck.obj'))
    p.add_argument('--indices', default='3681,4816,2774,4904,4386,3909,3941,4455')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--ue-units-per-obj-unit', type=float, default=100.)
    p.add_argument('--response-views', type=int, default=1)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if args.response_views < 1:
        raise ValueError('response-views must be positive')
    indices = [int(s) for s in args.indices.split(',') if s.strip()]
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('Supply distinct sample indices')
    args.split_file = args.split_file or args.checkpoint.parent / 'split_by_texture.json'
    args.output_dir = args.output_dir or Path('prn_uv_transfer') / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f'Requested {device}; available CUDA devices: {torch.cuda.device_count()}')
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    from dataset import TACODataset
    from prn_network import PRN
    from renderer import DifferentiableRenderer

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('config', {}).get('region_policy') == 'ue_addedcolor_reference_fixed_v1':
        raise ValueError('Region-adapted checkpoints require their material policy; use adapt_prn_regions.py reports')
    config = checkpoint.get('config', {})
    scale = config.get('ue_units_per_obj_unit', args.ue_units_per_obj_unit)
    if not math.isclose(float(scale), args.ue_units_per_obj_unit):
        raise ValueError('Requested scale differs from checkpoint scale')
    model = PRN().to(device).eval()
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=True)
    model.requires_grad_(False)
    checkpoint_meta = {k: checkpoint.get(k) for k in ('epoch', 'global_step', 'best_val_loss', 'config')}
    del checkpoint
    dataset = TACODataset(args.movie_dir, args.texture_dir, ue_units_per_obj_unit=args.ue_units_per_obj_unit)
    pools = split_indices(dataset.samples, json.loads(args.split_file.read_text(encoding='utf-8-sig')))
    membership = {index: name for name, pool in pools.items() for index in pool}
    if any(not 0 <= i < len(dataset) for i in indices):
        raise IndexError('Requested sample index is outside the dataset')
    first = dataset[indices[0]]
    renderers = {mode: DifferentiableRenderer(str(args.obj), device=device,
        image_size=tuple(first['x_ref'].shape[-2:]), ue_units_per_obj_unit=args.ue_units_per_obj_unit,
        uv_mode=mode).to(device).eval() for mode in ('legacy_clamp', 'repeat')}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ('crops', 'overviews', 'responses'):
        (args.output_dir / name).mkdir()
    summary = {'status': 'running', 'checkpoint': checkpoint_meta,
               'checkpoint_sha256': sha256(args.checkpoint), 'device': str(device),
               'torch': torch.__version__, 'precision': 'FP32; no autocast; CUDA TF32 disabled',
               'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               'sample_ids': [dataset.samples[i]['sample_id'] for i in indices],
               'known_quality_issue_ids': ['0599', '3500', '3975', '4804'],
               'errors': [], 'visual_review_required': True,
               'note': 'Same frozen checkpoint with two UV input modes. No optimization or checkpoint writes. '
                       'Low foreground MAE alone does not certify preservation of texture structure.'}
    rows, tiles, probes = [], [], []
    write_json(args.output_dir / 'summary.json', summary)
    for index in indices:
        sid = dataset.samples[index]['sample_id']
        print(f'[PRN input transfer] sample={sid}', flush=True)
        try:
            sample = dataset[index]
            metrics, images, alpha = compare_sample(sample, renderers, model, device)
            valid_alignment = metrics['repeat']['silhouette_iou'] >= .9 and sid not in summary['known_quality_issue_ids']
            row = {'sample_id': sid, 'dataset_index': index, 'split': membership[index],
                   'quality_eligible': valid_alignment,
                   'silhouette_iou': metrics['repeat']['silhouette_iou'],
                   'foreground_fraction': metrics['repeat']['foreground_fraction']}
            for mode in renderers:
                for key in ('raw_foreground_mae', 'prn_foreground_mae', 'prn_composited_l1'):
                    row[f'{mode}_{key}'] = metrics[mode][key]
            rows.append(row)
            binary = (sample['mask'] > .5).float()
            old = images['legacy_clamp'][1] * binary + sample['x_ref'] * (1 - binary)
            new = images['repeat'][1] * binary + sample['x_ref'] * (1 - binary)
            panels = [tensor_image(t) for t in (old, images['repeat'][0], new, sample['x_ref'])]
            labels = [f'PRN epoch {checkpoint_meta["epoch"]}: old UV', 'Corrected raw (no PRN)',
                      'Same PRN: repeat UV', 'UE reference']
            box = crop_box(sample['mask'], alpha)
            crops = [image.crop(box) for image in panels]
            panel_image(crops, labels, (512, 384)).save(args.output_dir / 'crops' / f'{sid}.png')
            h, w = sample['x_ref'].shape[-2:]
            panel_image(panels, labels, (640, round(640*h/w))).save(args.output_dir / 'overviews' / f'{sid}.png')
            tiles.append(panel_image(crops, [f'{sid}: old PRN', 'Repeat raw', 'Repeat PRN', 'UE'], (160, 160)))
            if valid_alignment and membership[index] == 'validation' and len(probes) < args.response_views:
                probes.append(index)
            print(f"  PRN foreground MAE: old={row['legacy_clamp_prn_foreground_mae']:.6f}, "
                  f"repeat={row['repeat_prn_foreground_mae']:.6f}", flush=True)
            del images, panels, crops
        except Exception as exc:
            summary['errors'].append({'stage': 'comparison', 'sample_id': sid, 'error': f'{type(exc).__name__}: {exc}'})
            print(f'  ERROR {exc}', flush=True)
        if rows:
            with (args.output_dir / 'metrics.csv').open('w', newline='', encoding='utf8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        write_json(args.output_dir / 'summary.json', summary)
    save_contact_sheet(args.output_dir / 'contact_sheet.png', tiles)
    summary['comparison'] = {}
    for split in ('train', 'validation'):
        eligible = [r for r in rows if r['split'] == split and r['quality_eligible']]
        summary['comparison'][split] = {}
        for mode in ('legacy_clamp', 'repeat'):
            standard_rows = [dict(foreground_fraction=r['foreground_fraction'], silhouette_iou=r['silhouette_iou'],
                raw_foreground_mae=r[f'{mode}_raw_foreground_mae'], prn_foreground_mae=r[f'{mode}_prn_foreground_mae'],
                raw_composited_l1=r[f'{mode}_raw_foreground_mae'] * r['foreground_fraction'],
                prn_composited_l1=r[f'{mode}_prn_composited_l1']) for r in eligible]
            summary['comparison'][split][mode] = aggregate(standard_rows)
    summary['responses'] = []
    if len(probes) < args.response_views:
        summary['errors'].append({'stage': 'response_selection', 'error': 'Not enough aligned validation samples'})
    else:
        for index in probes:
            sid = dataset.samples[index]['sample_id']
            print(f'[repeat UV + existing PRN gradient] sample={sid}', flush=True)
            try:
                response = response_check(dataset[index], renderers['repeat'], model, args.output_dir,
                                          device, dataset.texture_size, True, args.seed)
                summary['responses'].append(response)
                write_json(args.output_dir / 'responses' / f'{sid}.json', response)
            except Exception as exc:
                summary['errors'].append({'stage': 'response', 'sample_id': sid, 'error': f'{type(exc).__name__}: {exc}'})
    summary['technical_checks_passed'] = not summary['errors'] and len(summary['responses']) == args.response_views and all(
        r['responsive'] and r['gradient_check']['status'] == 'passed' for r in summary['responses'])
    summary['status'] = 'completed_with_errors' if summary['errors'] else 'completed'
    summary['next_action'] = 'review_repeat_prn_crops_before_attack' if summary['technical_checks_passed'] else 'resolve_technical_checks'
    write_json(args.output_dir / 'summary.json', summary)
    print('Report:', args.output_dir.resolve(), flush=True)
    if summary['errors']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
