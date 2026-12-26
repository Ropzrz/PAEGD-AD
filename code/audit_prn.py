"""Read-only PRN acceptance checks; writes reports, never updates model weights.

Examples and metric definitions are in PRN_ACCEPTANCE.md. Dependencies are the
same as training; PyTorch3D is imported only when executing the real audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import statistics
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('prn_weights_paperloss100_tmux/best.pt'))
    p.add_argument('--split-file', type=Path, help='default: checkpoint sibling split_by_texture.json')
    p.add_argument('--movie-dir', type=Path, default=Path('MovieRenders'))
    p.add_argument('--texture-dir', type=Path, default=Path('images'))
    p.add_argument('--obj', type=Path, default=Path('Truck/Truck.obj'))
    p.add_argument('--output-dir', type=Path, help='must be a new directory; default: timestamped prn_acceptance directory')
    p.add_argument('--device', default='auto')
    p.add_argument('--ue-units-per-obj-unit', type=float, default=100.0)
    p.add_argument('--texture-size', type=int, default=512)
    p.add_argument('--validation-samples', type=int, default=24)
    p.add_argument('--training-samples', type=int, default=8)
    p.add_argument('--response-views', type=int, default=3)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--known-outliers', default='3500,3975')
    p.add_argument('--gradient-offload', action=argparse.BooleanOptionalAction, default=True,
                   help='on CUDA, offload tensors saved for backward to CPU to reduce GPU memory')
    return p.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def split_indices(samples: list[dict], manifest: dict) -> dict[str, list[int]]:
    train_list = manifest['train_texture_ids']
    val_list = manifest['validation_texture_ids']
    train, val = set(map(str, train_list)), set(map(str, val_list))
    if len(train) != len(train_list) or len(val) != len(val_list):
        raise ValueError('Duplicate texture IDs in split manifest')
    if train & val:
        raise ValueError('Texture leakage: training and validation IDs overlap')
    observed = {str(s['info']['texture_id']) for s in samples}
    if observed != train | val:
        raise ValueError('Dataset textures differ from saved split; do not regenerate the training split. '
                         f'Not in manifest: {len(observed - (train | val))}; absent from dataset: {len((train | val) - observed)}')
    return {
        'train': [i for i, s in enumerate(samples) if str(s['info']['texture_id']) in train],
        'validation': [i for i, s in enumerate(samples) if str(s['info']['texture_id']) in val],
    }


def select_views(samples: list[dict], candidates: list[int], count: int, seed: int) -> list[int]:
    """Seeded farthest-point coverage of distance/elevation/circular azimuth.

    Prefer unused textures when possible. No image loading or model scores are
    used to choose samples, so selection cannot cherry-pick reconstruction.
    """
    if count < 1 or count > len(candidates):
        raise ValueError(f'Requested {count} views from {len(candidates)} candidates')
    order = sorted(candidates)
    random.Random(seed).shuffle(order)
    values = np.asarray([[float(samples[i]['info'][k]) for k in
                          ('camera_distance', 'camera_elevation', 'camera_azimuth')] for i in order])
    if not np.isfinite(values).all():
        raise ValueError('Non-finite camera metadata')
    linear = values[:, :2]
    linear = (linear - linear.min(0)) / np.maximum(np.ptp(linear, axis=0), 1e-9)
    angle = np.deg2rad(values[:, 2])
    features = np.column_stack((linear, 0.5 * np.cos(angle), 0.5 * np.sin(angle)))
    textures = [str(samples[i]['info']['texture_id']) for i in order]
    selected, used = [], set()
    distances = np.full(len(order), np.inf)
    available = np.ones(len(order), dtype=bool)
    for _ in range(count):
        fresh = available & np.asarray([t not in used for t in textures])
        eligible = fresh if fresh.any() else available
        choice = int(np.argmax(np.where(eligible, distances, -1.0)))
        selected.append(order[choice])
        used.add(textures[choice])
        available[choice] = False
        distances = np.minimum(distances, ((features - features[choice]) ** 2).sum(1))
    return selected


def check_image(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f'Non-finite {name}')


def reconstruction_metrics(raw: torch.Tensor, prediction: torch.Tensor,
                           target: torch.Tensor, mask: torch.Tensor, alpha: torch.Tensor) -> dict:
    if raw.shape != target.shape or prediction.shape != target.shape or target.ndim != 3 or target.shape[0] != 3:
        raise ValueError('Expected matching RGB tensors with shape [3,H,W]')
    if mask.shape != (1, *target.shape[-2:]) or alpha.shape != mask.shape:
        raise ValueError('Mask and alpha must have shape [1,H,W]')
    for t, name in ((raw, 'raw'), (prediction, 'prediction'), (target, 'target'), (mask, 'mask'), (alpha, 'alpha')):
        check_image(t, name)
    foreground = mask > 0.5
    pixels = int(foreground.sum())
    if pixels == 0:
        raise ValueError('Empty UE foreground mask')
    weight = foreground.to(target.dtype)
    fraction = pixels / foreground.numel()
    result: dict[str, Any] = {'foreground_pixels': pixels, 'foreground_fraction': fraction}
    for name, image in (('raw', raw), ('prn', prediction)):
        error_sum = ((image - target).abs() * weight).sum().double().item()
        result[f'{name}_foreground_mae'] = error_sum / (3 * pixels)
        result[f'{name}_composited_l1'] = error_sum / target.numel()
    denom = result['raw_foreground_mae']
    result['foreground_improvement_fraction'] = (1 - result['prn_foreground_mae'] / denom) if denom > 0 else None
    bias = (((prediction - target) * weight).sum((1, 2)) / pixels).tolist()
    result.update({f'prn_bias_{c}': float(v) for c, v in zip('rgb', bias)})
    predicted_mask = alpha > 0.5
    union = int((predicted_mask | foreground).sum())
    result['silhouette_iou'] = int((predicted_mask & foreground).sum()) / max(union, 1)
    return result


def tensor_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray(np.rint(array * 255).astype(np.uint8))


def crop_box(mask: torch.Tensor, alpha: torch.Tensor) -> tuple[int, int, int, int]:
    ys, xs = torch.where(((mask > 0.5) | (alpha > 0.5))[0].cpu())
    if not xs.numel():
        raise ValueError('Empty crop mask')
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    margin = max(8, round(0.08 * max(x2 - x1, y2 - y1)))
    h, w = mask.shape[-2:]
    return max(0, x1 - margin), max(0, y1 - margin), min(w, x2 + margin), min(h, y2 + margin)


def panel_image(images: list[Image.Image], labels: list[str], size: tuple[int, int]) -> Image.Image:
    canvas = Image.new('RGB', (size[0] * len(images), size[1] + 26), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for i, (image, label) in enumerate(zip(images, labels)):
        fitted = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
        canvas.paste(fitted, (i * size[0] + (size[0] - fitted.width) // 2,
                              26 + (size[1] - fitted.height) // 2))
        draw.text((i * size[0] + 5, 6), label, fill='white')
    return canvas


def save_reconstruction(output: Path, name: str, sample: dict, raw: torch.Tensor,
                        prediction: torch.Tensor, alpha: torch.Tensor, epoch: Any) -> Image.Image:
    reference, mask = sample['x_ref'], sample['mask']
    binary = (mask > 0.5).to(prediction.dtype)
    composite = prediction * binary + reference * (1 - binary)
    images = [tensor_image(t) for t in (raw, prediction, composite, reference)]
    labels = ['Raw render', f'PRN epoch {epoch}', 'PRN + UE background', 'UE reference']
    size = (640, max(1, round(640 * reference.shape[-2] / reference.shape[-1])))
    panel_image(images, labels, size).save(output / 'overviews' / f'{name}.png')
    box = crop_box(mask, alpha)
    cropped = [image.crop(box) for image in images]
    panel_image(cropped, labels, (512, 384)).save(output / 'crops' / f'{name}.png')
    return panel_image([cropped[i] for i in (0, 2, 3)],
                       [f'{name} raw', 'PRN composite', 'UE'], (160, 160))


def save_contact_sheet(path: Path, tiles: list[Image.Image]) -> None:
    if not tiles:
        return
    w, h = tiles[0].size
    cols = min(3, len(tiles))
    canvas = Image.new('RGB', (cols * w, math.ceil(len(tiles) / cols) * h), (24, 24, 24))
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i % cols) * w, (i // cols) * h))
    canvas.save(path)


def texture_patterns(size: int, device: torch.device) -> dict[str, torch.Tensor]:
    def color(rgb: tuple[float, float, float]) -> torch.Tensor:
        return torch.tensor(rgb, device=device).view(1, 3, 1, 1).expand(1, 3, size, size).contiguous()
    y, x = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing='ij')
    checker = (((x // max(1, size // 8)) + (y // max(1, size // 8))) % 2).float()
    return {'black': color((0., 0., 0.)), 'white': color((1., 1., 1.)),
            'red': color((1., 0., 0.)), 'green': color((0., 1., 0.)),
            'checker': checker.view(1, 1, size, size).expand(1, 3, size, size).contiguous()}


def directional_gradient_check(forward: Callable[[torch.Tensor], torch.Tensor],
                               base: torch.Tensor, mask: torch.Tensor, offload: bool) -> dict:
    """Check the texture -> renderer -> PRN directional derivative in FP32.

    The direction follows the gradient to avoid random-direction cancellation.
    The caller supplies an interior-valued texture for central differences.
    This checks computational differentiation, not correspondence with UE.
    """
    foreground = mask > 0.5
    pixels = int(foreground.sum())
    if pixels == 0:
        raise ValueError('Empty gradient-check mask')
    weights = torch.tensor([0.3, 0.5, 0.2], device=base.device).view(1, 3, 1, 1)
    region = foreground.to(base.dtype).unsqueeze(0)

    def objective(texture: torch.Tensor) -> torch.Tensor:
        value = forward(texture)
        check_image(value, 'gradient-check output')
        return (value * weights * region).sum() / pixels

    texture = base.detach().clone().requires_grad_(True)
    context = torch.autograd.graph.save_on_cpu(pin_memory=False) if offload and base.is_cuda else nullcontext()
    with torch.enable_grad():
        with context:
            scalar = objective(texture)
        gradient, = torch.autograd.grad(scalar, texture)
    finite = bool(torch.isfinite(gradient).all())
    maximum = float(gradient.abs().max()) if finite else None
    record: dict[str, Any] = {
        'objective': 'foreground weighted RGB mean (0.3R + 0.5G + 0.2B)',
        'base_texture_min': float(base.min()), 'base_texture_max': float(base.max()),
        'base_texture_mean': float(base.mean()), 'gradient_finite': finite,
        'gradient_max_abs': maximum,
        'gradient_l2': float(gradient.norm()) if finite else None,
        'gradient_nonzero': finite and maximum > 0,
        'finite_difference_rtol': 0.1, 'finite_difference_atol': 1e-5,
        'cpu_saved_tensor_offload': bool(offload and base.is_cuda),
    }
    if not record['gradient_nonzero']:
        record.update(status='failed', finite_differences=[])
        return record
    direction = (gradient.detach() / maximum).detach()
    analytic = float((gradient.double() * direction.double()).sum())
    del gradient, scalar, texture
    checks = []
    with torch.no_grad():
        for epsilon in (0.01, 0.003, 0.001, 0.0003):
            plus, minus = float(objective(base + epsilon * direction)), float(objective(base - epsilon * direction))
            fd = (plus - minus) / (2 * epsilon)
            absolute = abs(fd - analytic)
            relative = absolute / max(abs(fd), abs(analytic), 1e-8)
            checks.append({'epsilon': epsilon, 'autograd_directional': analytic,
                           'finite_difference': fd, 'absolute_error': absolute,
                           'relative_error': relative,
                           'within_tolerance': math.isclose(fd, analytic, rel_tol=0.1, abs_tol=1e-5)})
    # Tiny scalar derivatives cannot be meaningfully verified in FP32.
    status = 'inconclusive_small_derivative' if abs(analytic) < 1e-7 else (
        'passed' if any(c['within_tolerance'] for c in checks) else 'failed')
    record.update(status=status, finite_differences=checks)
    return record


def response_check(sample: dict, renderer: Any, model: Any, output: Path,
                   device: torch.device, texture_size: int, offload: bool, seed: int = 2026) -> dict:
    sample_id = sample['sample_id']
    eye = sample['camera_params']['eye'].unsqueeze(0).to(device)
    at = sample['camera_params']['at'].unsqueeze(0).to(device)
    gray = sample['x_gray'].unsqueeze(0).to(device)
    depth = sample['x_d'].unsqueeze(0).to(device)
    mask = sample['mask'].to(device)
    if not (mask > 0.5).any():
        raise ValueError('Empty response mask')

    def forward(texture: torch.Tensor) -> torch.Tensor:
        return model(renderer(texture, eye, at), gray, depth)

    patterns = texture_patterns(texture_size, device)
    outputs, raws, pairs = {}, {}, []
    with torch.no_grad():
        for name, texture in patterns.items():
            raw = renderer(texture, eye, at)
            prediction = model(raw, gray, depth)
            check_image(prediction, f'{name} response')
            check_image(raw, f'{name} raw response')
            raws[name], outputs[name] = raw[0].cpu(), prediction[0].cpu()
        weight = (sample['mask'] > 0.5).float()
        denominator = 3 * int(weight.sum())
        box = crop_box(sample['mask'], sample['mask'])
        images, labels = [], []
        for name in patterns:
            images.extend([tensor_image(raws[name]).crop(box), tensor_image(outputs[name]).crop(box)])
            labels.extend([f'{name}: raw', f'{name}: PRN'])
        # Two columns per pattern; do not compare these outputs with the old UE
        # reference because there is no matching UE ground truth for new textures.
        rows = [panel_image(images[i:i+2], labels[i:i+2], (384, 256)) for i in range(0, len(images), 2)]
        canvas = Image.new('RGB', (rows[0].width, sum(r.height for r in rows)), (24, 24, 24))
        top = 0
        for row in rows:
            canvas.paste(row, (0, top))
            top += row.height
        canvas.save(output / 'responses' / f'{sample_id}.png')
        for a, b in (('black', 'white'), ('red', 'green')):
            raw_delta = float(((raws[a] - raws[b]).abs() * weight).sum()) / denominator
            prn_delta = float(((outputs[a] - outputs[b]).abs() * weight).sum()) / denominator
            pairs.append({'pair': f'{a}_vs_{b}', 'raw_foreground_delta': raw_delta,
                          'prn_foreground_delta': prn_delta,
                          'response_gain': prn_delta / raw_delta if raw_delta > 1e-8 else None})
    del outputs, raws, patterns, images, rows
    # Break max-pooling ties from a perfectly uniform input. Keep the probe
    # near middle gray, far from texture clipping boundaries.
    generator = torch.Generator().manual_seed(seed + int(sample_id))
    base = (0.48 + 0.04 * torch.rand((1, 3, texture_size, texture_size), generator=generator)).to(device)
    gradient = directional_gradient_check(forward, base, mask, offload)
    responsive = any(p['raw_foreground_delta'] > 1e-4 and p['prn_foreground_delta'] > 1e-4 for p in pairs)
    weak = not any(p['response_gain'] is not None and p['response_gain'] >= 0.05 for p in pairs)
    return {'sample_id': sample_id, 'pairs': pairs, 'responsive': responsive, 'weak_response_warning': weak,
            'gradient_check': gradient, 'gradient_texture_seed': seed + int(sample_id),
            'note': 'Response textures have no matched UE ground truth; changes alone do not prove rendering accuracy.'}


def aggregate(rows: list[dict]) -> dict:
    fields = ('foreground_fraction', 'raw_foreground_mae', 'prn_foreground_mae',
              'raw_composited_l1', 'prn_composited_l1', 'silhouette_iou')
    result: dict[str, Any] = {'count': len(rows)}
    if not rows:
        return result
    for field in fields:
        values = [float(r[field]) for r in rows]
        result[field] = {'mean': statistics.mean(values), 'median': statistics.median(values),
                         'min': min(values), 'max': max(values)}
    result['prn_better_than_raw_count'] = sum(r['prn_foreground_mae'] < r['raw_foreground_mae'] for r in rows)
    return result


def run_checks(args: argparse.Namespace, dataset: Any, renderer: Any, model: Any,
               checkpoint_metadata: dict, output: Path, provenance: dict) -> dict:
    """Dependency-injected runner, also used by CPU integration tests."""
    device = torch.device(args.device)
    model.eval()
    model.requires_grad_(False)
    renderer.eval()
    renderer.requires_grad_(False)
    manifest = json.loads(args.split_file.read_text(encoding='utf-8-sig'))
    pools = split_indices(dataset.samples, manifest)
    selected = {
        'train': select_views(dataset.samples, pools['train'], args.training_samples, args.seed),
        'validation': select_views(dataset.samples, pools['validation'], args.validation_samples, args.seed + 1),
    }
    known = {str(int(s)) for s in args.known_outliers.split(',') if s.strip()}
    split_of = {i: split_name for split_name, indices in pools.items() for i in indices}
    representative = set(selected['train'] + selected['validation'])
    diagnostic = [i for i, s in enumerate(dataset.samples)
                  if str(int(s['sample_id'])) in known and i not in representative]
    rows, errors, tiles = [], [], {'train': [], 'validation': []}
    summary: dict[str, Any] = {
        'status': 'running', 'checkpoint': checkpoint_metadata, 'provenance': provenance,
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'selection_method': 'Seeded farthest-point distance/elevation/circular-azimuth coverage; prefer unique textures.',
        'dataset_split_counts': {k: len(v) for k, v in pools.items()},
        'selected_sample_ids': {k: [dataset.samples[i]['sample_id'] for i in v] for k, v in selected.items()},
        'known_alignment_outlier_ids': sorted(known),
        'diagnostic_extra_ids': [dataset.samples[i]['sample_id'] for i in diagnostic],
        'metric_definitions': {
            'foreground': 'UE mask > 0.5, identical to the current training threshold',
            'foreground_mae': 'sum(|image-reference|*foreground)/(3*foreground_pixels)',
            'composited_l1': 'sum(|image-reference|*foreground)/(3*height*width)',
            'aggregation': 'Mean/median of per-image metrics, not pooled-pixel averages.',
            'response_thresholds': 'Engineering diagnostics only: delta floor 1e-4; gain <0.05 warns of weak response.',
        },
        'visual_review_required': True, 'errors': errors,
        'limitations': ['A small selected subset is not a full validation-set evaluation.',
                       'One physical truck location does not measure cross-location generalization.',
                       'Gradient checks verify this computational model, not physical/UE gradient accuracy.',
                       'No YOLO attack or matching UE renders of synthetic textures are performed.'],
    }
    for subdir in ('overviews', 'crops', 'responses'):
        (output / subdir).mkdir()
    write_json(output / 'summary.json', summary)
    schedule = selected['validation'] + selected['train'] + diagnostic
    for number, index in enumerate(schedule, 1):
        sample_id = dataset.samples[index]['sample_id']
        split_name = split_of[index]
        print(f'[{number}/{len(schedule)}] {split_name} sample={sample_id}', flush=True)
        raw = alpha = prediction = gray = depth = None
        failed = False
        try:
            sample = dataset[index]
            with torch.no_grad():
                gray = sample['x_gray'].unsqueeze(0).to(device)
                depth = sample['x_d'].unsqueeze(0).to(device)
                check_image(gray, 'gray input')
                check_image(depth, 'depth input')
                raw, alpha = renderer(sample['texture'].unsqueeze(0).to(device),
                                      sample['camera_params']['eye'].unsqueeze(0).to(device),
                                      sample['camera_params']['at'].unsqueeze(0).to(device), return_alpha=True)
                prediction = model(raw, gray, depth)
                metrics = reconstruction_metrics(raw[0], prediction[0], sample['x_ref'].to(device),
                                                  sample['mask'].to(device), alpha[0])
                row = {'sample_id': sample_id, 'dataset_index': index, 'split': split_name,
                       'selection_role': 'representative' if index in representative else 'known_outlier_extra',
                       'known_alignment_outlier': str(int(sample_id)) in known,
                       'texture_id': sample['texture_id'],
                       **{k: dataset.samples[index]['info'][k] for k in
                          ('position_index', 'camera_distance', 'camera_azimuth', 'camera_elevation')}, **metrics}
                tile = save_reconstruction(output, f'{split_name}_{sample_id}', sample,
                                           raw[0].cpu(), prediction[0].cpu(), alpha[0].cpu(), checkpoint_metadata.get('epoch'))
                if index in representative:
                    tiles[split_name].append(tile)
                rows.append(row)
                print(f"  foreground MAE raw={metrics['raw_foreground_mae']:.6f} PRN={metrics['prn_foreground_mae']:.6f} "
                      f"coverage={metrics['foreground_fraction']:.3f} IoU={metrics['silhouette_iou']:.4f}", flush=True)
        except Exception as exc:
            failed = True
            errors.append({'stage': 'reconstruction', 'sample_id': sample_id,
                           'selection_role': 'representative' if index in representative else 'known_outlier_extra',
                           'error': f'{type(exc).__name__}: {exc}'})
            print(f'  ERROR: {exc}', flush=True)
        finally:
            del raw, alpha, prediction, gray, depth
            if failed and device.type == 'cuda':
                torch.cuda.empty_cache()
        if rows:
            with (output / 'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        summary['reconstruction_completed'] = len(rows)
        write_json(output / 'summary.json', summary)
    for split_name in selected:
        save_contact_sheet(output / f'{split_name}_contact_sheet.png', tiles[split_name])
    summary['reconstruction'] = {}
    for split_name in selected:
        primary = [r for r in rows if r['split'] == split_name and r['selection_role'] == 'representative']
        summary['reconstruction'][split_name] = aggregate(primary)
        summary['reconstruction'][f'{split_name}_unflagged'] = aggregate([r for r in primary if not r['known_alignment_outlier']])
    summary['known_alignment_outliers'] = [r for r in rows if r['known_alignment_outlier']]
    eligible = [r['dataset_index'] for r in rows if r['split'] == 'validation'
                and r['selection_role'] == 'representative' and not r['known_alignment_outlier']]
    responses = []
    if len(eligible) < args.response_views:
        errors.append({'stage': 'response_selection', 'error': 'Not enough successful unflagged validation views'})
    else:
        views = select_views(dataset.samples, eligible, args.response_views, args.seed + 2)
        summary['response_sample_ids'] = [dataset.samples[i]['sample_id'] for i in views]
        for index in views:
            sample_id = dataset.samples[index]['sample_id']
            print(f'[response + gradient] sample={sample_id} (FP32, no model updates)', flush=True)
            try:
                response = response_check(dataset[index], renderer, model, output, device,
                                          args.texture_size, args.gradient_offload, args.seed)
                responses.append(response)
                write_json(output / 'responses' / f'{sample_id}.json', response)
                print(f"  responsive={response['responsive']} gradient={response['gradient_check']['status']}", flush=True)
            except Exception as exc:
                errors.append({'stage': 'response', 'sample_id': sample_id, 'error': f'{type(exc).__name__}: {exc}'})
                print(f'  ERROR: {exc}', flush=True)
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            summary['responses'] = responses
            write_json(output / 'summary.json', summary)
    summary['responses'] = responses
    technical = (not errors and len(responses) == args.response_views and all(
        r['responsive'] and r['gradient_check']['status'] == 'passed' for r in responses))
    validation = summary['reconstruction']['validation_unflagged']
    improved = validation['count'] > 0 and validation['prn_foreground_mae']['median'] < validation['raw_foreground_mae']['median']
    weak = any(r['weak_response_warning'] for r in responses)
    summary['alignment_review_sample_ids'] = [r['sample_id'] for r in rows
        if r['selection_role'] == 'representative' and not r['known_alignment_outlier'] and r['silhouette_iou'] < 0.9]
    summary['alignment_review_note'] = 'IoU <0.9 is an engineering review flag, not a paper acceptance threshold.'
    summary['technical_checks_passed'] = technical
    summary['status'] = 'completed_with_errors' if errors else 'completed'
    summary['recommendation'] = ('resolve_technical_checks' if not technical else
                                 'review_reconstruction_before_attack' if not improved or weak or summary['alignment_review_sample_ids'] else
                                 'review_images_then_small_attack')
    summary['recommendation_note'] = 'No automatic paper-fidelity certification. Review truck crops for color, detail and texture preservation; verify later textures in UE.'
    write_json(output / 'summary.json', summary)
    print(f"Report: {output.resolve()}\nRecommendation: {summary['recommendation']}", flush=True)
    return summary


def main() -> None:
    args = parse_args()
    if min(args.validation_samples, args.training_samples, args.response_views, args.texture_size) < 1:
        raise ValueError('Sample counts and texture size must be positive')
    if args.response_views > args.validation_samples:
        raise ValueError('response-views must not exceed validation-samples')
    if not math.isfinite(args.ue_units_per_obj_unit) or args.ue_units_per_obj_unit <= 0:
        raise ValueError('Unit scale must be finite and positive')
    args.device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f'Requested {device}; available CUDA device count: {torch.cuda.device_count()}')
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.split_file = args.split_file or args.checkpoint.parent / 'split_by_texture.json'
    args.output_dir = args.output_dir or Path('prn_acceptance') / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')
    if args.output_dir.exists():
        raise FileExistsError(f'Output directory already exists: {args.output_dir}; choose a new directory')
    # Imports are lazy so --help and CPU helper tests do not require PyTorch3D.
    from dataset import TACODataset
    from prn_network import PRN
    from renderer import DifferentiableRenderer

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('config', {}).get('region_policy') == 'ue_addedcolor_reference_fixed_v1':
        raise ValueError('Use adapt_prn_regions.py reports for region-adapted checkpoints; legacy acceptance does not apply its material policy')
    config = checkpoint.get('config', {})
    saved_scale = config.get('ue_units_per_obj_unit')
    if saved_scale is not None and not math.isclose(float(saved_scale), args.ue_units_per_obj_unit):
        raise ValueError(f'Checkpoint scale={saved_scale}, requested scale={args.ue_units_per_obj_unit}')
    state = checkpoint.get('model_state_dict', checkpoint)
    model = PRN().to(device)
    model.load_state_dict(state, strict=True)
    metadata = {key: checkpoint.get(key) for key in ('epoch', 'global_step', 'best_val_loss', 'config')}
    del checkpoint, state
    dataset = TACODataset(args.movie_dir, args.texture_dir, texture_size=args.texture_size,
                          ue_units_per_obj_unit=args.ue_units_per_obj_unit)
    # Fail before creating report files if the saved split or sample counts are wrong.
    pools = split_indices(dataset.samples, json.loads(args.split_file.read_text(encoding='utf-8-sig')))
    if len(pools['train']) < args.training_samples or len(pools['validation']) < args.validation_samples:
        raise ValueError('Requested more samples than saved split contains; explicitly reduce sample counts')
    first = dataset[pools['validation'][0]]
    renderer = DifferentiableRenderer(str(args.obj), device=device, image_size=tuple(first['x_ref'].shape[-2:]),
                                      ue_units_per_obj_unit=args.ue_units_per_obj_unit).to(device)
    files = {'checkpoint': args.checkpoint, 'split': args.split_file, 'mesh': args.obj}
    for name in ('audit_prn.py', 'dataset.py', 'renderer.py', 'prn_network.py', 'train_prn_full.py'):
        candidate = Path(__file__).resolve().parent / name
        if candidate.is_file():
            files[name] = candidate
    versions = {}
    for name in ('pytorch3d', 'numpy', 'Pillow'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'unavailable'
    provenance = {'created_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
                  'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
                  'device': str(device), 'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                  'precision': 'float32; autocast disabled; CUDA TF32 disabled', 'versions': versions,
                  'files': {name: {'path': str(path.resolve()), 'sha256': sha256(path)} for name, path in files.items()}}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f'Checkpoint epoch={metadata["epoch"]}; device={device}; output={args.output_dir}', flush=True)
    result = run_checks(args, dataset, renderer, model, metadata, args.output_dir, provenance)
    if result['status'] == 'completed_with_errors':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
