"""Measure YOLO detections on paired UE and repeat-UV PRN scenes; no attack."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from audit_prn import sha256, tensor_image, write_json


def box_iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: max(0., x[2]-x[0]) * max(0., x[3]-x[1])
    return intersection / max(area(a) + area(b) - intersection, 1e-12)


def match_detections(detections, target, threshold=.5):
    matched = [dict(d, target_iou=box_iou(d['xyxy'], target)) for d in detections]
    matched = [d for d in matched if d['target_iou'] >= threshold]
    return {name: max((d['confidence'] for d in matched if d['class_name'] in classes), default=0.)
            for name, classes in [('truck', {'truck'}), ('vehicle', {'truck', 'car', 'bus'})]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('prn_weights_paperloss100_tmux/best.pt'))
    p.add_argument('--weights', default='yolov8x.pt')
    p.add_argument('--movie-dir', default='MovieRenders')
    p.add_argument('--texture-dir', default='images')
    p.add_argument('--obj', default='Truck/Truck.obj')
    p.add_argument('--indices', default='3681,4816,2774,4904,4386,3909,3941,4455')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--ue-units-per-obj-unit', type=float, default=100.)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--nms-iou', type=float, default=.45)
    p.add_argument('--match-iou', type=float, default=.5)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if not (0 < args.conf < 1 and 0 < args.match_iou <= 1 and 0 < args.nms_iou <= 1):
        raise ValueError('Invalid confidence or IoU threshold')
    indices = [int(x.strip()) for x in args.indices.split(',') if x.strip()]
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('Supply distinct indices')
    weights_path = Path(args.weights).expanduser().resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(
            f'Local YOLO weights not found: {weights_path}. '
            'Upload the official yolov8x.pt and pass --weights /absolute/path/yolov8x.pt; '
            'this script does not automatically download detector weights.')
    args.weights = str(weights_path)
    from ultralytics import YOLO, __version__ as yolo_version
    # Fail on missing or incompatible detector weights before allocating the PRN.
    detector = YOLO(args.weights)
    from dataset import TACODataset
    from prn_network import PRN
    from renderer import DifferentiableRenderer
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.manual_seed(2026)
    dataset = TACODataset(args.movie_dir, args.texture_dir, ue_units_per_obj_unit=args.ue_units_per_obj_unit)
    if any(i < 0 or i >= len(dataset) for i in indices):
        raise IndexError('Invalid dataset index')
    if any(dataset.samples[i]['sample_id'] in {'0599', '3500', '3975', '4804'} for i in indices):
        raise ValueError('Known alignment outlier requested')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('config', {}).get('region_policy') == 'ue_addedcolor_reference_fixed_v1':
        raise ValueError('This baseline uses legacy whole-truck composition; use region-aware evaluation instead')
    saved_scale = checkpoint.get('config', {}).get('ue_units_per_obj_unit')
    if saved_scale is not None and abs(float(saved_scale)-args.ue_units_per_obj_unit) > 1e-6:
        raise ValueError('Checkpoint scale mismatch')
    prn = PRN().to(device).eval()
    prn.load_state_dict(checkpoint['model_state_dict'], strict=True)
    prn.requires_grad_(False)
    epoch = checkpoint.get('epoch')
    del checkpoint
    renderer = DifferentiableRenderer(args.obj, device=device,
        image_size=tuple(dataset[indices[0]]['x_ref'].shape[-2:]),
        ue_units_per_obj_unit=args.ue_units_per_obj_unit, uv_mode='repeat').to(device).eval()
    renderer.requires_grad_(False)
    output = args.output_dir or Path('attack_baseline') / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'uv_mode': 'repeat', 'prn_epoch': epoch,
        'checkpoint_sha256': sha256(args.checkpoint), 'ultralytics': yolo_version,
        'torch': torch.__version__, 'arguments': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        'note': 'Paired DTD-texture diagnostics only; not attack success rate or a clean untextured truck baseline.',
        'samples': [], 'errors': []}
    weights_path = Path(getattr(detector, 'ckpt_path', args.weights))
    report['detector_sha256'] = sha256(weights_path) if weights_path.is_file() else None
    write_json(output / 'summary.json', report)
    for index in indices:
        sid = dataset.samples[index]['sample_id']
        try:
            sample = dataset[index]
            mask = sample['mask'] > .5
            yy, xx = torch.where(mask[0])
            if not len(xx):
                raise ValueError('Empty foreground')
            target = [int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1]
            with torch.no_grad():
                raw, alpha = renderer(sample['texture'][None].to(device),
                    sample['camera_params']['eye'][None].to(device), sample['camera_params']['at'][None].to(device), return_alpha=True)
                predicted = prn(raw, sample['x_gray'][None].to(device), sample['x_d'][None].to(device))[0].cpu()
                silhouette = alpha[0].cpu() > .5
                iou = float((silhouette & mask).sum() / (silhouette | mask).sum().clamp_min(1))
                if iou < .9:
                    raise ValueError(f'Alignment IoU={iou:.4f} below 0.9')
                composite = predicted * mask + sample['x_ref'] * (~mask)
            row = {'sample_id': sid, 'target_bbox_xyxy': target, 'silhouette_iou': iou}
            for name, scene in [('ue', sample['x_ref']), ('prn', composite)]:
                image = tensor_image(scene)
                image.save(output / f'{sid}_{name}.png')
                result = detector.predict(source=image, device=str(device), imgsz=args.imgsz,
                    rect=False, conf=args.conf, iou=args.nms_iou, verbose=False)[0]
                result.save(filename=str(output / f'{sid}_{name}_detections.jpg'))
                boxes = result.boxes
                detections = [{'xyxy': xy, 'confidence': float(score), 'class_id': int(cls),
                    'class_name': str(result.names[int(cls)])} for xy, score, cls in
                    zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())]
                row[name] = {'detections': detections, 'matched_confidence': match_detections(detections, target, args.match_iou)}
            report['samples'].append(row)
            print(f"sample={sid} UE={row['ue']['matched_confidence']} PRN={row['prn']['matched_confidence']}", flush=True)
        except Exception as exc:
            report['errors'].append({'sample_id': sid, 'error': f'{type(exc).__name__}: {exc}'})
            print(f'ERROR sample={sid}: {exc}', flush=True)
        write_json(output / 'summary.json', report)
    report['paired_vehicle_detected_ids'] = [r['sample_id'] for r in report['samples'] if
        r['ue']['matched_confidence']['vehicle'] > 0 and r['prn']['matched_confidence']['vehicle'] > 0]
    report['status'] = 'completed_with_errors' if report['errors'] else 'completed'
    write_json(output / 'summary.json', report)
    print('Report:', output.resolve(), flush=True)
    if report['errors']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
