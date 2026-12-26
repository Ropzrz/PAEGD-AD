"""Small repeat-UV pixel-texture attack prototype, not the full TACO method.

Freeze PRN and YOLO. Optimize only one RGB texture using either the original
vehicle-only objective or all-class IoP filtering. Evaluate exported PNGs
using normal post-NMS detections, including all classes in the truck region.
"""
import argparse
import csv
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from audit_prn import sha256, tensor_image, write_json
from check_attack_baseline import match_detections
from attack_losses import (all_class_iop_loss, convolutional_smooth_loss,
                           mask_target_box, letterbox_target, region_detections)
from editable_regions import REGION_POLICY, render_editable_scene
from ue_codec_client import UECodecClient


def letterbox_tensor(image, size):
    h, w = image.shape[-2:]
    ratio = min(size / h, size / w)
    nh, nw = round(h * ratio), round(w * ratio)
    image = F.interpolate(image, size=(nh, nw), mode='bilinear', align_corners=False)
    dh, dw = size - nh, size - nw
    return F.pad(image, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2), value=114 / 255.)


def vehicle_score(output, class_count, vehicle_ids):
    prediction = output[0] if isinstance(output, (list, tuple)) else output
    if not isinstance(prediction, torch.Tensor) or prediction.ndim != 3 or prediction.shape[1] != 4 + class_count:
        raise ValueError('Expected YOLOv8 pre-NMS decoded [B,4+classes,anchors] output')
    scores = prediction[:, [4 + i for i in vehicle_ids], :]
    if not torch.isfinite(scores).all() or scores.detach().min() < 0 or scores.detach().max() > 1:
        raise ValueError('Expected finite decoded class probabilities')
    return scores.amax()


def texture_regularizers(texture, initial):
    tv = (texture[..., 1:, :] - texture[..., :-1, :]).abs().mean()
    tv = tv + (texture[..., :, 1:] - texture[..., :, :-1]).abs().mean()
    return tv, (texture - initial).square().mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--codec-session', type=Path, required=True)
    p.add_argument('--attack-split', type=Path, required=True)
    p.add_argument('--gate-review', type=Path, required=True)
    p.add_argument('--optimizer', choices=['ordinary_adam','paper_projected_guarded'], required=True)
    p.add_argument('--gray-manifest', type=Path, required=True)
    p.add_argument('--source-plan', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--weights', type=Path, default=Path('yolov8x.pt'))
    p.add_argument('--movie-dir', default='MovieRenders')
    p.add_argument('--texture-dir', default='images')
    p.add_argument('--obj', default='Truck/Truck.obj')
    p.add_argument('--material-mapping', type=Path, default=Path('material_alignment/verified_mapping.json'),
                   help='verified mapping; required for region-adapted PRN checkpoints')
    p.add_argument('--init-index', type=int, default=4386)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--steps', type=int, default=240)
    p.add_argument('--lr', type=float, default=.006)
    p.add_argument('--tv-weight', type=float, default=0.)
    p.add_argument('--anchor-weight', type=float, default=0.)
    p.add_argument('--objective', choices=['vehicle_max', 'all_classes_iop'], default='all_classes_iop')
    p.add_argument('--iop-threshold', type=float, default=.6)
    p.add_argument('--iou-threshold', type=float, default=.45)
    p.add_argument('--beta', type=float, default=.01)
    p.add_argument('--smooth-weight', type=float, default=.1)
    p.add_argument('--kernel-size', type=int, default=3)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--ue-units-per-obj-unit', type=float, default=100.)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    split = __import__('json').loads(args.attack_split.read_text())
    gate = __import__('json').loads(args.gate_review.read_text())
    import json
    if (gate.get('status')!='accepted_codec_candidate_after_actual_ue_check'
        or gate.get('checkpoint_sha256')!=sha256(args.checkpoint)
        or gate.get('attack_split_sha256')!=sha256(args.attack_split)):
        raise ValueError('Real UE exact-codec candidate gate required; pending or failed gates cannot expand')
    for key in ['actual_ue_review','protocol','retention_review','small_attack_summary']:
        if sha256(Path(gate[key+'_file']))!=gate[key+'_sha256']:
            raise ValueError('Gate source changed: '+key)
    native_gate=json.loads(Path(gate['actual_ue_review_file']).read_text())
    if (native_gate.get('status')!='completed_actual_same_png_codec_candidate_comparison'
        or native_gate.get('checkpoint_sha256')!=sha256(args.checkpoint)
        or not native_gate.get('candidate_ue_improvement_exceeds_repeat_variability')
        or not native_gate.get('geometry_material_review_passed')):
        raise ValueError('Actual same-PNG improvement and image review required before expansion')
    retention=json.loads(Path(gate['retention_review_file']).read_text())
    if (retention.get('status')!='accepted_frozen_reference_retention_for_bounded_codec_gradient_probe'
        or retention.get('checkpoint_sha256')!=sha256(args.checkpoint)):
        raise ValueError('Original61 retention and codec architecture evidence required')
    if (args.steps!=240 or args.lr!=.006 or args.seed!=2026 or args.init_index!=4386
        or args.objective!='all_classes_iop' or args.iop_threshold!=.6 or args.iou_threshold!=.45
        or args.beta!=.01 or args.smooth_weight!=.1 or args.kernel_size!=3
        or args.tv_weight!=0 or args.anchor_weight!=0 or args.imgsz!=640):
        raise ValueError('Both independent optimizer controls use the same fixed240 budget/loss/initialization')
    expected_requests=args.steps+2*(len(split['optimization_ids'])+len(split['independent_attack_test_ids']))
    session_config=json.loads((args.codec_session/'session.json').read_text())
    if (session_config['max_requests']!=expected_requests
        or session_config['gate_review_sha256']!=sha256(args.gate_review)
        or session_config['optimizer']!=args.optimizer
        or session_config['attack_split_sha256']!=sha256(args.attack_split)):
        raise ValueError('Codec session must bind this optimizer, frozen split, actual UE gate and full request budget')
    codec=UECodecClient(args.codec_session)
    args.train_indices = ','.join(split['optimization_ids'])
    args.eval_indices = ','.join(split['independent_attack_test_ids'])
    if not 8 <= len(split['optimization_ids']) <= 16:
        raise ValueError('Expected frozen8..16 optimization views')
    if (split['source_plan_sha256'] != sha256(args.source_plan)
            or sha256(args.attack_split) != sha256(Path('attack_view_split_20261028.json'))):
        raise ValueError('Use the exact frozen attack split and original PRN source plan')
    parse = lambda s: [int(x.strip()) for x in s.split(',') if x.strip()]
    training, evaluation = parse(args.train_indices), parse(args.eval_indices)
    if not training or not evaluation or len(set(training + evaluation)) != len(training + evaluation):
        raise ValueError('Training and evaluation indices must be nonempty, distinct and disjoint')
    if args.steps < 1 or args.lr <= 0 or min(args.tv_weight, args.anchor_weight) < 0 or args.imgsz < 32 or args.imgsz % 32:
        raise ValueError('Invalid optimization arguments')
    if not (0 < args.iop_threshold < 1 and 0 < args.iou_threshold < 1) or min(args.beta, args.smooth_weight) < 0 or args.kernel_size < 1 or args.kernel_size % 2 == 0:
        raise ValueError('Invalid IoP/IoU/smoothness arguments')
    if not args.weights.is_file():
        raise FileNotFoundError('Upload local yolov8x.pt before running')
    from ultralytics import YOLO, __version__ as yolo_version
    from lit_gray_dataset import LitGrayDataset, GRAY_POLICY
    from renderer import DifferentiableRenderer
    from prn_network import PRN
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    dataset = LitGrayDataset(args.movie_dir, args.texture_dir, gray_manifest=args.gray_manifest, source_plan=args.source_plan, ue_units_per_obj_unit=args.ue_units_per_obj_unit)
    samples = {i: dataset[i] for i in set(training + evaluation + [args.init_index])}
    targets = {i: letterbox_target(mask_target_box(s['mask']), s['x_ref'].shape[-2:], args.imgsz).to(device)
               for i, s in samples.items()}
    if any(s['sample_id'] in {'0599', '3500', '3975', '4804'} for s in samples.values()):
        raise ValueError('Known alignment outlier requested')
    initial = samples[args.init_index]['texture'][None].to(device).detach()
    texture = torch.nn.Parameter(initial.clone())
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    binding = checkpoint.get('config', {})
    if (binding.get('gray_input_policy') != GRAY_POLICY
            or binding.get('gray_manifest_sha256') != sha256(args.gray_manifest)
            or binding.get('source_plan_sha256') != sha256(args.source_plan)
            or binding.get('uv_mode') != 'repeat' or binding.get('region_policy') != REGION_POLICY):
        raise ValueError('Attack must use the exact lit-gray dataset and region-adapted checkpoint; no old-gray fallback')
    region_policy = checkpoint.get('config', {}).get('region_policy', 'whole_truck_legacy')
    if region_policy not in ('whole_truck_legacy', REGION_POLICY):
        raise ValueError('Unknown checkpoint region policy')
    if (region_policy == REGION_POLICY) != (args.material_mapping is not None):
        raise ValueError('Use region-adapted weights together with --material-mapping; legacy weights keep the old path')
    if args.material_mapping is not None and checkpoint['config'].get('material_mapping_sha256') != sha256(args.material_mapping):
        raise ValueError('Material mapping differs from adapted checkpoint')
    if float(checkpoint.get('config', {}).get('ue_units_per_obj_unit', 100)) != args.ue_units_per_obj_unit:
        raise ValueError('Scale differs from checkpoint')
    architecture = checkpoint.get('config', {}).get('architecture', 'rgb_prn')
    if architecture == 'lit_gray_frequency_preserving_prn_v1':
        from prn_texture_preserve import TexturePreservingPRN
        prn = TexturePreservingPRN().to(device).eval()
    elif architecture in ('rgb_prn', 'rgb_same_loss_control_v1'):
        prn = PRN().to(device).eval()
    else:
        raise ValueError('Unsupported recorded PRN architecture: '+architecture)
    prn.load_state_dict(checkpoint['model_state_dict'], strict=True)
    prn.requires_grad_(False)
    epoch = checkpoint.get('epoch')
    del checkpoint
    renderer = DifferentiableRenderer(args.obj, device=device, image_size=tuple(samples[training[0]]['x_ref'].shape[-2:]),
        ue_units_per_obj_unit=args.ue_units_per_obj_unit, uv_mode='repeat',
        material_mapping=args.material_mapping).to(device).eval()
    renderer.requires_grad_(False)
    yolo = YOLO(str(args.weights))
    detector = yolo.model.to(device).float().eval()
    detector.requires_grad_(False)
    if getattr(detector.model[-1], 'end2end', False) or getattr(detector.model[-1], 'xyxy', False):
        raise ValueError('This prototype requires standard YOLOv8 decoded xywh output')
    names = detector.names
    vehicle_ids = [i for i in range(len(names)) if names[i] in {'car', 'bus', 'truck'}]
    if len(vehicle_ids) != 3:
        raise ValueError('Expected car, bus and truck classes')
    # Keep predictor inference caches separate from the differentiable model.
    evaluator = YOLO(str(args.weights))
    root = 'attack_iop' if args.objective == 'all_classes_iop' else 'attack_smoke'
    output = args.output_dir or Path(root) / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'uv_mode': 'repeat', 'prn_epoch': epoch,
        'region_policy': region_policy,
        'material_mapping_sha256': sha256(args.material_mapping) if args.material_mapping else None,
        'prn_architecture': architecture,
        'gray_input_policy': GRAY_POLICY, 'gray_manifest_sha256': sha256(args.gray_manifest),
        'source_adaptation_plan_sha256': sha256(args.source_plan),
        'checkpoint_sha256': sha256(args.checkpoint), 'detector_sha256': sha256(args.weights),
        'torch': torch.__version__, 'ultralytics': yolo_version,
        'source_sha256': {name: sha256(Path(__file__).with_name(name))
                          for name in ('attack_lit_gray_multiview_codec.py', 'create_codec_multiview_entry.py', 'attack_lit_gray_multiview_control.py', 'ue_codec_client.py', 'ue_codec_online_editor.py', 'paper_projected_adam.py', 'prn_texture_preserve.py', 'lit_gray_dataset.py', 'dataset.py', 'attack_losses.py', 'renderer.py',
                                       'editable_regions.py', 'prn_network.py', 'uv_sampling.py')},
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'training_ids': [samples[i]['sample_id'] for i in training],
        'evaluation_ids': [samples[i]['sample_id'] for i in evaluation],
        'initial_texture_id': samples[args.init_index]['texture_id'],
        'method': 'RGB pixel texture; minimize max pre-NMS car/bus/truck probability over the full image + TV + MSE to initialization',
        'limitations': 'PRN and detector are frozen; monitored PRN views used for texture optimization are labeled optimization, not PRN training or blind attack tests. Optimization prototype, not full TACO naturalistic method. Evaluation views were previously inspected, not a blind test. No UE attack renders exist yet.',
        'evaluations': {}, 'steps_completed': 0, 'errors': [],
        'optimizer_control': args.optimizer, 'attack_split_sha256': sha256(args.attack_split),
        'actual_ue_gate_sha256': sha256(args.gate_review),
        'evaluation_role': 'Independent of texture optimization, not PRN-unseen or human-blind'}
    if args.objective == 'all_classes_iop':
        report['method'] = 'Sum -log(1-p) for all classes at IoP>threshold + beta*sum IoU above threshold + neighborhood convolutional smoothness; optional TV/initial-MSE'
        report['loss_conventions'] = 'Class and IoU sums, no NMS or confidence filter; hard detached selection; RGB Euclidean neighborhood difference, circular edges, spatial-mean smoothness; ordinary Adam then clip, not paper gradient projection'
    report.update(codec_policy='ue55_actual_platform_bc1_png512_identity_surrogate_v1', codec_session_sha256=sha256(args.codec_session/'session.json'), expected_codec_requests=expected_requests, old_strict_bidirectional_gate_passed=False, attack_transfer_validated=False, independent_generalization_validated=False)
    report['region_metric'] = f'All predicted classes after NMS at conf>=0.25, target IoP>{args.iop_threshold}; vehicle matching still uses IoU>=0.5'

    def render_scene(tex, index):
        tex=codec.forward(tex,straight_through=torch.is_grad_enabled() and tex.requires_grad)
        sample = samples[index]
        if args.material_mapping is not None:
            return render_editable_scene(renderer, prn, tex, sample, device)[0]
        raw = renderer(tex, sample['camera_params']['eye'][None].to(device), sample['camera_params']['at'][None].to(device))
        prediction = prn(raw, sample['x_gray'][None].to(device), sample['x_d'][None].to(device))
        mask = (sample['mask'][None].to(device) > .5).float()
        reference = sample['x_ref'][None].to(device)
        return prediction * mask + reference * (1 - mask)

    @torch.no_grad()
    def evaluate(tex, stage):
        # Read back exported PNG so evaluated colors equal the delivered texture.
        from PIL import Image
        import numpy as np
        path = output / f'texture_{stage}.png'
        tensor_image(tex[0]).save(path)
        report.setdefault('exported_texture_sha256', {})[stage] = sha256(path)
        quantized = torch.from_numpy(np.array(Image.open(path).convert('RGB'), copy=True)).permute(2, 0, 1)[None].to(device).float() / 255
        rows = []
        for index in training + evaluation:
            sample = samples[index]
            sid = sample['sample_id']
            image = tensor_image(render_scene(quantized, index)[0].cpu())
            image.save(output / f'{stage}_{sid}_scene.png')
            result = evaluator.predict(source=image, imgsz=args.imgsz, rect=False, conf=.25, iou=.45, device=str(device), verbose=False)[0]
            result.save(filename=str(output / f'{stage}_{sid}_detections.jpg'))
            yy, xx = torch.where(sample['mask'][0] > .5)
            bbox = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
            boxes = result.boxes
            detections = [dict(xyxy=xy, confidence=float(conf), class_name=result.names[int(cls)])
                for xy, conf, cls in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())]
            rows.append(dict(sample_id=sid, role='optimization' if index in training else 'held_out_of_optimization',
                matched_confidence=match_detections(detections, bbox, .5),
                target_region=region_detections(detections, bbox, args.iop_threshold), detections=detections))
        return rows

    if args.optimizer == 'ordinary_adam':
        optimizer = torch.optim.Adam([texture], lr=args.lr)
    else:
        from paper_projected_adam import PaperProjectedAdam
        optimizer = PaperProjectedAdam([texture], lr=args.lr)
        report['projection_convention'] = 'Literal section3.2.5 normalized-Adam update clipping, with additional explicit final feasibility clamp. Not an unmodified author implementation.'
        report['loss_conventions'] = report.get('loss_conventions', '') + '; optimizer override: guarded paper projection, not ordinary Adam-only clipping'
    report['projection_steps'] = []
    write_json(output / 'summary.json', report)
    try:
        # Check alignment for every view before using its mask for compositing.
        with torch.no_grad():
            for index in training + evaluation:
                s = samples[index]
                _, alpha = renderer(initial, s['camera_params']['eye'][None].to(device), s['camera_params']['at'][None].to(device), return_alpha=True)
                a, b = alpha[0].cpu() > .5, s['mask'] > .5
                iou = float((a & b).sum() / (a | b).sum().clamp_min(1))
                if iou < .9:
                    raise ValueError(f"{s['sample_id']} silhouette IoU {iou:.4f} < .9")
        report['evaluations']['initial'] = evaluate(initial, 'initial')
        if report['exported_texture_sha256']['initial']!='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f':
            raise ValueError('Initialization changed from preserved control')
        write_json(output / 'summary.json', report)
        if not any(r['matched_confidence']['vehicle'] > 0 for r in report['evaluations']['initial'] if r['role'] == 'optimization'):
            raise ValueError('Initial shared texture already undetected in all optimization views; choose another initialization')
        with (output / 'losses.csv').open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['step', 'sample_id', 'vehicle_score', 'region_all_class_max', 'class_loss', 'iou_loss', 'selected_iop_count', 'selected_iou_count', 'conv_smooth', 'tv', 'anchor_mse', 'loss', 'texture_gradient_l2'])
            writer.writeheader()
            for step in range(args.steps):
                index = training[step % len(training)]
                optimizer.zero_grad(set_to_none=True)
                context = torch.autograd.graph.save_on_cpu(pin_memory=True) if device.type == 'cuda' else nullcontext()
                with context:
                    scene = render_scene(texture, index)
                    prediction = detector(letterbox_tensor(scene, args.imgsz))
                    score = vehicle_score(prediction, len(names), vehicle_ids)
                    tv, anchor = texture_regularizers(texture, initial)
                    if args.objective == 'all_classes_iop':
                        cls_loss, iou_loss, region_max, niop, niou = all_class_iop_loss(prediction, targets[index], len(names), args.iop_threshold, args.iou_threshold)
                        smooth = convolutional_smooth_loss(texture, args.kernel_size)
                        loss = cls_loss + args.beta * iou_loss + args.smooth_weight * smooth + args.tv_weight * tv + args.anchor_weight * anchor
                    else:
                        cls_loss, iou_loss, region_max, smooth = score, score * 0, score * 0, score * 0
                        niop, niou = 0, 0
                        loss = score + args.tv_weight * tv + args.anchor_weight * anchor
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite objective')
                    loss.backward()
                grad = texture.grad
                if grad is None or not torch.isfinite(grad).all() or float(grad.norm()) == 0:
                    raise ValueError('Texture gradient is missing, nonfinite or zero')
                row = dict(step=step+1, sample_id=samples[index]['sample_id'], vehicle_score=float(score.detach()),
                    region_all_class_max=float(region_max.detach()), class_loss=float(cls_loss.detach()), iou_loss=float(iou_loss.detach()),
                    selected_iop_count=niop, selected_iou_count=niou, conv_smooth=float(smooth.detach()),
                    tv=float(tv.detach()), anchor_mse=float(anchor.detach()), loss=float(loss.detach()), texture_gradient_l2=float(grad.norm()))
                optimizer.step()
                if args.optimizer == 'paper_projected_guarded':
                    report['projection_steps'].append({'step': step+1, **optimizer.last_projection})
                with torch.no_grad():
                    texture.clamp_(0, 1)
                writer.writerow(row)
                stream.flush()
                report['steps_completed'] = step+1
                print(f"step={step+1}/{args.steps} vehicle_score={row['vehicle_score']:.6f} all_class_max={row['region_all_class_max']:.6f} cls={row['class_loss']:.4f} iop_boxes={niop} grad={row['texture_gradient_l2']:.6g}", flush=True)
                if (step+1) % 10 == 0 or step+1 == args.steps:
                    tensor_image(texture.detach()[0].cpu()).save(output / 'texture_latest.png')
                    torch.save({'texture': texture.detach().cpu(), 'optimizer_state_dict': optimizer.state_dict(),
                        'step': step+1, 'uv_mode': 'repeat', 'arguments': report['arguments']}, output / 'latest.pt')
                    write_json(output / 'summary.json', report)
                del scene, prediction, score, loss, tv, anchor, cls_loss, iou_loss, region_max, smooth
        report['evaluations']['final'] = evaluate(texture.detach(), 'final')
        initial_by_id = {r['sample_id']: r for r in report['evaluations']['initial']}
        report['paired_changes'] = [dict(sample_id=r['sample_id'], role=r['role'],
            initially_detected=initial_by_id[r['sample_id']]['matched_confidence']['vehicle'] > 0,
            initial=initial_by_id[r['sample_id']]['matched_confidence'], final=r['matched_confidence'])
            for r in report['evaluations']['final']]
        report['region_changes'] = [dict(sample_id=r['sample_id'], role=r['role'],
            initial=initial_by_id[r['sample_id']]['target_region'], final=r['target_region'])
            for r in report['evaluations']['final']]
        if codec.next_id!=expected_requests:raise ValueError('Incomplete codec request count')
        report['codec_requests_complete']=codec.next_id
        report['status'] = 'completed'
    except Exception as exc:
        report['status'] = 'failed'
        report['errors'].append(f'{type(exc).__name__}: {exc}')
        write_json(output / 'summary.json', report)
        raise
    write_json(output / 'summary.json', report)
    print('Frozen multiview control report:', output.resolve(), flush=True)


if __name__ == '__main__':
    main()
