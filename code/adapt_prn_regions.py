"""Small, gated repeat-UV PRN adaptation with verified UE editable regions.

plan: select a fixed by-texture train/validation subset without loading CUDA.
preflight: actual PyTorch3D masks, old-weight baseline, finite-difference check.
train: at most a few epochs from the original best.pt into a separate directory.
Never changes the source checkpoint, original split, UE scene or UE assets.
"""
import argparse
import copy
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time

import torch

from audit_prn import (crop_box, directional_gradient_check, panel_image, save_contact_sheet,
                       select_views, sha256, split_indices, tensor_image, write_json)
from dataset import TACODataset
from editable_regions import (REGION_POLICY, compose_editable, editable_mask, masked_mae,
                              restricted_input, verified_face_slots)
from prn_network import PRN


OUTLIERS = {'0599', '3500', '3975', '4804'}
SOURCES = ['adapt_prn_regions.py', 'renderer.py', 'editable_regions.py', 'uv_sampling.py',
           'prn_network.py', 'dataset.py', 'audit_prn.py', 'audit_region_geometry.py']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['plan', 'preflight', 'train'], default='preflight')
    p.add_argument('--checkpoint', type=Path, default=Path('prn_weights_paperloss100_tmux/best.pt'))
    p.add_argument('--split-file', type=Path, default=Path('prn_weights_paperloss100_tmux/split_by_texture.json'))
    p.add_argument('--movie-dir', default='MovieRenders')
    p.add_argument('--texture-dir', default='images')
    p.add_argument('--obj', type=Path, default=Path('Truck/Truck.obj'))
    p.add_argument('--material-mapping', type=Path, default=Path('material_alignment/verified_mapping.json'))
    p.add_argument('--geometry-report', type=Path,
                   help='completed geometry-only screen of the same frozen subset; failed views are recorded, never replaced')
    p.add_argument('--output-dir', type=Path, default=Path('prn_region_adapt/run_20261026'))
    p.add_argument('--train-samples', type=int, default=256)
    p.add_argument('--validation-samples', type=int, default=64)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--accumulation-steps', type=int, default=8)
    p.add_argument('--edge-weight', type=float, default=.1)
    p.add_argument('--gradient-offload', action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def make_plan(args, dataset):
    verified_face_slots(args.obj, args.material_mapping)
    split = json.loads(args.split_file.read_text(encoding='utf8'))
    pools = split_indices(dataset.samples, split)
    # Previously inspected attack views remain diagnostic only, never adapted on.
    monitored = {'4386', '3941', '4455'}
    selected = {}
    for name, count in [('train', args.train_samples), ('validation', args.validation_samples)]:
        candidates = [i for i in pools[name] if dataset.samples[i]['sample_id'] not in OUTLIERS | monitored]
        selected[name] = select_views(dataset.samples, candidates, count, args.seed)
    ids = {sample['sample_id']: i for i, sample in enumerate(dataset.samples)}
    selected['monitored'] = [ids[sid] for sid in sorted(monitored)]
    result = {'schema_version': 1, 'region_policy': REGION_POLICY, 'uv_mode': 'repeat',
              'ue_units_per_obj_unit': 100., 'seed': args.seed, 'indices': selected,
              'sample_ids': {name: [dataset.samples[i]['sample_id'] for i in indices]
                             for name, indices in selected.items()},
              'checkpoint_sha256': sha256(args.checkpoint), 'split_sha256': sha256(args.split_file),
              'obj_sha256': sha256(args.obj), 'mapping_sha256': sha256(args.material_mapping),
              'source_sha256': {name: sha256(Path(__file__).with_name(name)) for name in SOURCES},
              'dataset_metadata_sha256': {dataset.samples[i]['sample_id']: sha256(dataset.samples[i]['json_path'])
                                         for indices in selected.values() for i in indices},
              'excluded_known_alignment_ids': sorted(OUTLIERS),
              'fixed_parts': 'Per-view UE reference RGB outside visible AddedColor body/box; fixed for every attack texture.',
              'limitations': 'Does not model texture-dependent indirect light, reflection/refraction through fixed materials; masked copies do not count as learned reconstruction.'}
    if args.geometry_report is not None:
        result = apply_geometry_screen(result, args.geometry_report)
    return result


def apply_geometry_screen(plan, path):
    report = json.loads(Path(path).read_text(encoding='utf8'))
    if report.get('status') != 'completed' or report.get('errors'):
        raise ValueError('Geometry screen did not finish successfully')
    identity = {k:plan[k] for k in ('indices','sample_ids','checkpoint_sha256','obj_sha256','mapping_sha256','split_sha256','dataset_metadata_sha256')}
    if report.get('source_plan_identity') != identity:
        raise ValueError('Geometry screen belongs to another frozen subset/data/mesh')
    threshold = report.get('min_iou', 0.)
    if not .9 <= threshold < 1.:
        raise ValueError('Geometry threshold must be at least .9')
    expected = {i:sid for name, ids in plan['indices'].items() for i,sid in zip(ids,plan['sample_ids'][name])}
    records = report.get('samples', [])
    if len(records) != len(expected) or {r['index'] for r in records} != set(expected):
        raise ValueError('Geometry screen does not cover every frozen sample exactly once')
    rejected = set()
    for row in records:
        if row['sample_id'] != expected[row['index']]:
            raise ValueError('Geometry sample ID/index mismatch')
        iou = row['silhouette_iou']
        if not math.isfinite(iou) or not 0 <= iou <= 1:
            raise ValueError('Invalid geometric IoU')
        accepted = iou >= threshold and row['editable_pixels'] > 0
        if row['accepted'] is not accepted:
            raise ValueError('Geometry acceptance flag contradicts measured geometry')
        if not accepted:
            rejected.add(row['sample_id'])
    if set(report['excluded_sample_ids']) != rejected:
        raise ValueError('Geometry exclusion list contradicts measurements')
    if rejected & set(plan['sample_ids']['monitored']):
        raise ValueError('A monitored UE transfer view is geometrically invalid; inspect before adapting')
    result = copy.deepcopy(plan)
    result['planned_indices'] = result['indices']
    result['planned_sample_ids'] = result['sample_ids']
    result['indices'] = {name:[i for i,sid in zip(ids,plan['sample_ids'][name]) if sid not in rejected]
                         for name,ids in plan['indices'].items()}
    result['sample_ids'] = {name:[sid for sid in ids if sid not in rejected] for name,ids in plan['sample_ids'].items()}
    if not result['indices']['train'] or not result['indices']['validation']:
        raise ValueError('Geometry screen leaves an empty train/validation subset')
    result['geometry_screen'] = {'sha256':sha256(Path(path)), 'min_iou':threshold,
                                 'excluded_sample_ids':sorted(rejected), 'no_replacement':True}
    return result


def edge_mae(prediction, target, mask):
    values = []
    for axis in (-1, -2):
        a = [slice(None)]*4; b = [slice(None)]*4
        a[axis] = slice(1, None); b[axis] = slice(None, -1)
        a, b = tuple(a), tuple(b)
        pair = mask[a] & mask[b]
        if pair.any():
            values.append(masked_mae(prediction[a]-prediction[b], target[a]-target[b], pair))
    return sum(values)/len(values) if values else prediction.sum()*0


def prepare_view(renderer, sample, device):
    texture = sample['texture'][None].to(device)
    eye, at = [sample['camera_params'][k][None].to(device) for k in ('eye', 'at')]
    with torch.no_grad():
        raw, regions = renderer(texture, eye, at, return_regions=True)
    reference = sample['x_ref'][None].to(device)
    gt = sample['mask'][None].to(device) > .5
    visible = regions['alpha'] > .5
    iou = float((gt & visible).sum()/(gt | visible).sum().clamp_min(1))
    if iou < .9:
        raise ValueError(f"{sample['sample_id']} silhouette IoU={iou:.4f} < .9; inspect alignment, no automatic exclusion")
    mask = editable_mask(regions['editable_mask'], gt)
    if not mask.any():
        raise ValueError(f"{sample['sample_id']} has no editable pixels")
    inputs = restricted_input(raw, reference, mask, regions['alpha'])
    return raw, inputs, reference, mask, regions, iou


def evaluate(model, renderer, dataset, indices, device, output=None, comparison_model=None):
    rows, tiles = [], []
    model.eval()
    with torch.no_grad():
        for n, index in enumerate(indices):
            sample = dataset[index]
            raw, inputs, ref, mask, regions, iou = prepare_view(renderer, sample, device)
            gray = sample['x_gray'][None].to(device); depth = sample['x_d'][None].to(device)
            pred = model(inputs, gray, depth)
            if not torch.isfinite(pred).all():
                raise ValueError('Nonfinite PRN output')
            scene = compose_editable(pred, ref, mask)
            row = {'sample_id': sample['sample_id'], 'texture_id': sample['texture_id'],
                   'editable_mae': float(masked_mae(pred, ref, mask)),
                   'editable_edge_mae': float(edge_mae(pred, ref, mask)),
                   'editable_fraction': float(mask.float().mean()), 'silhouette_iou': iou,
                   'fixed_output_max_error': float(torch.where(~mask, (scene-ref).abs(), 0.).max())}
            rows.append(row)
            if output is not None:
                write_json(output/'metrics.partial.json', {'status':'running','samples':rows,'count':len(rows)})
            if output is not None and n < 8:
                original = (comparison_model or model)(raw, gray, depth)
                old_scene = original*sample['mask'][None].to(device)+(1-sample['mask'][None].to(device))*ref
                box = crop_box(sample['mask'], regions['alpha'][0].cpu())
                colors = ref.clone()
                orange = torch.tensor([1., .35, .05], device=device)[None, :, None, None]
                colors = torch.where(mask, .55*ref+.45*orange, ref)
                images = [tensor_image(t[0]).crop(box) for t in (old_scene, colors, scene, ref)]
                tile = panel_image(images, ['Old weights whole truck', 'Editable region overlay', 'Restricted PRN', 'UE reference'], (300, 260))
                tile.save(output / f"{sample['sample_id']}_crop.png"); tiles.append(tile)
            if (n+1) % 16 == 0:
                print(f'evaluate {n+1}/{len(indices)} editable_mae={row["editable_mae"]:.6f}', flush=True)
    result = {'samples': rows, 'count': len(rows),
              'mean_editable_mae': sum(r['editable_mae'] for r in rows)/len(rows),
              'mean_editable_edge_mae': sum(r['editable_edge_mae'] for r in rows)/len(rows),
              'max_fixed_output_error': max(r['fixed_output_max_error'] for r in rows)}
    if output is not None:
        save_contact_sheet(output / 'contact_sheet.png', tiles)
        write_json(output / 'metrics.json', result)
    return result


def response_preflight(model, renderer, sample, device, offload):
    from editable_regions import render_editable_scene
    eye, at = [sample['camera_params'][k][None].to(device) for k in ('eye', 'at')]
    base = sample['texture'][None].to(device)
    with torch.no_grad():
        scene0, inputs0, mask, regions = render_editable_scene(renderer, model, base, sample, device)
        scene1, inputs1, mask1, _ = render_editable_scene(renderer, model, 1-base, sample, device)
        if not torch.equal(mask, mask1):
            raise ValueError('Texture changed material visibility')
        fixed_change = float(torch.where(~mask, (scene1-scene0).abs(), 0.).max())
        fixed_input_change = float(torch.where(~mask, (inputs1-inputs0).abs(), 0.).max())
        response = float(masked_mae(scene0, scene1, mask))
        if fixed_change != 0 or fixed_input_change != 0 or response <= 1e-6:
            raise ValueError('Editable response/fixed-region invariance failed')

    def forward(tex):
        return render_editable_scene(renderer, model, tex, sample, device)[0]
    check = directional_gradient_check(forward, base*.5+.25, mask[0], offload)
    if check['status'] != 'passed':
        raise ValueError(f"Gradient check {check['status']}: {check}")
    return {'sample_id': sample['sample_id'], 'fixed_output_change': fixed_change,
            'fixed_input_change': fixed_input_change, 'editable_response_mae': response,
            'gradient': check, 'limitation': 'Computational derivative only, not a UE response match.'}


def train_small(args, model, renderer, dataset, plan, device):
    output = args.output_dir
    summary = {'status': 'running', 'plan_sha256': sha256(output/'plan.json'),
               'training': {'epochs': args.epochs, 'learning_rate': args.lr, 'edge_weight': args.edge_weight,
                            'accumulation_steps': args.accumulation_steps, 'amp': False,
                            'batchnorm_and_dropout': 'eval mode for stable small-subset adaptation; gradients enabled'},
               'epochs': []}
    summary['baseline_validation'] = evaluate(model, renderer, dataset, plan['indices']['validation'], device)
    best = summary['baseline_validation']['mean_editable_mae']
    best_epoch = 0
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = {'ue_units_per_obj_unit': 100., 'uv_mode': 'repeat', 'region_policy': REGION_POLICY,
              'material_mapping_sha256': plan['mapping_sha256'], 'obj_sha256': plan['obj_sha256'],
              'source_checkpoint_sha256': plan['checkpoint_sha256'], 'learning_rate': args.lr,
              'accumulation_steps': args.accumulation_steps}

    def save(path, epoch):
        temporary = path.with_suffix('.tmp')
        torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch, 'best_val_loss': best, 'config': config, 'plan_sha256': summary['plan_sha256']}, temporary)
        temporary.replace(path)

    save(output/'best.pt', 0)  # Selection includes the unadapted restricted baseline.
    model.requires_grad_(True)
    for epoch in range(1, args.epochs+1):
        model.eval()  # Deliberate: freeze BN statistics and dropout, not weights.
        order = list(plan['indices']['train']); random.Random(args.seed+epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses = []; started = time.time()
        for n, index in enumerate(order):
            sample = dataset[index]
            _, inputs, ref, mask, _, _ = prepare_view(renderer, sample, device)
            context = torch.autograd.graph.save_on_cpu(pin_memory=False) if device.type == 'cuda' and args.gradient_offload else nullcontext()
            with context:
                pred = model(inputs, sample['x_gray'][None].to(device), sample['x_d'][None].to(device))
                loss = masked_mae(pred, ref, mask)+args.edge_weight*edge_mae(pred, ref, mask)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite adaptation loss')
            group_start = n//args.accumulation_steps*args.accumulation_steps
            group_size = min(args.accumulation_steps, len(order)-group_start)
            (loss/group_size).backward()
            if (n+1) % args.accumulation_steps == 0 or n+1 == len(order):
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError('Nonfinite parameter gradient')
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            del pred, loss, inputs, ref, mask
            if (n+1) % 16 == 0:
                print(f'epoch={epoch} train={n+1}/{len(order)} loss={losses[-1]:.6f}', flush=True)
        val = evaluate(model, renderer, dataset, plan['indices']['validation'], device)
        improved = val['mean_editable_mae'] < best
        if improved:
            best = val['mean_editable_mae']; best_epoch = epoch
            save(output/'best.pt', epoch)
        save(output/'latest.pt', epoch)
        summary['epochs'].append({'epoch': epoch, 'train_loss': sum(losses)/len(losses), 'validation': val,
                                  'improved': improved, 'seconds': time.time()-started})
        summary.update(best_epoch=best_epoch, best_validation_editable_mae=best)
        write_json(output/'summary.json', summary)
        print(f'epoch={epoch}/{args.epochs} val_editable_mae={val["mean_editable_mae"]:.6f} best={best:.6f} best_epoch={best_epoch}', flush=True)
    # Compare the chosen state to ORIGINAL weights; do not accidentally label the
    # adapted full-truck output as the old-model baseline.
    best_state = torch.load(output/'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(best_state['model_state_dict']); del best_state
    original = PRN().to(device).eval()
    old_state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    original.load_state_dict(old_state['model_state_dict']); del old_state
    for name in ('validation', 'monitored'):
        folder = output / f'best_{name}'; folder.mkdir(exist_ok=False)
        summary[f'best_{name}'] = evaluate(model, renderer, dataset, plan['indices'][name], device, folder, original)
    summary['post_adaptation_response'] = response_preflight(model, renderer, dataset[plan['indices']['monitored'][0]], device, args.gradient_offload)
    summary.update(status='completed', best_sha256=sha256(output/'best.pt'),
                   recommendation='Review editable MAE, detail and monitored views; no UE transfer claim. best_epoch=0 means adaptation did not beat baseline.')
    write_json(output/'summary.json', summary)


def main():
    args = parse_args()
    if not 1 <= args.epochs <= 5 or min(args.lr, args.accumulation_steps, args.train_samples, args.validation_samples) <= 0 or args.edge_weight < 0:
        raise ValueError('Small adaptation requires 1..5 epochs and positive parameters')
    torch.manual_seed(args.seed)
    dataset = TACODataset(args.movie_dir, args.texture_dir, ue_units_per_obj_unit=100.)
    expected = make_plan(args, dataset)
    plan_path = args.output_dir/'plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding='utf8')) != expected:
            raise ValueError('Data, source, mapping or subset changed; use a new output directory and repeat preflight')
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(plan_path, expected)
    if args.mode == 'plan':
        print(f'Plan saved: {plan_path}; train={len(expected["indices"]["train"])} validation={len(expected["indices"]["validation"])} scale=100 repeat UV; no model run', flush=True)
        return
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; plan is saved, no training started')
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    from renderer import DifferentiableRenderer
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if float(checkpoint.get('config', {}).get('ue_units_per_obj_unit', 100)) != 100:
        raise ValueError('Source checkpoint reports a different calibrated scale')
    model = PRN().to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    source_epoch = checkpoint.get('epoch'); del checkpoint
    first = dataset[expected['indices']['monitored'][0]]
    renderer = DifferentiableRenderer(str(args.obj), device=device, image_size=first['x_ref'].shape[-2:],
                ue_units_per_obj_unit=100., uv_mode='repeat', material_mapping=args.material_mapping).to(device).eval()
    renderer.requires_grad_(False)
    preflight_path = args.output_dir/'preflight.json'
    if args.mode == 'preflight':
        if preflight_path.exists():
            raise FileExistsError('Preflight already exists; use the existing report or a new output directory')
        model.requires_grad_(False)
        report = {'status': 'running', 'source_epoch': source_epoch, 'plan_sha256': sha256(plan_path),
                  'region_policy': REGION_POLICY, 'scale': renderer.ue_units_per_obj_unit, 'uv_mode': renderer.uv_mode}
        write_json(preflight_path, report)
        try:
            for name in ('validation', 'monitored'):
                folder = args.output_dir/f'baseline_{name}'; folder.mkdir()
                report[name] = evaluate(model, renderer, dataset, expected['indices'][name], device, folder)
                write_json(preflight_path, report)
            report['response'] = response_preflight(model, renderer, first, device, args.gradient_offload)
            report['status'] = 'passed'
            write_json(preflight_path, report)
            print(f'Preflight passed: {preflight_path}; no weights updated', flush=True)
        except Exception as exc:
            report.update(status='failed', error=repr(exc)); write_json(preflight_path, report)
            raise
    else:
        preflight = json.loads(preflight_path.read_text(encoding='utf8'))
        if preflight.get('status') != 'passed' or preflight['plan_sha256'] != sha256(plan_path):
            raise ValueError('Matching real-renderer preflight must pass before adaptation')
        if (args.output_dir/'best.pt').exists() or (args.output_dir/'summary.json').exists():
            raise FileExistsError('Adaptation already started here; do not overwrite checkpoints')
        try:
            train_small(args, model, renderer, dataset, expected, device)
        except Exception as exc:
            write_json(args.output_dir/'training_error.json', {'status': 'failed', 'error': repr(exc),
                       'note': 'Original checkpoint remains untouched; inspect existing new checkpoints before restarting.'})
            raise


if __name__ == '__main__':
    main()
