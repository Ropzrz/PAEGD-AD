"""Frozen313 lit-gray adaptation, honest old-input baselines and short GPU smoke.

Keeps historical entry points, checkpoints and source captures unchanged.
"""
import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import random
import time

import torch

from adapt_prn_regions import prepare_view, edge_mae, response_preflight
from audit_prn import sha256, write_json, crop_box, tensor_image, panel_image
from dataset import TACODataset
from lit_gray_dataset import LitGrayDataset, GRAY_POLICY
from editable_regions import REGION_POLICY, compose_editable, masked_mae
from prn_network import PRN

MANIFEST_SHA = '6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
INITIAL_SHA = '5b2eb7a94bffa72967855e9d2259b143a9c8ae73e6f0f807d9bd39ac765e12e3'
SOURCES = ['adapt_prn_lit_gray.py', 'adapt_prn_regions.py', 'audit_prn.py', 'dataset.py',
           'lit_gray_dataset.py', 'editable_regions.py', 'renderer.py', 'uv_sampling.py', 'prn_network.py']


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['plan', 'smoke', 'train', 'evaluate'], required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=Path('ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json'))
    p.add_argument('--source-plan', type=Path, default=Path('prn_region_adapt/run_20261026_aligned/plan.json'))
    p.add_argument('--checkpoint', type=Path, default=Path('prn_region_adapt/run_20261026_aligned/best.pt'))
    p.add_argument('--original-checkpoint', type=Path, default=Path('prn_weights_paperloss100_tmux/best.pt'))
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--edge-weight', type=float, default=.1)
    return p


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = PRN().to(device).eval()
    model.load_state_dict(state['model_state_dict'], strict=True)
    return model


def make_plan(args, dataset):
    source = json.loads(args.source_plan.read_text())
    if sha256(args.manifest) != MANIFEST_SHA or sha256(args.checkpoint) != INITIAL_SHA:
        raise ValueError('Approved dataset or initial regional checkpoint identity changed')
    if source['ue_units_per_obj_unit'] != 100 or source['uv_mode'] != 'repeat' or source['region_policy'] != REGION_POLICY:
        raise ValueError('Frozen scale/UV/region contract changed')
    if sha256(Path('Truck/Truck.obj')) != source['obj_sha256'] or sha256(Path('material_alignment/verified_mapping.json')) != source['mapping_sha256']:
        raise ValueError('Approved mesh or material mapping changed')
    if {k: len(v) for k, v in source['sample_ids'].items()} != {'train': 249, 'validation': 61, 'monitored': 3}:
        raise ValueError('Frozen249/61/3 roles changed')
    if len(set(sum(source['sample_ids'].values(), []))) != 313:
        raise ValueError('Frozen role overlap')
    for role, ids in source['sample_ids'].items():
        if [dataset.samples[i]['sample_id'] for i in source['indices'][role]] != ids:
            raise ValueError('Frozen source index mapping changed')
    validation_file = args.manifest.parent / 'dataset_entry_validation.json'
    validation = json.loads(validation_file.read_text())
    if validation['status'] != 'passed_real313_inputs_no_gpu' or validation['validated_manifest_sha256'] != MANIFEST_SHA:
        raise ValueError('Actual313 data entry acceptance missing')
    plan = {k: copy.deepcopy(source[k]) for k in ['indices', 'sample_ids', 'region_policy', 'uv_mode',
                'ue_units_per_obj_unit', 'obj_sha256', 'mapping_sha256', 'dataset_metadata_sha256', 'geometry_screen']}
    plan.update(schema_version=2, gray_input_policy=GRAY_POLICY, gray_manifest=str(args.manifest.resolve()),
                gray_manifest_sha256=MANIFEST_SHA, source_plan=str(args.source_plan.resolve()),
                source_plan_sha256=sha256(args.source_plan), dataset_entry_validation_sha256=sha256(validation_file),
                checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256(args.checkpoint),
                original_checkpoint=str(args.original_checkpoint.resolve()), original_checkpoint_sha256=sha256(args.original_checkpoint),
                source_sha256={f: sha256(Path(__file__).with_name(f)) for f in SOURCES},
                training={'epochs': args.epochs, 'lr': args.lr, 'accumulation': args.accumulation,
                          'edge_weight': args.edge_weight, 'precision': 'FP32', 'saved_tensors': 'CPU',
                          'batchnorm_dropout': 'eval; trainable parameters', 'seed': 2026},
                fixed_parts='Reference RGB outside visible editable Body0/Box3; excluded from learned-quality scores',
                baselines=['original100_weights_old_gray', 'regional3_weights_old_gray', 'regional3_weights_lit_gray'],
                selection='Lowest validation61 editable MAE among initial checkpoint and3 epochs; monitored3 never fit',
                attack_transfer_validated=False)
    return plan


def progress(root, **fields):
    write_json(root / 'progress.json', {'updated_unix': time.time(), **fields})
    print(json.dumps(fields), flush=True)


def detail_metrics(pred, ref, mask):
    pe, re, seam = [], [], []
    scene = compose_editable(pred, ref, mask)
    for axis in (-1, -2):
        a = [slice(None)] * 4; b = a.copy()
        a[axis] = slice(1, None); b[axis] = slice(None, -1); a, b = tuple(a), tuple(b)
        interior = mask[a] & mask[b]; boundary = mask[a] ^ mask[b]
        if interior.any():
            pe.append(masked_mae(pred[a]-pred[b], torch.zeros_like(pred[a]), interior))
            re.append(masked_mae(ref[a]-ref[b], torch.zeros_like(ref[a]), interior))
        if boundary.any():
            seam.append(masked_mae(scene[a]-scene[b], ref[a]-ref[b], boundary))
    return {'gradient_energy_ratio': float(sum(pe)/sum(re).clamp_min(1e-12)),
            'boundary_gradient_mae': float(sum(seam)/len(seam)) if seam else 0.}


def evaluate(model, renderer, dataset, indices, device, root, label, save_ids=()):
    folder = root / label; folder.mkdir(exist_ok=False)
    rows = []; model.eval()
    with torch.no_grad():
        for n, index in enumerate(indices):
            sample = dataset[index]
            _, inputs, ref, mask, regions, iou = prepare_view(renderer, sample, device)
            pred = model(inputs, sample['x_gray'][None].to(device), sample['x_d'][None].to(device))
            if not torch.isfinite(pred).all():
                raise ValueError('Nonfinite validation prediction')
            scene = compose_editable(pred, ref, mask)
            row = {'sample_id': sample['sample_id'], 'editable_mae': float(masked_mae(pred, ref, mask)),
                   'editable_edge_mae': float(edge_mae(pred, ref, mask)), 'silhouette_iou': iou,
                   'fixed_output_max_error': float(torch.where(~mask, (scene-ref).abs(), 0.).max()),
                   **detail_metrics(pred, ref, mask)}
            assert row['fixed_output_max_error'] == 0
            for slot, name in [(0, 'body'), (3, 'box')]:
                region = mask & (regions['slot_map'] == slot)
                row[name + '_mae'] = float(masked_mae(pred, ref, region)) if region.any() else None
            rows.append(row)
            write_json(folder/'metrics.partial.json', {'status': 'running', 'samples': rows})
            if sample['sample_id'] in save_ids:
                box = crop_box(sample['mask'], regions['alpha'][0].cpu())
                # Native-resolution crop preserves fine structures for later visual review.
                tensor_image(scene[0]).crop(box).save(folder/(sample['sample_id']+'_prediction.png'))
                tensor_image(ref[0]).crop(box).save(folder/(sample['sample_id']+'_reference.png'))
            if n % 8 == 0:
                progress(root, phase='evaluation', label=label, complete=n+1, expected=len(indices))
    result = {'count': len(rows), 'samples': rows,
              **{'mean_'+key: sum(r[key] for r in rows)/len(rows) for key in
                 ['editable_mae', 'editable_edge_mae', 'gradient_energy_ratio', 'boundary_gradient_mae']}}
    write_json(folder/'metrics.json', result)
    return result


def config(plan, plan_file):
    return {'ue_units_per_obj_unit': 100., 'uv_mode': 'repeat', 'region_policy': REGION_POLICY,
            'gray_input_policy': GRAY_POLICY, 'gray_manifest_sha256': plan['gray_manifest_sha256'],
            'source_plan_sha256': plan['source_plan_sha256'], 'material_mapping_sha256': plan['mapping_sha256'],
            'obj_sha256': plan['obj_sha256'], 'source_checkpoint_sha256': plan['checkpoint_sha256'],
            'plan_sha256': sha256(plan_file)}


def save_state(path, model, optimizer, epoch, score, provenance):
    temp = path.with_suffix('.tmp')
    torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch, 'best_val_loss': score, 'config': provenance,
                'plan_sha256': provenance['plan_sha256']}, temp)
    temp.replace(path)


def smoke(args, model, renderer, dataset, plan, device):
    root = args.run_dir; report_file = root/'smoke.json'
    if report_file.exists(): raise FileExistsError('Smoke already attempted')
    progress(root, phase='smoke_forward_backward_save')
    model.requires_grad_(True); optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    sample = dataset[plan['indices']['train'][0]]
    _, inputs, ref, mask, _, _ = prepare_view(renderer, sample, device)
    before = next(model.parameters()).detach().clone()
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        pred = model(inputs, sample['x_gray'][None].to(device), sample['x_d'][None].to(device))
        loss = masked_mae(pred, ref, mask) + args.edge_weight*edge_mae(pred, ref, mask)
    assert torch.isfinite(loss); loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(g.abs().max() > 0 for g in gradients):
        raise ValueError('Backward finite/nonzero check failed')
    optimizer.step(); changed = float((next(model.parameters())-before).abs().max())
    assert changed > 0
    path = root/'smoke.pt'; provenance = config(plan, root/'plan.json')
    save_state(path, model, optimizer, 0, float(loss.detach()), provenance)
    loaded = torch.load(path, map_location='cpu', weights_only=True)
    assert loaded['config'] == provenance and all(torch.equal(v.detach().cpu(), loaded['model_state_dict'][k]) for k, v in model.state_dict().items())
    report = {'status': 'passed', 'plan_sha256': provenance['plan_sha256'], 'sample_id': sample['sample_id'],
              'finite_forward_loss': float(loss.detach()), 'finite_nonzero_backward': True,
              'parameter_max_change': changed, 'checkpoint_exact_reload': True,
              'checkpoint_sha256': sha256(path), 'torch_peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
              'smoke_weights_used_for_training': False}
    write_json(report_file, report); print(json.dumps(report), flush=True)


def train(args, model, renderer, dataset, plan, device):
    root = args.run_dir; provenance = config(plan, root/'plan.json')
    gate = json.loads((root/'smoke.json').read_text())
    if gate['status'] != 'passed' or gate['plan_sha256'] != provenance['plan_sha256']:
        raise ValueError('Matching real forward/backward/save smoke required')
    if (root/'best.pt').exists(): raise FileExistsError('Training already attempted')
    chosen_ids = plan['sample_ids']['validation'][:8] + plan['sample_ids']['monitored']
    old = TACODataset('MovieRenders', 'images', ue_units_per_obj_unit=100.)
    summary = {'status': 'running', 'plan_sha256': provenance['plan_sha256'], 'epochs': []}
    # Same visible editable masks, references and61 view IDs for all baselines.
    original = load_model(args.original_checkpoint, device)
    summary['original_old_gray'] = evaluate(original, renderer, old, plan['indices']['validation'], device, root, 'original_old_gray', chosen_ids)
    del original; torch.cuda.empty_cache()
    summary['regional_old_gray'] = evaluate(model, renderer, old, plan['indices']['validation'], device, root, 'regional_old_gray', chosen_ids)
    summary['regional_lit_gray_before'] = evaluate(model, renderer, dataset, plan['indices']['validation'], device, root, 'regional_lit_gray_before', chosen_ids)
    summary['monitored_lit_gray_before'] = evaluate(model, renderer, dataset, plan['indices']['monitored'], device, root, 'monitored_lit_gray_before', chosen_ids)
    best = summary['regional_lit_gray_before']['mean_editable_mae']; best_epoch = 0
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr); model.requires_grad_(True)
    save_state(root/'best.pt', model, optimizer, 0, best, provenance)
    write_json(root/'summary.json', summary)
    for epoch in range(1, args.epochs+1):
        order = list(plan['indices']['train']); random.Random(2026+epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True); losses = []; start = time.time()
        for n, index in enumerate(order):
            sample = dataset[index]; _, inputs, ref, mask, _, _ = prepare_view(renderer, sample, device)
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                pred = model(inputs, sample['x_gray'][None].to(device), sample['x_d'][None].to(device))
                loss = masked_mae(pred, ref, mask)+args.edge_weight*edge_mae(pred, ref, mask)
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            size = min(args.accumulation, len(order)-(n//args.accumulation)*args.accumulation)
            (loss/size).backward(); losses.append(float(loss.detach()))
            if (n+1) % args.accumulation == 0 or n+1 == len(order):
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError('Nonfinite parameter gradient')
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            del pred, loss, inputs, ref, mask
            if n % 8 == 0: progress(root, phase='training', epoch=epoch, complete=n+1, expected=len(order), loss=losses[-1])
        val = evaluate(model, renderer, dataset, plan['indices']['validation'], device, root, f'epoch{epoch}_validation')
        if val['mean_editable_mae'] < best:
            best = val['mean_editable_mae']; best_epoch = epoch
            save_state(root/'best.pt', model, optimizer, epoch, best, provenance)
        save_state(root/'latest.pt', model, optimizer, epoch, best, provenance)
        summary['epochs'].append({'epoch': epoch, 'train_loss': sum(losses)/len(losses), 'validation': val, 'seconds': time.time()-start})
        summary.update(best_epoch=best_epoch, best_validation_editable_mae=best)
        write_json(root/'summary.json', summary)
    model.load_state_dict(torch.load(root/'best.pt', map_location='cpu', weights_only=True)['model_state_dict'])
    for role in ['validation', 'monitored']:
        summary['best_'+role] = evaluate(model, renderer, dataset, plan['indices'][role], device, root, 'best_'+role, chosen_ids)
    model.requires_grad_(False)
    summary['texture_response'] = response_preflight(model, renderer, dataset[plan['indices']['monitored'][0]], device, True)
    summary.update(status='completed', best_sha256=sha256(root/'best.pt'), best_epoch=best_epoch,
                   torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, attack_transfer_validated=False)
    write_json(root/'summary.json', summary); progress(root, phase='adaptation_and_paired_evaluation_completed', best_epoch=best_epoch)


def main():
    args = args_parser().parse_args()
    if args.epochs != 3 or args.lr <= 0 or args.accumulation < 1: raise ValueError('Frozen first adaptation is3 epochs')
    torch.manual_seed(2026)
    dataset = LitGrayDataset('MovieRenders', 'images', gray_manifest=args.manifest, source_plan=args.source_plan)
    plan = make_plan(args, dataset); path = args.run_dir/'plan.json'
    if path.exists():
        if json.loads(path.read_text()) != plan: raise ValueError('Bound plan/source/data changed')
    else:
        args.run_dir.mkdir(parents=True, exist_ok=False); write_json(path, plan)
    if args.phase == 'plan': print('Frozen313 plan saved: '+str(path), flush=True); return
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    from renderer import DifferentiableRenderer
    first = dataset[plan['indices']['train'][0]]
    renderer = DifferentiableRenderer('Truck/Truck.obj', device=device, image_size=first['x_ref'].shape[-2:],
                ue_units_per_obj_unit=100., uv_mode='repeat', material_mapping='material_alignment/verified_mapping.json').to(device).eval()
    renderer.requires_grad_(False); model = load_model(args.checkpoint, device)
    if args.phase == 'smoke': smoke(args, model, renderer, dataset, plan, device)
    elif args.phase == 'train': train(args, model, renderer, dataset, plan, device)
    else: raise ValueError('Final evaluation is integrated in train; use its immutable artifacts')


if __name__ == '__main__': main()
