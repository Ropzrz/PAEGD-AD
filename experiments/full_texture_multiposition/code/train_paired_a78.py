"""Continue all a78 parameters on original split and verified native pairs."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import sys
import time

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('legacy_audit', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    sys.path[:0] = [str(root / 'code'), str(root / 'experiments/ue_surface_gradient_20261105/code')]
    import numpy as np
    from PIL import Image
    import torch
    from adapt_prn_regions import prepare_view, edge_mae
    from editable_regions import restricted_input, masked_mae
    from lit_gray_dataset import LitGrayDataset
    from prn_texture_preserve import load_checkpoint, ARCHITECTURE
    from renderer import DifferentiableRenderer
    from runtime_inputs import mip_chain, rgb
    from uv_sampling import sample_repeat_uv

    stage = root / 'experiments/full_texture_multiposition'
    source = root / 'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt'
    old_plan = root / 'prn_region_adapt/run_20261026_aligned/plan.json'
    gray = root / 'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json'
    checkpoint_hash = 'a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
    assert sha(source) == checkpoint_hash
    pairs, legacy, plan = read(args.pairs), read(args.legacy_audit), read(old_plan)
    assert pairs['status'] == 'training_pairs_verified' and len(pairs['rows']) == 35
    assert legacy['status'] == 'pair_content_verified_with_unresolved_historical_sources' and len(legacy['frames']) == 6
    assert len(plan['indices']['train']) == 249 and len(plan['indices']['validation']) == 61
    assert all(row['sample_id'] in plan['sample_ids']['train'] for row in legacy['frames'])
    assert not out.exists()
    out.mkdir(parents=True)
    spec = {'source_checkpoint': str(source), 'source_sha256': sha(source), 'pair_manifest_sha256': sha(args.pairs),
            'legacy_audit_sha256': sha(args.legacy_audit), 'original_plan_sha256': sha(old_plan),
            'gray_manifest_sha256': sha(gray), 'code_sha256': sha(Path(__file__)), 'epochs': 2,
            'learning_rate': 1e-6, 'seed': 20261119, 'accumulation': 4,
            'schedule': '249 original, 35 new pairs repeated twice, 6 legacy pairs repeated twice per epoch',
            'loss': 'editable MAE + 0.05 editable edge MAE', 'legacy_input': 'raw PNG; historical resident mip unrecorded',
            'selection': 'lowest original 61 validation editable MAE among trained epochs; monitored and final holdout excluded',
            'trainable': 'all a78 model parameters, eval-mode batchnorm/dropout', 'source_missing_warning': legacy['source_exceptions']}
    save_json(out / 'plan.json', spec)
    dataset = LitGrayDataset(root / 'MovieRenders', root / 'images', gray_manifest=gray, source_plan=old_plan)
    for role, ids in plan['indices'].items():
        assert [dataset.samples[i]['sample_id'] for i in ids] == plan['sample_ids'][role]
    indices = {s['sample_id']: i for i, s in enumerate(dataset.samples)}
    device = 'cuda:0'
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_checkpoint(source, device).eval().requires_grad_(True)
    renderer = DifferentiableRenderer(str(root / 'Truck/Truck.obj'), device=device, image_size=(1080,1920),
              ue_units_per_obj_unit=100., uv_mode='repeat', material_mapping=str(root / 'material_alignment/verified_mapping.json')).to(device).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    def image_l(path):
        with Image.open(path) as im:
            a = np.array(im.convert('L'), copy=True)
        return torch.from_numpy(a)[None,None].float().to(device) / 255
    def moved(row):
        assert sha(row['native_png']) == row['native_png_sha256'] and sha(row['context']) == row['context_sha256']
        assert sha(row['codec_entry']) == row['codec_entry_sha256']
        ctx = read(row['context']); geometry = torch.load(ctx['geometry'], map_location='cpu', weights_only=True)
        assert sha(ctx['geometry']) == ctx['geometry_sha256']
        geometry = {k:v.to(device) for k,v in geometry.items()}
        target = rgb(row['native_png'], (1920,1080)).to(device)
        gray_image = rgb(ctx['inputs']['gray']['path'], (1920,1080)).to(device)
        depth = image_l(ctx['inputs']['depth']['path'])
        entry = read(row['codec_entry']); level = row['resident_level']
        coded = mip_chain(entry, [level])[level].to(device)
        raw = sample_repeat_uv(coded, geometry['uv'])[...,0,:].permute(0,3,1,2) * geometry['alpha']
        mask = geometry['region'].bool()
        return restricted_input(raw, target, mask, geometry['alpha']), gray_image, depth, target, mask
    def original(index, legacy_row=None):
        sample = dataset[index]
        if legacy_row:
            assert sha(legacy_row['png']) == legacy_row['sha256']
            source_plan = read(legacy_row['plan'])
            label = legacy_row['sample_id'] + '_' + legacy_row['variant']
            job, = [j for j in source_plan['jobs'] if j['label'] == label]
            assert sha(job['texture_replay']['png']) == job['texture_replay']['png_sha256']
            sample['texture'] = dataset._read_rgb(Path(job['texture_replay']['png']), (512,512))
        _, inputs, target, mask, _, _ = prepare_view(renderer, sample, device)
        if legacy_row:
            target = rgb(legacy_row['png'], (1920,1080)).to(device)
        return inputs, sample['x_gray'][None].to(device), sample['x_d'][None].to(device), target, mask
    def loss_for(data):
        inputs, gray_image, depth, target, mask = data
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            prediction = model(inputs, gray_image, depth)
            loss = masked_mae(prediction, target, mask) + .05 * edge_mae(prediction, target, mask)
        assert torch.isfinite(loss)
        return loss
    def write_checkpoint(path, epoch, score):
        tmp = path.with_suffix('.tmp')
        torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch, 'best_val_loss': score,
                    'config': {'architecture': ARCHITECTURE, 'source_checkpoint_sha256': checkpoint_hash,
                               'training_plan_sha256': sha(out / 'plan.json')}}, tmp)
        tmp.replace(path)
    # Smoke all three data sources, verify finite gradients and a round-trip save.
    smoke_sources = [lambda: original(plan['indices']['train'][0]), lambda: moved(pairs['rows'][0]),
                     lambda: original(indices[legacy['frames'][0]['sample_id']], legacy['frames'][0])]
    for prepare in smoke_sources:
        data = prepare()
        loss = loss_for(data); (loss / 3).backward()
        del loss, data
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max().item() > 0 for g in grads)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    write_checkpoint(out / 'smoke.pt', 0, 0.)
    restored = load_checkpoint(out / 'smoke.pt', device)
    assert all(torch.equal(v.detach(), restored.state_dict()[k]) for k,v in model.state_dict().items())
    del restored, model, optimizer
    save_json(out / 'smoke.json', {'status': 'passed', 'plan_sha256': sha(out / 'plan.json'), 'sources': ['original','new_native','legacy_native']})
    if args.smoke_only:
        return
    # Discard smoke update; actual experiment starts from unchanged a78.
    model = load_checkpoint(source, device).eval().requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    best = float('inf')
    for epoch in (1,2):
        schedule = [('original',i) for i in plan['indices']['train']] + [('new',i) for i in range(35)] * 2 + [('legacy',i) for i in range(6)] * 2
        random.Random(20261119 + epoch).shuffle(schedule)
        optimizer.zero_grad(set_to_none=True)
        for n,(kind,index) in enumerate(schedule):
            row = legacy['frames'][index] if kind == 'legacy' else None
            data = moved(pairs['rows'][index]) if kind == 'new' else original(indices[row['sample_id']], row) if row else original(index)
            loss = loss_for(data); (loss / min(4, len(schedule) - (n//4)*4)).backward()
            if (n+1)%4 == 0 or n+1 == len(schedule):
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            if n%8 == 0:
                save_json(out / 'progress.json', {'phase':'training','epoch':epoch,'complete':n+1,'total':len(schedule),'loss':float(loss.detach()),'time':time.time()})
            del loss, data
        scores = []
        with torch.no_grad():
            for index in plan['indices']['validation']:
                inputs, gray_image, depth, target, mask = original(index)
                scores.append(float(masked_mae(model(inputs, gray_image, depth), target, mask)))
        score = sum(scores)/len(scores)
        write_checkpoint(out / 'latest.pt', epoch, score)
        if score < best:
            best = score; write_checkpoint(out / 'best.pt', epoch, score)
        save_json(out / 'progress.json', {'phase':'epoch_complete','epoch':epoch,'validation_mae':score,'best':best,'time':time.time()})
    save_json(out / 'summary.json', {'status':'complete','best_sha256':sha(out / 'best.pt'), 'best_validation_mae':best,
                                    'epochs':2, 'plan_sha256':sha(out / 'plan.json')})

if __name__ == '__main__':
    main()
