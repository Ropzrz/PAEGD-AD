"""Score the eight frozen development cameras at each of the eight route checkpoints."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from initial_original_scores import admit
from select_development_texture import ROUTES, STEPS, read, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('execution', type=Path)
    parser.add_argument('route_A', type=Path)
    parser.add_argument('route_B', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    e = root / 'experiments'
    old = e / 'ue_surface_gradient_20261105'
    loop = e / 'prn_ue_loop_20261103'
    sys.path[:0] = [str(old / 'code'), str(loop / 'code'), str(root / 'code')]
    from freeze_inputs import checked
    from run_aux_capture import save

    execution = read(args.execution)
    execution_sha = sha(args.execution)
    for path, digest in execution['bindings'].items():
        checked(path, digest)
    frozen = read(old / 'input_freeze.json')
    ids = execution['development_ids']
    assert ids == frozen['development_ids'] and len(ids) == len(set(ids)) == 8
    assert not set(ids).intersection(set(execution['training_rows']) | set(execution['heldout_ids']))
    candidates = []
    for route, folder in zip(ROUTES, (args.route_A, args.route_B)):
        for step in STEPS:
            path = folder / f'checkpoint_{step:04d}.json'
            checkpoint = read(path)
            assert checkpoint['execution_sha256'] == execution_sha
            assert checkpoint['step'] == step and checkpoint['route'] == route
            checked(checkpoint['png'], checkpoint['png_sha256'])
            checked(checkpoint['codec_entry'], checkpoint['codec_entry_sha256'])
            entry = read(checkpoint['codec_entry'])
            assert entry['png_sha256'] == checkpoint['png_sha256']
            candidates.append((route, step, checkpoint, entry, sha(path)))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(ids, frozen, execution_sha, candidates, out, save)


def evaluate(ids, frozen, execution_sha, candidates, out, save):
    gpu = admit()
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    import numpy as np
    from PIL import Image
    import torch
    from freeze_inputs import checked
    from runtime_inputs import historical_development, mip_chain
    from surface_metrics import evaluator
    from surface_prior import SurfacePrior

    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.18, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    prior = SurfacePrior(ids)
    measure = evaluator()
    old = historical_development(frozen)
    baselines = {c: {'PRN': {}, 'UE': {}} for c in ('BF', 'I')}
    for sid in ids:
        for condition in ('BF', 'I'):
            for domain, row in zip(('PRN', 'UE'), old[sid][condition][:2]):
                baselines[condition][domain][sid] = {
                    **row, 'view_id': sid, 'official_detections': row['detections']}
    result = {'role': 'fixed_development_only', 'development_ids': ids, 'baselines': baselines,
              'baseline_texture_sha256': {c: baselines[c]['PRN'][ids[0]]['texture_sha256'] for c in ('BF', 'I')},
              'execution_sha256': execution_sha, 'candidates': []}
    for route, step, checkpoint, entry, checkpoint_sha in candidates:
        folder = out / f'{route}_{step:04d}'
        folder.mkdir(exist_ok=True)
        mips = {level: data.cuda() for level, data in mip_chain(entry, prior.levels.values()).items()}
        rows = {}
        for sid in ids:
            receipt = folder / f'{sid}.json'
            image_path = folder / f'{sid}.png'
            if receipt.exists():
                row = json.loads(receipt.read_bytes())
                assert row['checkpoint_sha256'] == checkpoint_sha and row['view_id'] == sid
                checked(image_path, row['png_sha256'])
            else:
                with torch.inference_mode():
                    image = prior.scene(sid, mips[prior.levels[sid]])
                    array = image[0].detach().clamp(0, 1).mul(255).round().to(torch.uint8).cpu().permute(1, 2, 0)
                temporary = image_path.with_suffix('.tmp')
                Image.fromarray(np.asarray(array)).save(temporary, format='PNG')
                temporary.replace(image_path)
                row = measure.measure(image_path, sid)
                row.update(view_id=sid, official_detections=row['detections'],
                           texture_sha256=checkpoint['png_sha256'], checkpoint_sha256=checkpoint_sha)
                save(receipt, row)
                del image, array
            rows[sid] = row
        result['candidates'].append({
            'route': route, 'step': step, 'png': checkpoint['png'], 'png_sha256': checkpoint['png_sha256'],
            'checkpoint_sha256': checkpoint_sha, 'PRN': rows})
        del mips
    prior.unchanged()
    save(out / 'proxy_development_inputs.json', result)


if __name__ == '__main__':
    main()
