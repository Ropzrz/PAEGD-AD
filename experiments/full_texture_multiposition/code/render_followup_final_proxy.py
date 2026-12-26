"""Render only the sealed BF/I/F textures on reviewed independent moved contexts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from initial_original_scores import admit
from plan_final_production import read, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('holdout', type=Path)
    parser.add_argument('selection', type=Path)
    parser.add_argument('production_queue', type=Path)
    parser.add_argument('selected_checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    experiments = root / 'experiments'
    surface = experiments / 'ue_surface_gradient_20261105'
    loop = experiments / 'prn_ue_loop_20261103'
    sys.path[:0] = [str(surface / 'code'), str(loop / 'code'), str(root / 'code')]
    from freeze_inputs import checked
    from run_aux_capture import save

    holdout, selection, queue, checkpoint = map(
        read, (args.holdout, args.selection, args.production_queue, args.selected_checkpoint))
    assert holdout['frozen_before_optimization'] and holdout['final_attack_results_read'] == 0
    assert selection['mode'] == 'final_texture_selection'
    assert queue['holdout_freeze_sha256'] == sha(args.holdout)
    assert queue['development_choice_sha256'] == sha(args.selection)
    assert set(holdout['views']) == {row['view_id'] for row in queue['queue']}
    assert not set(holdout['views']).intersection(selection['development_ids'])
    textures = queue['selected_textures']
    assert textures['F']['png_sha256'] == checkpoint['png_sha256'] == selection['F_png_sha256']
    assert (checkpoint['route'], checkpoint['step']) == (selection['selected']['route'], selection['selected']['step'])
    checked(checkpoint['codec_entry'], checkpoint['codec_entry_sha256'])
    legacy = read(loop / 'selected_texture_freeze.json')
    entries = {'BF': legacy['original_bf_codec_entry'], 'I': legacy['initial_codec_entry'],
               'F': checkpoint['codec_entry']}
    for condition, path in entries.items():
        checked(textures[condition]['png'], textures[condition]['png_sha256'])
        assert read(path)['png_sha256'] == textures[condition]['png_sha256']

    bindings = {str(p): sha(p) for p in (args.holdout, args.selection, args.production_queue,
                                        args.selected_checkpoint, *map(Path, entries.values()), Path(__file__))}
    assert len(holdout['views']) == 24
    assert {row['role'] for row in holdout['views'].values()} == {'reserve_2', 'reserve_4'}
    views = {}
    for sid, row in holdout['views'].items():
        assert row['visual_and_numeric_QA_passed'] and row['role'] in ('reserve_2', 'reserve_4')
        checked(row['context'], row['context_sha256'])
        context = read(row['context'])
        assert context['sample_id'] == sid and context['role'] == row['role'] and context['numeric_QA_passed']
        checked(context['geometry'], context['geometry_sha256'])
        for record in context['inputs'].values():
            checked(record['path'], record['sha256'])
        views[sid] = context
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(views, entries, textures, bindings, out, checked, save)


def run(views, entries, textures, bindings, out, checked, save):
    gpu = admit()
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    import numpy as np
    from PIL import Image
    import torch
    from a78_prior_execution import A78Prior
    from runtime_inputs import mip_chain

    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.18, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    prior = A78Prior([], device='cuda:0')
    prior.ids = tuple(views)
    prior.rows = views
    prior.cameras = {sid: {'geometry': row['geometry']} for sid, row in views.items()}
    levels = {sid: row['resident_level'] for sid, row in views.items()}
    result = {'inputs': bindings, 'gpu': gpu, 'frames': [],
              'mip_policy': 'Frozen neutral-production residency for each moved context, all conditions.'}
    for condition, entry in entries.items():
        folder = out / condition
        folder.mkdir(exist_ok=True)
        mips = {level: value.cuda() for level, value in mip_chain(read(entry), levels.values()).items()}
        for sid, level in levels.items():
            assert sid.replace('_', '').isalnum()
            image = folder / f'{sid}.png'
            receipt = folder / f'{sid}.json'
            if receipt.exists():
                row = read(receipt)
                assert row['inputs'] == bindings
                assert row['view_id'] == sid and row['condition'] == condition and row['resident_level'] == level
                checked(image, row['image']['sha256'])
            else:
                with torch.inference_mode():
                    rgb = prior.scene(sid, mips[level])
                    pixels = rgb[0].detach().clamp(0, 1).mul(255).round().to(torch.uint8).cpu().permute(1, 2, 0)
                temp = image.with_suffix('.tmp')
                Image.fromarray(np.asarray(pixels)).save(temp, format='PNG')
                temp.replace(image)
                row = {'view_id': sid, 'condition': condition, 'domain': 'PRN',
                       'texture_sha256': textures[condition]['png_sha256'], 'resident_level': level,
                       'image': {'path': str(image), 'sha256': sha(image)}, 'inputs': bindings}
                save(receipt, row)
                del rgb, pixels
            result['frames'].append(row)
        del mips
    prior.unchanged()
    save(out / 'proxy_frames.json', result)


if __name__ == '__main__':
    main()
