"""Single 960-step execution after the real UE surface and color gates pass."""

import json
import os
from pathlib import Path
import traceback

from freeze_inputs import PREVIOUS, R, STAGE, checked, load, sha
from optimization_capture_vulkan import admit
from run_aux_capture import save, utc


def read_execution_freeze():
    path = STAGE / 'execution_source_freeze.json'
    frozen = load(path)
    assert frozen['admitted'] and frozen['steps'] == 960 and frozen['checkpoints'] == [320, 640, 960]
    for filename, digest in frozen['bindings'].items():
        checked(filename, digest)
    return sha(path)


def execute(run, update_status, start):
    source_sha = read_execution_freeze()
    frozen = load(STAGE / 'input_freeze.json')
    uv = load(STAGE / 'visible_uv_freeze.json')
    response = load(STAGE / 'color_response_review.json')
    assert uv['all16_numeric_and_visual_QA_passed'] and response['passed']
    prefix = [load_line for load_line in (json.loads(line) for line in (run / 'updates.jsonl').read_text().splitlines())]
    assert [row['step'] for row in prefix] == list(range(1, start + 1))
    update_status('waiting_for_fixed_optimization_GPU', updates=start)
    gpu = admit(run, set(), stable_seconds=60)
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['chosen']['uuid']

    import sys
    import torch
    from ultralytics import YOLO
    sys.path.insert(0, str(R / 'code'))
    from attack_lit_gray_texture import letterbox_tensor
    from objectives import present, strongest_scores
    from optimization_step import CHECKPOINTS, TOTAL_STEPS, rgb_texture, scheduled_views, step_update
    from runtime_inputs import anchors, historical_development, initial_sources, mip_chain, rgb, save_texture
    from surface_codec import CodecSession
    from surface_math import anchored_rgb
    from surface_metrics import evaluator
    from surface_prior import SurfacePrior

    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    opt, dev = frozen['optimization_ids'], frozen['development_ids']
    prior = SurfacePrior(opt + dev)
    formal = evaluator()
    detector = YOLO(str(R / 'yolov8x.pt')).model.cuda().float().eval().requires_grad_(False)
    detector_before = {key: value.detach().cpu().clone() for key, value in detector.state_dict().items()}
    prior_selection = load(PREVIOUS / 'selected_texture_freeze.json')
    entry = load(prior_selection['initial_codec_entry'])
    assert entry['png_sha256'] == frozen['initial_texture']['png_sha256']
    initial_path = Path(frozen['initial_texture']['png'])
    initial = rgb(initial_path, (512, 512)).cuda()
    coefficients = torch.nn.Parameter(torch.zeros((1, 3, 64, 64), device=initial.device))
    optimizer = torch.optim.Adam([coefficients], lr=1 / 255)
    assert torch.equal(rgb_texture(initial, coefficients).detach().mul(255).round(), initial.mul(255).round())
    gain = torch.tensor(response['gain_RGB'], dtype=torch.float32)
    anchor_sources = initial_sources(frozen, uv)
    surfaces = anchors(uv, anchor_sources, entry, gain)
    dev_baselines = historical_development(frozen)
    assert dev_baselines == load(run / 'development_BF_I_baselines.json')
    i_dir = STAGE / 'runtime_R01_4834' / f'admission_from_{start:04d}'
    i_dir.mkdir()
    i_state, initial_rows = {}, {}
    initial_mips = mip_chain(entry, prior.levels.values())
    update_status('checking_real_I_anchor_and_GPU_detector_contract', updates=0, gpu=gpu['chosen'])
    with torch.no_grad():
        for sid in opt:
            surface = {k: v.cuda() if torch.is_tensor(v) else v for k, v in surfaces[sid].items()}
            rendered = anchored_rgb(surface['rgb'], surface['indices'], surface['uv'], surface['anchor_mip'],
                                    surface['anchor_mip'], surface['gain'])
            assert torch.equal(rendered, surface['rgb'])
            proxy = prior.scene(sid, initial_mips[prior.levels[sid]].cuda())
            path = i_dir / f'{sid}_PRN_I.png'
            save_texture_full_rgb(path, proxy)
            i_state[sid], initial_rows[sid] = {}, {}
            for domain, image, file in [('PRN', proxy, path), ('UE', rendered, anchor_sources[sid]['png'])]:
                row = formal.measure(file, sid)
                scores = strongest_scores(detector(letterbox_tensor(image, 640)), prior.targets[sid])
                assert float((scores[0] - row['max_all_candidate']).abs()) <= 1e-4
                cleared = [not present(row, kind) for kind in ('region', 'vehicle')]
                i_state[sid][domain] = {'scores': scores, 'cleared': torch.tensor(cleared, device=initial.device)}
                initial_rows[sid][domain] = {'raw_scores_region_vehicle': scores.cpu().tolist(),
                                              'I_cleared_region_vehicle': cleared, 'formal': row}
    save(i_dir / 'admission.json', {'all16_exact_anchor_identity': True, 'all_GPU_raw_region_errors_within': 1e-4,
                                    'rows': initial_rows, 'source_freeze_sha256': source_sha})
    del surface, rendered, proxy, image, scores
    torch.cuda.empty_cache()

    previous = run / f'checkpoint_{start:04d}'
    state = torch.load(previous / 'state.pt', map_location=initial.device, weights_only=True)
    assert state['step'] == start
    coefficients.data.copy_(state['coefficients'])
    optimizer.load_state_dict(state['optimizer'])
    parameter_state, = optimizer.state.values()
    assert int(parameter_state['step']) == start
    texture_freeze = load(previous / 'texture_freeze.json')
    entry = load(texture_freeze['codec_entry'])
    checked(texture_freeze['png'], texture_freeze['png_sha256'])
    assert entry['png_sha256'] == texture_freeze['png_sha256']
    assert torch.equal(rgb_texture(initial, coefficients).detach().mul(255).round().cpu(),
                       rgb(Path(texture_freeze['png']), (512,512)).mul(255).round())
    refreshed = load(previous / 'anchor_refresh.json')
    assert refreshed['same_texture_sha256'] == entry['png_sha256']
    surfaces = anchors(uv, refreshed['anchor_rows'], entry, gain)
    for sid in opt:
        for domain in ('PRN', 'UE'):
            original = load(run / 'initial_admission/admission.json')['rows'][sid][domain]
            assert i_state[sid][domain]['cleared'].cpu().tolist() == original['I_cleared_region_vehicle']
            assert torch.allclose(i_state[sid][domain]['scores'].cpu(),
                                  torch.tensor(original['raw_scores_region_vehicle']), atol=1e-4, rtol=0)
    save(i_dir / 'restoration.json', {'start': start, 'Adam_step': start,
                                    'state_sha256': sha(previous / 'state.pt'),
                                    'texture_sha256': entry['png_sha256'],
                                    'restored_texture_RGB8_identical': True})
    textures = run / 'texture_steps'
    stop = start + 320
    worker = CodecSession(run / f'codec_{start+1:04d}_{stop:04d}', 320, gpu=gpu)
    own_pids = {os.getpid(), worker.process.pid}
    try:
        with (run / 'updates.jsonl').open('a', buffering=1) as stream:
            for step in range(start + 1, stop + 1):
                views = scheduled_views(step, opt)
                levels = {prior.levels[sid] for sid in views} | {surfaces[sid]['resident_level'] for sid in views}
                mips = {key: value.cuda() for key, value in mip_chain(entry, levels).items()}
                active = {sid: {k: v.cuda() if torch.is_tensor(v) else v for k, v in surfaces[sid].items()}
                          for sid in views}
                receipt = step_update(step, opt, initial, coefficients, optimizer, detector, prior, mips, active, i_state)
                del mips, active
                texture = textures / f'{step:04d}.png'
                save_texture(texture, rgb_texture(initial, coefficients).detach())
                entry_path = textures / f'{step:04d}_codec.json'
                entry = worker.encode(texture, entry_path)
                stream.write(json.dumps({**receipt, 'texture_sha256': entry['png_sha256'],
                                         'codec_entry': str(entry_path), 'codec_entry_sha256': sha(entry_path)}) + '\n')
                if step % 10 == 0:
                    update_status('optimizing_fixed960', updates=step)
                if step not in CHECKPOINTS:
                    continue
                checkpoint = run / f'checkpoint_{step:04d}'
                checkpoint.mkdir()
                texture_freeze = {'step': step, 'png': str(texture), 'png_sha256': entry['png_sha256'],
                                  'codec_entry': str(entry_path), 'codec_entry_sha256': sha(entry_path),
                                  'source_freeze_sha256': source_sha}
                save(checkpoint / 'texture_freeze.json', texture_freeze)
                torch.save({'coefficients': coefficients.detach().cpu(), 'optimizer': optimizer.state_dict(),
                            'step': step}, checkpoint / 'state.pt')
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                update_status('capturing_fixed_development_checkpoint', updates=step)
                chains = mip_chain(entry, {prior.levels[sid] for sid in dev})
                with torch.no_grad():
                    for sid in dev:
                        path = checkpoint / f'{sid}_PRN.png'
                        save_texture_full_rgb(path, prior.scene(sid, chains[prior.levels[sid]].cuda()))
        worker.completed()
    except BaseException:
        worker.abort()
        raise
    prior.unchanged()
    assert all(torch.equal(detector_before[k], v.detach().cpu()) for k, v in detector.state_dict().items())
    assert all(parameter.grad is None for parameter in detector.parameters())
    assert read_execution_freeze() == source_sha
    update_status('segment_complete_pending_isolated_development_and_anchors', updates=stop)


def save_texture_full_rgb(path, image):
    import torch
    from PIL import Image
    assert image.shape == (1, 3, 1080, 1920) and torch.isfinite(image).all()
    pixels = image.detach()[0].mul(255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    with path.open('xb') as out:
        Image.fromarray(pixels).save(out, format='PNG')



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, choices=(320,640), required=True)
    args = parser.parse_args()
    revision = STAGE / 'runtime_R01_4834'
    for filename, digest in load(revision / 'segment_sources.json')['bindings'].items():
        checked(filename, digest)
    run = STAGE / 'run'
    state = {'pid': os.getpid(), 'created_utc': utc(), 'updates': args.start}
    def update_status(status, **fields):
        state.update(status=status, updated_utc=utc(), **fields)
        save(revision / f'segment_from_{args.start:04d}_status.json', state)
    try:
        execute(run, update_status, args.start)
    except BaseException:
        update_status('stopped_preserve_segment', error=traceback.format_exc())
        raise
