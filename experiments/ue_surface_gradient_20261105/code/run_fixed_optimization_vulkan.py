"""Single 960-step execution after the real UE surface and color gates pass."""

import json
import os
from pathlib import Path
import traceback

from freeze_inputs import PREVIOUS, R, STAGE, checked, load, sha
from optimization_capture_vulkan import admit, capture_fixed
from run_aux_capture import save, utc


def read_execution_freeze():
    path = STAGE / 'execution_source_freeze.json'
    frozen = load(path)
    assert frozen['admitted'] and frozen['steps'] == 960 and frozen['checkpoints'] == [320, 640, 960]
    for filename, digest in frozen['bindings'].items():
        checked(filename, digest)
    return sha(path)


def execute(run, update_status):
    source_sha = read_execution_freeze()
    frozen = load(STAGE / 'input_freeze.json')
    uv = load(STAGE / 'visible_uv_freeze.json')
    response = load(STAGE / 'color_response_review.json')
    assert uv['all16_numeric_and_visual_QA_passed'] and response['passed']
    update_status('waiting_for_fixed_optimization_GPU', updates=0)
    gpu = admit(run, set(), stable_seconds=60)
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['chosen']['uuid']

    import sys
    import torch
    from ultralytics import YOLO
    sys.path.insert(0, str(R / 'code'))
    from attack_lit_gray_texture import letterbox_tensor
    from objectives import present, rank_checkpoint, strongest_scores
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
    save(run / 'development_BF_I_baselines.json', dev_baselines)
    i_dir = run / 'initial_admission'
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

    textures = run / 'texture_steps'
    textures.mkdir()
    checkpoints = []
    worker = CodecSession(run / 'codec', TOTAL_STEPS, gpu=gpu)
    own_pids = {os.getpid(), worker.process.pid}
    try:
        with (run / 'updates.jsonl').open('x', buffering=1) as stream:
            for step in range(1, TOTAL_STEPS + 1):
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
                proxy_rows, native_rows = {}, {}
                chains = mip_chain(entry, {prior.levels[sid] for sid in dev})
                with torch.no_grad():
                    for sid in dev:
                        path = checkpoint / f'{sid}_PRN.png'
                        save_texture_full_rgb(path, prior.scene(sid, chains[prior.levels[sid]].cuda()))
                        proxy_rows[sid] = {**formal.measure(path, sid), 'texture_sha256': entry['png_sha256']}
                torch.cuda.empty_cache()
                for sid in dev:
                    row = capture_checkpoint('development_checkpoints', sid, texture_freeze, own_pids)
                    native_rows[sid] = {**row, **formal.measure(row['png'], sid)}
                rank, outcomes = rank_checkpoint(dev, dev_baselines, proxy_rows, native_rows, step)
                candidate = {**texture_freeze, 'rank': list(rank), 'development': outcomes,
                             'proxy': proxy_rows, 'native': native_rows}
                save(checkpoint / 'development_result.json', candidate)
                checkpoints.append(candidate)
                if step < TOTAL_STEPS:
                    update_status('refreshing_fixed16_real_UE_anchors', updates=step)
                    anchor_sources = {sid: capture_checkpoint('anchor_refresh', sid,
                                                              texture_freeze, own_pids) for sid in opt}
                    surfaces = anchors(uv, anchor_sources, entry, gain)
                    save(checkpoint / 'anchor_refresh.json', {'anchor_rows': anchor_sources,
                                                              'same_texture_sha256': entry['png_sha256']})
        worker.completed()
    except BaseException:
        worker.abort()
        raise
    prior.unchanged()
    assert all(torch.equal(detector_before[k], v.detach().cpu()) for k, v in detector.state_dict().items())
    assert all(parameter.grad is None for parameter in detector.parameters())
    assert read_execution_freeze() == source_sha
    assert [row['step'] for row in checkpoints] == list(CHECKPOINTS)
    chosen = min(checkpoints, key=lambda row: row['rank'])
    choice = {k: chosen[k] for k in ('step', 'png', 'png_sha256', 'codec_entry', 'codec_entry_sha256')}
    choice.update(steps_completed=TOTAL_STEPS, source_freeze_sha256=source_sha, method_frozen=True,
                  checkpoint_ranks={str(row['step']): row['rank'] for row in checkpoints})
    with (run / 'choice.json').open('x') as out:
        json.dump(choice, out, indent=2)
    update_status('fixed960_and_single_choice_complete_pending_independent_test', updates=TOTAL_STEPS, choice=choice)


def save_texture_full_rgb(path, image):
    import torch
    from PIL import Image
    assert image.shape == (1, 3, 1080, 1920) and torch.isfinite(image).all()
    pixels = image.detach()[0].mul(255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    with path.open('xb') as out:
        Image.fromarray(pixels).save(out, format='PNG')


def capture_checkpoint(role, sid, texture, own_pids):
    request = {'role': role, 'sample_id': sid, 'condition': f'C{texture["step"]:04d}', 'repeat': 1,
               'step': texture['step'], 'png': texture['png'], 'png_sha256': texture['png_sha256']}
    return capture_fixed(STAGE / f'{role}_{sid}_C{texture["step"]:04d}', request, own_pids)


if __name__ == '__main__':
    read_execution_freeze()
    run = STAGE / 'run'
    run.mkdir(exist_ok=False)
    state = {'pid': os.getpid(), 'created_utc': utc(), 'updates': 0}

    def update_status(status, **fields):
        state.update(status=status, updated_utc=utc(), **fields)
        save(run / 'status.json', state)

    try:
        execute(run, update_status)
    except BaseException:
        update_status('stopped_preserve_fixed_run_evidence', error=traceback.format_exc())
        raise
