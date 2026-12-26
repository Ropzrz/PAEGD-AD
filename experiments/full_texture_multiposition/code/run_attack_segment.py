"""Run one fixed full-texture route segment, resuming from its last committed Adam state."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import uuid


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('execution', type=Path)
    parser.add_argument('route', choices=('A', 'B'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--anchors', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    stage = root / 'experiments/full_texture_multiposition'
    surface = root / 'experiments/ue_surface_gradient_20261105'
    loop = root / 'experiments/prn_ue_loop_20261103'
    sys.path[:0] = [str(surface / 'code'), str(loop / 'code'), str(root / 'code')]
    from freeze_inputs import checked, sha
    from optimization_capture_vulkan import admit
    from run_aux_capture import save

    spec = read(args.execution)
    execution_sha = sha(args.execution)
    for path, digest in spec['bindings'].items():
        checked(path, digest)
    schedule_file = Path(spec['schedule'])
    checked(schedule_file, spec['schedule_sha256'])
    schedule = read(schedule_file)['schedule']
    rows = spec['training_rows']
    assert len(schedule) == 4000 and {r['role'] for r in rows.values()} == {'train', 'train_new'}
    assert not set(rows).intersection(spec['development_ids'] + spec['heldout_ids'])
    assert all(len(r['views']) == len(set(r['views'])) == 2 for r in schedule)
    assert set(sid for row in schedule for sid in row['views']) == set(rows)
    assert [r['step'] for r in schedule] == list(range(1, 4001))
    assert set(spec['initial_scores']) == set(rows)
    assert (args.route == 'B') == (args.anchors is not None)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, stage, spec, execution_sha, schedule, output, admit, checked, sha, save)


def run(args, stage, spec, execution_sha, schedule, output, admit, checked, sha, save):
    latest = output / 'commit.json'
    resume = read(latest) if latest.is_file() else None
    if resume:
        assert resume['execution_sha256'] == execution_sha and resume['route'] == args.route
        checked(resume['state'], resume['state_sha256'])
        checked(resume['codec_entry'], resume['codec_entry_sha256'])
        committed_receipt = Path(resume['png']).with_suffix('.json')
        assert read(committed_receipt) == resume
    start = resume['step'] if resume else 0
    if start == 4000:
        return
    base = (start // 1000) * 1000
    end = base + 1000
    anchor_spec = None
    anchor_sha = None
    if args.anchors:
        anchor_sha = sha(args.anchors)
        anchor_spec = read(args.anchors)
        assert anchor_spec['execution_sha256'] == execution_sha and anchor_spec['step'] == base
        assert anchor_spec['technical_QA_passed'] and set(anchor_spec['sources']) == set(spec['anchor_ids'])
        assert set(anchor_spec['sources']) <= set(spec['training_rows'])
        if start > base:
            assert resume['anchor_sha256'] == anchor_sha
        anchor_entry = read(anchor_spec['codec_entry'])
        checked(anchor_spec['codec_entry'], anchor_spec['codec_entry_sha256'])
        if base:
            checkpoint = read(output / f'checkpoint_{base:04d}.json')
            assert checkpoint['png_sha256'] == anchor_entry['png_sha256']
        else:
            assert anchor_entry['png_sha256'] == spec['initial_png_sha256']
        assert all(row['texture_sha256'] == anchor_entry['png_sha256'] for row in anchor_spec['sources'].values())

    attempt = output / f'attempt_{start:04d}_{uuid.uuid4().hex[:8]}'
    attempt.mkdir()
    save(output / 'status.json', {'status': 'waiting_for_GPU', 'step': start, 'attempt': str(attempt)})
    # Serialize initial reservation until the codec has actually acquired the card.
    with (stage / 'attack_GPU_reservation.lock').open('a') as reservation:
        fcntl.flock(reservation, fcntl.LOCK_EX)
        gpu = admit(attempt, set(), stable_seconds=60)
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu['chosen']['uuid']
        import torch
        from surface_codec import CodecSession
        torch.cuda.set_device(0)
        worker = CodecSession(attempt / 'codec', end - start, gpu=gpu)
    try:
        optimize(args, spec, execution_sha, schedule, output, attempt, resume, start, end,
                 anchor_spec, anchor_sha, gpu, worker, checked, sha, save)
        worker.completed()
    finally:
        worker.abort()


def optimize(args, spec, execution_sha, schedule, output, attempt, resume, start, end,
             anchor_spec, anchor_sha, gpu, worker, checked, sha, save):
    import numpy as np
    from PIL import Image
    import torch
    from ultralytics import YOLO
    from a78_prior_execution import A78Prior
    from attack_losses import letterbox_target, mask_target_box
    from runtime_inputs import anchors, mip_chain, rgb, save_texture
    from texture_update import texture_png_tensor, update

    device = 'cuda:0'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    rows = spec['training_rows']

    class Prior(A78Prior):
        def __init__(self):
            super().__init__([], device=device)
            self.ids = tuple(rows)
            self.rows = rows
            self.levels = {sid: row['resident_level'] for sid, row in rows.items()}
            self.cameras = {sid: {'geometry': row['geometry']} for sid, row in rows.items()}
            for sid, row in rows.items():
                checked(row['geometry'], row['geometry_sha256'])
                for item in row['inputs'].values():
                    checked(item['path'], item['sha256'])
                with Image.open(row['inputs']['target_mask']['path']) as image:
                    mask = torch.from_numpy(np.array(image.convert('L'), copy=True))[None, None].float() / 255
                self.targets[sid] = letterbox_target(mask_target_box(mask), (1080, 1920), 640)

    checked(spec['initial_png'], spec['initial_png_sha256'])
    checked(spec['initial_codec_entry'], spec['initial_codec_entry_sha256'])
    checked(spec['detector'], spec['detector_sha256'])
    initial = rgb(spec['initial_png'], (512, 512)).to(device)
    texture = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([texture], lr=2 / 255)
    entry = read(spec['initial_codec_entry'])
    assert entry['png_sha256'] == spec['initial_png_sha256']
    if resume:
        state = torch.load(resume['state'], map_location=device, weights_only=True)
        assert state['step'] == start
        with torch.no_grad():
            texture.copy_(state['texture'])
        optimizer.load_state_dict(state['optimizer'])
        assert int(optimizer.state[texture]['step']) == start
        entry = read(resume['codec_entry'])
        assert entry['png_sha256'] == resume['png_sha256']
        restored_bytes = texture_png_tensor(texture).detach().mul(255).round().to(torch.uint8).cpu()
        encoded_bytes = rgb(entry['png'], (512, 512)).mul(255).round().to(torch.uint8)
        assert torch.equal(restored_bytes, encoded_bytes)

    prior = Prior()
    detector = YOLO(spec['detector']).model.to(device).float().eval().requires_grad_(False)
    i_state = {
        sid: {domain: {key: torch.tensor(values, device=device) for key, values in scores.items()}
              for domain, scores in domains.items()}
        for sid, domains in spec['initial_scores'].items()
    }
    surfaces = {}
    if anchor_spec:
        surfaces = anchors({'surfaces': anchor_spec['surfaces']}, anchor_spec['sources'],
                           read(anchor_spec['codec_entry']), torch.tensor(spec['color_gain'], dtype=torch.float32))
        assert all('UE' in i_state[sid] for sid in surfaces)
    parent = None
    if resume:
        receipt_path = Path(resume['png']).with_suffix('.json')
        parent = {'path': str(receipt_path), 'sha256': sha(receipt_path)}
    for step in range(start + 1, end + 1):
        views = schedule[step - 1]['views']
        active = {sid: {key: value.to(device) if torch.is_tensor(value) else value
                        for key, value in surfaces[sid].items()} for sid in views if sid in surfaces}
        levels = {prior.levels[sid] for sid in views} | {row['resident_level'] for row in active.values()}
        mips = {level: mip.to(device) for level, mip in mip_chain(entry, levels).items()}
        for sid in views:
            prior.targets[sid] = prior.targets[sid].to(device)
        receipt = update(step, views, texture, optimizer, detector, prior, mips, i_state,
                         route=args.route, surfaces=active)
        del active, mips
        png = attempt / f'{step:04d}.png'
        save_texture(png, texture_png_tensor(texture).detach())
        entry_path = png.with_name(png.stem + '_codec.json')
        entry = worker.encode(png, entry_path)
        state_path = png.with_suffix('.pt')
        torch.save({'step': step, 'texture': texture.detach().cpu(),
                    'optimizer': optimizer.state_dict()}, state_path)
        commit = {**receipt, 'execution_sha256': execution_sha, 'anchor_sha256': anchor_sha,
                  'png': str(png), 'png_sha256': entry['png_sha256'],
                  'codec_entry': str(entry_path), 'codec_entry_sha256': sha(entry_path),
                  'state': str(state_path), 'state_sha256': sha(state_path), 'previous_receipt': parent}
        receipt_path = png.with_suffix('.json')
        save(receipt_path, commit)
        parent = {'path': str(receipt_path), 'sha256': sha(receipt_path)}
        if step == end:
            save(output / f'checkpoint_{step:04d}.json', commit)
        # Publish the resume point only after every artifact it depends on exists.
        save(output / 'commit.json', commit)
        save(output / 'status.json', {'status': 'checkpoint_ready' if step == end else 'optimizing',
                                     'step': step, 'gpu': gpu['chosen'], 'attempt': str(attempt)})
    prior.unchanged()


if __name__ == '__main__':
    main()
