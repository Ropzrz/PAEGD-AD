"""Measure the joint Vulkan Oodle and PyTorch footprint on historical inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import threading


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--gpu', type=int, required=True, choices=range(4))
    args = parser.parse_args()
    root = args.root.resolve()
    old = root / 'experiments/ue_surface_gradient_20261105'
    loop = root / 'experiments/prn_ue_loop_20261103'
    sys.path[:0] = [str(old / 'code'), str(loop / 'code'), str(root / 'code')]
    from run_aux_capture import BASE, save
    from freeze_inputs import load
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    evidence = out / 'admission.json'
    excluded = ','.join(str(i) for i in range(4) if i != args.gpu)
    subprocess.run([sys.executable, str(BASE / 'select_ue_guarded_gpu.py'), '--min-free-mib', '10000',
                    '--stable-seconds', '20', '--exclude-gpus', excluded, '--output', str(evidence)], check=True)
    gpu = load(evidence)
    uid = gpu['chosen']['uuid']
    os.environ['CUDA_VISIBLE_DEVICES'] = uid
    import torch
    from ultralytics import YOLO
    from runtime_inputs import anchors, initial_sources, mip_chain, rgb, save_texture
    from surface_codec import CodecSession
    from surface_prior import SurfacePrior
    from texture_update import texture_png_tensor, update

    done = threading.Event()
    observations = []

    def poll():
        while not done.is_set():
            data = subprocess.check_output(
                ['nvidia-smi', '--id=' + uid, '--query-gpu=memory.used,memory.free',
                 '--format=csv,noheader,nounits'], text=True)
            used, free = map(int, data.split(','))
            observations.append({'used_mib': used, 'free_mib': free})
            done.wait(.25)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    worker = None
    trials = {}
    try:
        torch.set_num_threads(3)
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.25, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        worker = CodecSession(out / 'codec', 4, gpu=gpu)
        ids = ['1541', '0608']
        frozen = load(old / 'input_freeze.json')
        visible = load(old / 'visible_uv_freeze.json')
        legacy = load(loop / 'selected_texture_freeze.json')
        initial_entry = load(legacy['initial_codec_entry'])
        assert initial_entry['png_sha256'] == frozen['initial_texture']['png_sha256']
        initial = rgb(initial_entry['png'], (512, 512)).cuda()
        sources = initial_sources(frozen, visible)
        gain = torch.tensor(load(old / 'color_response_review.json')['gain_RGB'])
        surfaces = anchors(visible, {sid: sources[sid] for sid in ids}, initial_entry, gain)
        surfaces = {sid: {k: value.cuda() if torch.is_tensor(value) else value for k, value in row.items()}
                    for sid, row in surfaces.items()}
        prior = SurfacePrior(ids)
        detector = YOLO(str(root / 'yolov8x.pt')).model.cuda().float().eval().requires_grad_(False)
        old_state = load(old / 'run/initial_admission/admission.json')['rows']
        state = {sid: {domain: {
            'scores': torch.tensor(old_state[sid][domain]['raw_scores_region_vehicle'], device='cuda'),
            'cleared': torch.tensor(old_state[sid][domain]['I_cleared_region_vehicle'], device='cuda')}
            for domain in ('PRN', 'UE')} for sid in ids}
        levels = set(prior.levels.values()) | {row['resident_level'] for row in surfaces.values()}
        for route in ('A', 'B'):
            param = torch.nn.Parameter(initial.clone())
            optimizer = torch.optim.Adam([param])
            entry = initial_entry
            trials[route] = []
            for step in (1, 2):
                mips = {key: mip.cuda() for key, mip in mip_chain(entry, levels).items()}
                row = update(step, ids, param, optimizer, detector, prior, mips, state,
                             route=route, surfaces=surfaces if route == 'B' else None)
                assert worker.process.poll() is None
                png = out / f'probe_{route}_{step}.png'
                save_texture(png, texture_png_tensor(param))
                entry = worker.encode(png, png.with_suffix('.json'))
                trials[route].append({**row, 'texture_sha256': entry['png_sha256']})
                del mips
            del param, optimizer
        worker.completed()
        prior.unchanged()
    finally:
        done.set()
        thread.join(timeout=10)
        if worker:
            worker.abort()
        save(out / 'observations.json', {'samples': observations})
    result = {'scope': 'historical joint compatibility only, no formal attack commits',
              'device': args.gpu, 'trials': trials, 'samples': len(observations),
              'peak_delta_mib': max(row['used_mib'] for row in observations) - gpu['chosen']['used_mib'],
              'minimum_free_mib': min(row['free_mib'] for row in observations),
              'torch_peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20}
    save(out / 'result.json', result)
    print(result)


if __name__ == '__main__':
    main()
