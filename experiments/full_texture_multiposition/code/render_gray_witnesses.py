"""Render one production neutral witness per moved position under the UE lock."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import sys

from PIL import Image


def read(path):
    return json.loads(path.read_bytes())


def inspect(folder, plan, sha):
    job, = plan['jobs']
    label = job['label']
    prefix = folder / label
    status = read(folder / 'status.json')
    editor = read(prefix.with_name(label + '_editor_result.json'))
    binding = read(prefix.with_name(label + '_texture_binding.json'))
    post = read(prefix.with_name(label + '_post_draw.json'))
    trace = [json.loads(line) for line in prefix.with_name(label + '_draw_trace.jsonl').read_text().splitlines()
             if line.strip()]
    trace = [row for row in trace if row['unscaled_view_width'] == 1920
             and row['unscaled_view_height'] == 1080 and not row['scene_capture']][-10:]
    assert len(trace) == 10
    width, = {row['rhi_width'] for row in trace}
    level = round(math.log2(512 / width))
    assert 0 <= level <= 9 and width == 512 // 2**level
    position = plan['stage_request']['camera_location_cm']
    for row in trace:
        assert all(abs(row['origin_' + axis] - value) < 1e-3 for axis, value in zip('xyz', position))
        assert row['rhi_height'] == width and abs(row['view_material_texture_mip_bias'] + .3) < 1e-6
    assert status['status'] == 'completed_awaiting_quality_and_memory_review'
    assert status['plan_sha256'] == sha(folder / 'plan.json')
    assert editor['native_success'] and editor['profile_sha256'] == plan['profile_sha256']
    assert editor['effective_settings']['cvars'] == plan['profile']['cvars']
    assert binding['png_sha256'] == job['texture_replay']['png_sha256']
    assert binding['srgb'] and binding['address'] == 'repeat' and not binding['assets_saved']
    assert {item['slot'] for item in binding['bindings']} == {0, 3}
    assert post['success'] and not post['assets_saved'] and post['rhi_format'] == 'PF_DXT1'
    assert post['rhi_srgb_flag'] and post['rhi_width'] == post['rhi_height'] == width
    row = status['results'][label]
    png = folder / 'images' / label / 'gray.0000.png'
    assert sha(png) == row['sha256']
    with Image.open(png) as image:
        assert image.size == (1920, 1080)
        image.verify()
    return {'view_id': job['sample_id'], 'png': str(png), 'sha256': row['sha256'],
            'resident_level': level, 'camera_location_cm': position,
            'status': 'native_contract_pass_pending_visual_and_truck_QA'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('plans', type=Path)
    args = parser.parse_args()
    experiments = args.root / 'experiments'
    sys.path[:0] = [str(experiments / 'ue_surface_gradient_20261105/code'),
                    str(experiments / 'prn_ue_loop_20261103/code/native_adapter')]
    from draw_capture_core import render
    from run_aux_capture import BASE, idle_gpu, save
    from freeze_inputs import sha

    queue = read(args.plans / 'queue.json')
    witnesses = {}
    for sid in queue['views']:
        folder = args.plans / sid
        plan = read(folder / 'plan.json')
        witnesses.setdefault(plan['stage_request']['role'], (folder, plan))
    with (args.plans / 'witness_worker.lock').open('a') as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for role, (folder, plan) in witnesses.items():
            receipt = folder / 'witness_receipt.json'
            if receipt.exists():
                continue
            status_file = folder / 'status.json'
            if status_file.exists() and read(status_file)['status'] != 'waiting_for_idle_GPU_20000MiB_60s':
                raise RuntimeError(f'Prior attempt exists for {folder.name}; inspect before retry')
            save(args.plans / 'witness_worker.json', {'status': 'waiting_for_gpu', 'role': role, 'view': folder.name})
            gpu = idle_gpu(folder)
            with (BASE / 'guarded_collection.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                # Revalidate the selection inside the shared UE lock before launching.
                gpu = idle_gpu(folder)
                if status_file.exists():
                    status_file.rename(folder / 'waiting_status.json')
                render(folder, preflight_callback=lambda *_: gpu)
            save(receipt, inspect(folder, plan, sha))
        save(args.plans / 'witness_worker.json', {'status': 'all_three_native_witnesses_ready_for_visual_QA'})


if __name__ == '__main__':
    main()
