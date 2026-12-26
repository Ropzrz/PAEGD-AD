"""Capture frozen training pairs on physical GPU 2 with per-frame receipts."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from native_launch_lock import admitted_native_launch
from render_gray_witnesses import inspect, read
from render_moved_gray_batch import COMPLETE, WAITING, prior_status

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('queue', type=Path)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    root, queue_path = args.root.resolve(), args.queue.resolve()
    out = queue_path.parent
    sys.path[:0] = [str(root / 'experiments/ue_surface_gradient_20261105/code'),
                   str(root / 'experiments/prn_ue_loop_20261103/code/native_adapter')]
    from draw_capture_core import render
    from freeze_inputs import sha
    from run_aux_capture import BASE, save
    queue = read(queue_path)
    assert queue['kind'] == 'paired_retrain_capture'
    assert len(queue['queue']) == queue['planned_native_frames'] == 35
    assert len({(r['view_id'], r['condition']) for r in queue['queue']}) == 35
    queue_sha = sha(queue_path)
    selector = root / 'experiments/full_texture_multiposition/execution_main/launch_logs/long_gpu54_admission_probe.py'
    def idle(folder):
        while True:
            evidence = folder / f'admission_{time.time_ns()}.json'
            try:
                proc = subprocess.run(['python3', str(selector), '--min-free-mib', '20000',
                    '--stable-seconds', '60', '--exclude-gpus', '0,1', '--output', str(evidence)], timeout=420)
                if proc.returncode == 0 and evidence.exists():
                    data = read(evidence)
                    if data.get('chosen') and data['chosen']['physical_index'] == 2 and not data['chosen']['foreign_pids_at_admission']:
                        return data
            except subprocess.TimeoutExpired:
                pass
            time.sleep(30)
    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = queue['queue'][:args.limit or None]
        for i, item in enumerate(records):
            path = Path(item['plan'])
            assert path.parent.parent == out and sha(path) == item['plan_sha256']
            plan, folder = read(path), path.parent
            job, = plan['jobs']
            assert job['sample_id'] == item['view_id'] and job['variant'] == item['condition']
            assert plan['stage_request']['role'] == 'train_new'
            assert sha(job['texture_replay']['png']) == job['texture_replay']['png_sha256']
            receipt = folder / 'production_receipt.json'
            if receipt.exists():
                result = read(receipt)
                assert result['queue_sha256'] == queue_sha and result['plan_sha256'] == sha(path)
                assert sha(result['png']) == result['sha256']
                continue
            state = prior_status(folder)
            if state != COMPLETE:
                if state not in (None, WAITING):
                    raise RuntimeError(f'Existing attempt requires review: {folder}: {state}')
                save(out / 'worker.json', {'status': 'waiting_or_rendering', 'index': i, 'active': folder.name, 'queue_sha256': queue_sha})
                with admitted_native_launch(folder, BASE / 'guarded_collection.lock', idle) as gpu:
                    if state == WAITING:
                        (folder / 'status.json').rename(folder / 'waiting_status.json')
                    render(folder, preflight_callback=lambda *_: gpu)
            result = inspect(folder, plan, sha)
            result.update(queue_sha256=queue_sha, plan_sha256=sha(path), texture_sha256=job['texture_replay']['png_sha256'], condition=item['condition'])
            save(receipt, result)
        save(out / 'worker.json', {'status': 'requested_prefix_complete_pending_visual_QA', 'count': len(records), 'queue_sha256': queue_sha})

if __name__ == '__main__':
    main()
