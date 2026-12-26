"""Keep the frozen final UE queue running independently of its SSH launcher."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def locked(path):
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('worker', type=Path)
    args = parser.parse_args()
    root, run, worker = (path.resolve() for path in (args.root, args.run, args.worker))
    queue = run / 'final_ue/queue.json'
    frozen = hashlib.sha256(queue.read_bytes()).hexdigest()
    labels = [Path(row['plan']).parent.name for row in read(queue)['queue']]
    if len(labels) != 144 or len(set(labels)) != 144:
        parser.error('Expected the unique 144-frame production queue')
    logs = run / 'launch_logs'
    report = logs / 'final_ue_supervisor.json'
    env = dict(os.environ, TACO_GPU_SELECTOR=str(logs / 'long_gpu54_admission_probe.py'),
               TACO_GPU_REFRESH_TIMEOUT='90', TACO_ORIGINAL_MOUNT_NS=os.readlink('/proc/self/ns/mnt'))
    namespace = ['unshare', '--keep-caps', '--user', '--map-current-user', '--mount']
    common = [sys.executable, '-u', str(worker), str(root), str(queue)]
    main_state = queue.parent / 'production_worker.json'
    lanes = [
        ('serial', main_state, common + ['--serial-device', '2']),
        ('gpu1', queue.parent / 'isolated_tail_gpu1/production_worker.json',
         namespace + common + ['--isolated-tail-shard', '1', '--shard-device', '1']),
        ('gpu0', queue.parent / 'isolated_tail_gpu2/production_worker.json',
         namespace + common + ['--isolated-tail-shard', '2', '--shard-device', '0']),
    ]
    launches = {}
    children = {}
    prior_count = {}
    retries = {}
    transient = ('timed out', 'resource temporarily unavailable')
    done = 'finished_pending_final_visual_QA'
    with (logs / 'final_ue_supervisor.lock').open('a') as supervisor_lock:
        fcntl.flock(supervisor_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if hashlib.sha256(queue.read_bytes()).hexdigest() != frozen:
                raise RuntimeError('Frozen queue changed')
            missing = [label for label in labels if not (queue.parent / label / 'production_receipt.json').is_file()]
            serial = read(main_state)
            states = {}
            for name, state_path, command in lanes:
                state = read(state_path)
                if state and state['queue_sha256'] != frozen:
                    raise RuntimeError(f'Queue mismatch in {state_path}')
                status = state.get('status', 'not_started')
                active = state.get('active_frame')
                children_running = name in children and children[name].poll() is None
                if children_running or locked(state_path.with_suffix('.lock')):
                    states[name] = {'status': 'running', 'active_frame': active}
                    continue
                error = state.get('error', '')
                if name != 'serial' and (
                    status in (done, 'yielded_remaining_to_serial') or 'isolated admission buffer' in error
                ):
                    states[name] = {'status': 'returned_to_serial'}
                    continue
                if status == done:
                    states[name] = {'status': done}
                    continue
                if name != 'serial' and serial.get('status') != 'capturing_or_waiting':
                    states[name] = {'status': 'waiting_for_serial'}
                    continue
                count = len(state.get('frames', {}))
                if count > prior_count.get(name, -1):
                    retries[name] = 0
                    prior_count[name] = count
                if (status == 'stopped_pending_review' and not any(term in error.lower() for term in transient)
                        or retries.get(name, 0) >= 3):
                    states[name] = {'status': 'needs_review', 'error': error}
                    continue
                retries[name] = retries.get(name, 0) + 1
                path = logs / f'final_ue_supervised_{name}_{time.time_ns()}.log'
                with path.open('xb') as log:
                    child = subprocess.Popen(command, cwd=run, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                children[name] = child
                launches[name] = {'pid': child.pid, 'log': str(path)}
                states[name] = {'status': 'starting', 'active_frame': active}
            status = 'running'
            if serial.get('status') == done:
                status = 'complete_144_pending_visual_QA' if not missing else 'ended_with_missing_frames'
            elif states['serial']['status'] == 'needs_review':
                status = 'needs_review'
            temp = report.with_suffix('.tmp')
            temp.write_text(json.dumps({
                'status': status, 'supervisor_pid': os.getpid(), 'queue_sha256': frozen,
                'receipts': len(labels) - len(missing), 'missing_frames': missing,
                'workers': states, 'last_launches': launches, 'utc_epoch': time.time(),
            }, indent=2) + '\n')
            temp.replace(report)
            if status.startswith(('complete_', 'ended_')):
                return
            time.sleep(45)


if __name__ == '__main__':
    main()
