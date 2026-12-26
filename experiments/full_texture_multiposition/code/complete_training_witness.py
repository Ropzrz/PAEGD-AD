"""Continue the moved training witness through auxiliary draws and context QA."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from initial_original_scores import admit


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alive(launch):
    try:
        proc = Path(f"/proc/{launch['pid']}")
        argv = (proc / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        return argv == [os.fsencode(arg) for arg in launch['command']]
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    stage = root / 'experiments/full_texture_multiposition'
    out = args.output.resolve()
    out.mkdir(exist_ok=True)
    plans = stage / 'native_gray_plans'
    plan = next(plans / sid / 'plan.json' for sid in read(plans / 'queue.json')['views']
                if read(plans / sid / 'plan.json')['stage_request']['role'] == 'train_new')
    gray = plan.parent / 'witness_receipt.json'

    def status(name, **fields):
        tmp = out / 'status.tmp'
        tmp.write_text(json.dumps({'status': name, 'view': plan.parent.name, **fields}, indent=2))
        tmp.replace(out / 'status.json')

    def execute(name, arguments, env=None):
        command = [sys.executable, *map(str, arguments)]
        with (out / (name + '.log')).open('x') as log:
            child = subprocess.Popen(command, cwd=stage, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            status(name, child_pid=child.pid, command=command)
            if child.wait():
                raise RuntimeError(f'{name} failed; see {log.name}')

    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            launch = read(plans / 'witness_launch.json')
            while not (plans / 'witness_worker.json').exists() or read(
                    plans / 'witness_worker.json')['status'] != 'all_three_native_witnesses_ready_for_visual_QA':
                if not alive(launch):
                    # Recheck after exit to cover the last atomic status write.
                    if (plans / 'witness_worker.json').exists() and read(
                            plans / 'witness_worker.json')['status'] == 'all_three_native_witnesses_ready_for_visual_QA':
                        break
                    raise RuntimeError('Gray witness worker exited before completing the three receipts')
                status('waiting_for_native_witnesses', gray_worker_pid=launch['pid'])
                time.sleep(20)
            gray_row = read(gray)
            assert gray_row['view_id'] == plan.parent.name and sha(Path(gray_row['png'])) == gray_row['sha256']
            assert gray_row['status'] == 'native_contract_pass_pending_visual_and_truck_QA'
            aux = stage / 'code/render_moved_uv.py'
            for kind, previous in (('geometry', 'moved_geometry_preflight'),
                                   ('uv', 'uv_moved_preflight_retry01')):
                target = out / kind
                if (target / 'status.json').exists() and read(target / 'status.json')['status'] == 'passed':
                    continue
                if target.exists():
                    raise RuntimeError(f'Inspect previous {kind} attempt before retry')
                execute(kind, [aux, root, plan, target, '--pass-kind', kind,
                               '--preflight-receipt', stage / previous / 'receipt.json'])
            context = out / 'context'
            if not (context / 'context.json').is_file():
                status('waiting_for_context_GPU')
                gpu = admit()
                execute('context', [stage / 'code/build_moved_context.py', root, plan, gray,
                                    out / 'geometry/receipt.json', context],
                        {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu['uuid']})
            record = read(context / 'context.json')
            status('ready_for_visual_and_UV_alignment_QA', geometry_iou=record['geometry_iou'],
                   numeric_QA_passed=record['numeric_QA_passed'])
        except Exception as exc:
            status('stopped_pending_review', error=str(exc))
            raise


if __name__ == '__main__':
    main()
