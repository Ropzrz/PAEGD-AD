"""Run a full A or B route, pausing B at the three fixed native anchor reviews."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from plan_final_production import read, sha


MILESTONES = (0, 1000, 2000, 3000)


def segment_base(step):
    return step // 1000 * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('execution', type=Path)
    parser.add_argument('route', choices=('A', 'B'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--initial-anchors', type=Path)
    parser.add_argument('--shared-P02', action='store_true', dest='shared_p02',
                        help='Allow the validated shared production gate for B anchor refreshes.')
    args = parser.parse_args()
    root, execution, out = args.root.resolve(), args.execution.resolve(), args.output.resolve()
    code = root / 'experiments/full_texture_multiposition/code'
    sys.path.insert(0, str(root / 'experiments/ue_surface_gradient_20261105/code'))
    from run_aux_capture import save

    execution_sha = sha(execution)
    spec = read(execution)
    if args.route == 'B':
        assert args.initial_anchors is not None
        initial = args.initial_anchors.resolve()
        assert read(initial)['execution_sha256'] == execution_sha and read(initial)['step'] == 0
    else:
        assert args.initial_anchors is None
        if args.shared_p02:
            parser.error('--shared-P02 applies only to route B anchor refreshes')
        initial = None
    out.mkdir(parents=True, exist_ok=True)
    status_file = out / 'route_worker.json'
    commit_file = out / 'commit.json'

    def committed_step():
        if not commit_file.is_file():
            return 0
        row = read(commit_file)
        assert row['execution_sha256'] == execution_sha and row['route'] == args.route
        assert 0 < row['step'] <= 4000
        return row['step']

    def status(name, **fields):
        save(status_file, {'status': name, 'route': args.route, 'worker_pid': os.getpid(),
                           'execution_sha256': execution_sha, 'committed_step': committed_step(), **fields})

    def execute(label, command):
        logs = out / 'route_logs'
        logs.mkdir(exist_ok=True)
        index = 0
        while (logs / f'{label}_{index:02d}.log').exists():
            index += 1
        path = logs / f'{label}_{index:02d}.log'
        with path.open('x') as log:
            child = subprocess.Popen([sys.executable, *map(str, command)], cwd=out,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            status(label, child_pid=child.pid, log=str(path))
            rc = child.wait()
        return rc, path

    def require(label, command):
        rc, log = execute(label, command)
        if rc:
            raise RuntimeError(f'{label} exited {rc}: {log}')

    def anchors(step):
        if step == 0:
            return initial
        folder = out / f'anchor_refresh_{step:04d}'
        queue = folder / 'queue.json'
        checkpoint = out / f'checkpoint_{step:04d}.json'
        sealed = out / f'anchors_step{step:04d}.json'
        if sealed.exists():
            return sealed
        if not queue.exists():
            if folder.exists():
                raise RuntimeError(f'Partial anchor plan requires review: {folder}')
            require('plan_refresh', [code / 'plan_training_anchors.py', root, folder, step,
                                     execution, '--checkpoint', checkpoint])
        production = folder / 'production_worker.json'
        if not production.exists() or read(production)['status'] != 'finished_pending_final_visual_QA':
            command = [code / 'render_final_production.py', root, queue]
            if args.shared_p02:
                command.append('--shared-P02')
            require('capture_refresh', command)
        review = folder / 'visual_review.json'
        while not review.exists():
            status('waiting_for_anchor_visual_QA', anchor_step=step, expected_review=str(review))
            time.sleep(30)
        require('seal_refresh', [code / 'seal_training_anchors.py', queue, execution, review, sealed,
                                 '--initial-anchors', initial, '--checkpoint', checkpoint])
        return sealed

    with (out / 'route_worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if status_file.exists():
            previous = read(status_file)
            assert previous['execution_sha256'] == execution_sha and previous['route'] == args.route
        try:
            while (start := committed_step()) < 4000:
                base = segment_base(start)
                assert base in MILESTONES
                command = [code / 'run_attack_segment.py', root, execution, args.route, out]
                if args.route == 'B':
                    command += ['--anchors', anchors(base)]
                require(f'optimize_to_{base + 1000}', command)
                assert committed_step() == base + 1000
                for milestone in range(1000, committed_step() + 1, 1000):
                    row = read(out / f'checkpoint_{milestone:04d}.json')
                    assert row['execution_sha256'] == execution_sha and row['step'] == milestone
            status('all_four_checkpoints_ready', training_views=len(spec['training_rows']))
        except Exception as exc:
            status('stopped_with_committed_state', error=str(exc))
            raise


if __name__ == '__main__':
    main()
