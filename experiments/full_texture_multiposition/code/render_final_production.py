"""Run the sealed production queue with verified per-frame resume and bounded OOM recovery."""
import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import time

from native_launch_lock import admitted_native_launch
from render_gray_witnesses import inspect, read
from render_moved_gray_batch import COMPLETE, WAITING, is_no_output_oom, prior_status


def isolate_project(project, workspace):
    original = os.environ.get('TACO_ORIGINAL_MOUNT_NS')
    if os.getuid() == 0 or original is None or original == os.readlink('/proc/self/ns/mnt'):
        raise RuntimeError('Launch the pilot in a private non-root user and mount namespace')
    workspace.mkdir(exist_ok=True)
    upper, work, merged = (workspace / name for name in ('upper', 'work', 'merged'))
    for path in (upper, work, merged):
        path.mkdir()
    mount = ctypes.CDLL(None, use_errno=True).mount
    options = f'lowerdir={project},upperdir={upper},workdir={work}'
    for source, target, filesystem, flags, data in (
        (b'overlay', merged, b'overlay', 0, os.fsencode(options)),
        (os.fsencode(merged), project, None, 4096, None),
    ):
        if mount(source, os.fsencode(target), filesystem, flags, data):
            raise OSError(ctypes.get_errno(), f'Cannot isolate UE project at {target}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('queue', type=Path)
    parser.add_argument('--shared-P02', action='store_true', dest='shared_p02')
    isolated = parser.add_mutually_exclusive_group()
    isolated.add_argument('--isolated-tail-pilot', type=int, choices=(1, 2), metavar='GPU')
    isolated.add_argument('--isolated-tail-shard', type=int, choices=(1, 2), metavar='GPU')
    parser.add_argument('--shard-device', type=int, choices=(0, 1, 2))
    parser.add_argument('--serial-device', type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    if args.shard_device is not None and not args.isolated_tail_shard:
        parser.error('--shard-device requires --isolated-tail-shard')
    if args.serial_device is not None and (args.isolated_tail_shard or args.isolated_tail_pilot or args.shared_p02):
        parser.error('--serial-device requires the serial idle-GPU mode')
    experiments = args.root / 'experiments'
    sys.path[:0] = [str(experiments / 'ue_surface_gradient_20261105/code'),
                    str(experiments / 'prn_ue_loop_20261103/code/native_adapter')]
    from draw_capture_core import render
    from freeze_inputs import checked, sha
    from run_aux_capture import BASE, idle_gpu, save
    lock_path = BASE / 'guarded_collection.lock'

    queue_path = args.queue.resolve()
    output = queue_path.parent
    queue = read(queue_path)
    queue_sha = sha(queue_path)
    records = queue['queue']
    training = queue.get('kind') == 'training_anchors'
    development = queue.get('kind') == 'development_shortlist'
    budget = (12 if queue['step'] == 0 else 16) if training else 16 if development else 144
    if not 0 < len(records) == queue['planned_native_frames'] <= queue['reserved_native_frames'] == budget:
        raise ValueError('Invalid production budget')
    jobs = {(r['view_id'], r['condition'], r['repeat']) for r in records}
    views = {r['view_id'] for r in records}
    conditions, repeats = ((tuple(queue['selected_textures']), (1,)) if training or development
                           else (('BF', 'I', 'F'), (1, 2)))
    expected = {(sid, c, rep) for sid in views for c in conditions for rep in repeats}
    if len(jobs) != len(records) or jobs != expected or (training and len(conditions) != 1):
        raise ValueError('Unexpected plan coverage for the production queue')
    if development and (len(views) != 8 or set(conditions) != {'A', 'B'}):
        raise ValueError('Development queue requires both shortlisted routes on eight views')
    for texture in queue['selected_textures'].values():
        checked(texture['png'], texture['png_sha256'])

    state_path = output / 'production_worker.json'
    gpu_index = args.isolated_tail_pilot or args.isolated_tail_shard
    serial_state_path = state_path
    if gpu_index is not None:
        if training or development or args.shared_p02 or len(records) != 144:
            raise ValueError('The isolated pilot is limited to the final 144-frame queue')
        indices = [Path(record['plan']).parent.name for record in records]
        state = read(state_path)
        if (state['queue_sha256'] != queue_sha or state['status'] != 'capturing_or_waiting'
                or state.get('active_frame') not in (indices[:12] if args.isolated_tail_pilot else indices)):
            raise ValueError('The serial worker is outside the isolated execution window')
        record = records[-1]
        checked(record['plan'], record['plan_sha256'])
        project = Path(read(Path(record['plan']))['project']).resolve().parent
        pilot = output / ('isolated_tail_pilot' if args.isolated_tail_pilot else f'isolated_tail_gpu{gpu_index}')
        if args.isolated_tail_shard:
            pilot_dir = output / 'isolated_tail_pilot'
            pilot_state = read(pilot_dir / 'production_worker.json')
            accepted = read(pilot_dir / 'technical_acceptance.json')
            pilot_frame = pilot_state['frames'].get(indices[-1], {})
            if (pilot_state['queue_sha256'] != queue_sha
                    or pilot_state['status'] != 'finished_pending_final_visual_QA'
                    or accepted.get('passed') is not True
                    or accepted.get('queue_sha256') != queue_sha
                    or not pilot_frame.get('receipt_sha256')
                    or accepted.get('receipt_sha256') != pilot_frame['receipt_sha256']):
                raise ValueError('The isolated pilot must finish and pass technical review before sharding')
            checked(pilot_frame['receipt'], pilot_frame['receipt_sha256'])
        pilot.mkdir(exist_ok=bool(args.isolated_tail_shard))
        workspace = Path(mkdtemp(prefix='mount_', dir=pilot)) if args.isolated_tail_shard else pilot
        isolate_project(project, workspace)
        state_path = pilot / 'production_worker.json'
        lock_path = pilot / 'native_launch.lock'
        if args.isolated_tail_pilot:
            records = [record]
        else:
            records = list(reversed(records[len(records) // 2 + gpu_index - 1:-1:2]))
    if args.serial_device is not None:
        workspace = Path(mkdtemp(prefix='serial_admission_', dir=output))
    if gpu_index is not None or args.serial_device is not None:
        device = args.serial_device
        if device is None:
            device = gpu_index if args.shard_device is None else args.shard_device
        excluded = ','.join(str(index) for index in range(3) if index != device)

        def idle_gpu(folder):
            evidence = folder / 'gpu_preflight.json'
            while True:
                if args.isolated_tail_shard:
                    active = read(serial_state_path).get('active_frame')
                    label = folder.parent.name if folder.name == 'recovery01' else folder.name
                    if active not in indices or indices.index(label) - indices.index(active) < 12:
                        raise RuntimeError('Serial queue reached the isolated admission buffer')
                candidate = workspace / f'{folder.name}_preflight_{time.time_ns()}.json'
                try:
                    run = subprocess.run(
                        ['python3', os.environ.get('TACO_GPU_SELECTOR', str(BASE / 'select_ue_guarded_gpu.py')),
                         '--min-free-mib', '20000',
                         '--stable-seconds', '60', '--exclude-gpus', excluded, '--output', str(candidate)],
                        check=False, timeout=420)
                    if run.returncode == 0:
                        data = read(candidate)
                        chosen = data['chosen']
                        if chosen and chosen['physical_index'] == device and not chosen['foreign_pids_at_admission']:
                            save(evidence, data)
                            return data
                    print(f'GPU {device} preflight returned {run.returncode}; retrying', flush=True)
                except subprocess.TimeoutExpired:
                    print(f'GPU {device} preflight timed out; retrying', flush=True)
                time.sleep(30 + device * 5)

    with state_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_path.exists():
            checked(queue_path, read(state_path)['queue_sha256'])
        results = {}
        shared = None
        if args.shared_p02:
            from shared_production_gate import SharedProductionGate
            shared = SharedProductionGate(args.root, output, lock_path)

        def status(name, **fields):
            save(state_path, {'status': name, 'queue_sha256': queue_sha, 'frames': results, **fields})

        def attempt(folder, plan):
            state = prior_status(folder)
            if state != COMPLETE:
                if state not in (None, WAITING):
                    if is_no_output_oom(folder, plan):
                        return None
                    raise RuntimeError(f'Review previous technical state: {folder}')
                def before_render():
                    waiting = folder / 'status.json'
                    if waiting.exists():
                        assert prior_status(folder) == WAITING
                        waiting.rename(folder / 'waiting_status.json')
                try:
                    if shared:
                        shared.render(folder, plan, before_render)
                    else:
                        with admitted_native_launch(folder, lock_path, idle_gpu) as gpu:
                            before_render()
                            render(folder, preflight_callback=lambda *_: gpu)
                except Exception:
                    if is_no_output_oom(folder, plan):
                        return None
                    raise
            return inspect(folder, plan, sha)

        try:
            for request in records:
                plan_path = Path(request['plan']).resolve()
                assert plan_path.parent.parent == output
                checked(plan_path, request['plan_sha256'])
                plan = read(plan_path)
                folder = plan_path.parent
                job, = plan['jobs']
                sid, condition, repeat = (request[k] for k in ('view_id', 'condition', 'repeat'))
                label = f'{sid}_{condition}_r{repeat}'
                if args.isolated_tail_shard:
                    serial = read(serial_state_path)
                    active = serial.get('active_frame')
                    if (serial['status'] != 'capturing_or_waiting' or active not in indices
                            or indices.index(label) - indices.index(active) < 12):
                        status('yielded_remaining_to_serial')
                        return
                assert folder.name == job['label'] == label and job['sample_id'] == sid
                assert job['variant'] == condition and plan['stage_request']['repeat'] == repeat
                if training:
                    assert plan['stage_request']['role'] == 'training_anchor'
                    assert plan['stage_request']['step'] == queue['step']
                if development:
                    assert plan['stage_request']['role'] == 'development_shortlist'
                texture = queue['selected_textures'][condition]
                assert all(job['texture_replay'][key] == texture[key] for key in ('png', 'png_sha256'))
                receipt = folder / 'production_receipt.json'
                status('capturing_or_waiting', active_frame=label)
                if receipt.exists():
                    result = read(receipt)
                    assert result['queue_sha256'] == queue_sha and result['plan_sha256'] == request['plan_sha256']
                    assert result['texture_sha256'] == texture['png_sha256']
                    checked(result['png'], result['sha256'])
                else:
                    result = attempt(folder, plan)
                    if result is None:
                        recovery = folder / 'recovery01'
                        recovery.mkdir(exist_ok=True)
                        retry_plan = recovery / 'plan.json'
                        if not retry_plan.exists():
                            shutil.copyfile(plan_path, retry_plan)
                        checked(retry_plan, request['plan_sha256'])
                        result = attempt(recovery, plan)
                    if result is None:
                        results[label] = {'status': 'missing_after_OOM_recovery', **request}
                        continue
                    result.update(queue_sha256=queue_sha, plan_sha256=request['plan_sha256'],
                                  texture_sha256=texture['png_sha256'], condition=condition,
                                  domain='UE' if training or development else f'UE{repeat}')
                    save(receipt, result)
                results[label] = {'status': 'rendered_pending_visual_QA', 'receipt': str(receipt),
                                  'receipt_sha256': sha(receipt), **request}
            status('finished_pending_final_visual_QA')
        except Exception as exc:
            status('stopped_pending_review', error=str(exc))
            raise


if __name__ == '__main__':
    main()
