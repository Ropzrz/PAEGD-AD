"""Resume the existing technical queue under the A02 resource policy."""

import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import signal
import time
import traceback

import optimization_capture_vulkan as production
from assess_shared_admission_A02 import OUTPUT
from freeze_inputs import STAGE, checked, load, sha
from resource_admission_A02 import admit, select
from run_aux_capture import BASE, save, utc
import run_final_technical_R01 as original
from validate_native_admission_A02 import validate


def pidfd_open(pid):
    fd = ctypes.CDLL(None, use_errno=True).pidfd_open(pid, 0)
    if fd < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return fd


def send_signal(fd, sig):
    result = ctypes.CDLL(None, use_errno=True).pidfd_send_signal(fd, sig, None, 0)
    if result < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def identity(proc, worker):
    return (proc.stat().st_uid == os.getuid() and
            (proc / 'cmdline').read_bytes().split(b'\0')[2:3] == [os.fsencode(worker)])


def take_queue(args):
    workflow = original.WORKFLOW
    proc = Path('/proc') / str(args.previous_pid)
    assert identity(proc, args.previous_worker)
    prior = load(workflow / 'status.json')
    assert prior['pid'] == args.previous_pid and prior['status'].startswith('final_gray_')
    assert not (STAGE / 'final_context_cache').exists()
    with os.fdopen(pidfd_open(args.previous_pid), 'rb') as handle:
        fd = handle.fileno()
        send_signal(fd, signal.SIGSTOP)
        stopped = True
        try:
            for _ in range(50):
                if '\nState:\tT' in (proc / 'status').read_text():
                    break
                time.sleep(.02)
            else:
                raise RuntimeError('Previous queue did not enter stopped state')
            assert identity(proc, args.previous_worker)
            state = load(workflow / 'status.json')
            folder = STAGE / state['status']
            assert state == prior and (folder / 'admission_wait.json').exists()
            assert not (folder / 'status.json').exists()
            assert (BASE / 'guarded_collection.lock') in {entry.readlink() for entry in (proc / 'fd').iterdir()}
            ledger = load(STAGE / 'production_attempts.json')
            assert not any(row['status'] == 'reserved' or row['folder'] == str(folder) for row in ledger)
            children = (proc / 'task' / str(args.previous_pid) / 'children').read_text().split()
            for child in children:
                child_proc = Path('/proc') / child
                try:
                    argv = (child_proc / 'cmdline').read_bytes().split(b'\0')
                except FileNotFoundError:
                    continue
                assert not any(argv) or os.fsencode(BASE / 'select_ue_guarded_gpu.py') in argv
            save(OUTPUT / 'previous_technical_queue.json',
                 {'status_before_handoff': state, 'worker': str(args.previous_worker), 'utc': utc(),
                  'waiting_folder': str(folder), 'attempt_ledger_sha256': sha(STAGE / 'production_attempts.json')})
            original.status('A02_resource_queue_handoff', previous_pid=args.previous_pid)
            send_signal(fd, signal.SIGTERM)
            send_signal(fd, signal.SIGCONT)
            stopped = False
        finally:
            if stopped:
                send_signal(fd, signal.SIGCONT)
    return folder


def continue_queue(folder):
    with (BASE / 'guarded_collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Leave the prior unattempted plan, manifest and wait evidence together.
        folder.rename(OUTPUT / 'original_unattempted_gray')
        try:
            refreshed = select(OUTPUT, shared=True)
            if refreshed and refreshed['a02_mode'] == 'shared':
                result = validate(refreshed)
            else:
                result = {'passed': False, 'not_started': True, 'reason': 'shared window no longer required or eligible'}
        except Exception:
            result = {'passed': False, 'error': traceback.format_exc()}
        save(OUTPUT / 'validation_result.json', result)

    production.admit = admit
    frozen = load(STAGE / 'input_freeze.json')
    gray = original.PREVIOUS / 'frozen/neutral127.png'
    missing = []
    for view in frozen['final_pool']:
        sid = view['sample_id']
        label = 'final_gray_' + sid
        ledger = load(STAGE / 'production_attempts.json')
        completed = [row for row in ledger if row['request']['role'] == 'final_gray'
                     and row['request']['sample_id'] == sid
                     and row['status'] == 'contract_valid_pending_visual_QA']
        if completed:
            record, = completed
            receipt = load(Path(record['folder']) / 'production_receipt.json')
            checked(receipt['png'], receipt['png_sha256'])
            continue
        assert not any(row['request']['role'] == 'final_gray' and row['request']['sample_id'] == sid
                       for row in ledger)
        request = {'role': 'final_gray', 'sample_id': sid, 'condition': 'neutral_gray', 'repeat': 1,
                   'png': str(gray), 'png_sha256': sha(gray)}
        try:
            original.capture_request(label, request)
        except production.NativeOOM:
            missing.append(sid)

    workflow = original.WORKFLOW
    save(workflow / 'technical_gray_missing.json', {'missing_after_one_recovery': missing})
    original.status('waiting_for_final_context_GPU')
    gpu = original.admit(workflow, set(), stable_seconds=60)
    save(workflow / 'context_gpu_admission.json', gpu)
    original.command('build_new_final_geometry', 'build_final_context.py', '--output', STAGE / 'final_context_cache',
                     '--gpu-preflight', workflow / 'context_gpu_admission.json')
    original.command('make_new_final_technical_panels', 'final_technical_qa.py', 'panels', '--output',
                     STAGE / 'final_pool_QA')
    original.status('waiting_for_actual_new_final_technical_review',
                    expected_review=str(STAGE / 'final_technical_QA_freeze.json'))


def main(args):
    for path, digest in load(OUTPUT / 'sources.json')['bindings'].items():
        checked(path, digest)
    original.verify_sources()
    while True:
        state = load(original.WORKFLOW / 'status.json')
        if state['status'] != args.waiting_label or state['pid'] != args.previous_pid:
            save(OUTPUT / 'coordinator_status.json', {'status': 'original_queue_has_progressed', 'utc': utc()})
            return
        gpu = select(OUTPUT, shared=True)
        if gpu and gpu['a02_mode'] == 'shared':
            break
        time.sleep(20)
    folder = take_queue(args)
    try:
        with (original.WORKFLOW / 'single_workflow.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            original.status('A02_same_input_native_validation', physical_gpu=gpu['chosen']['physical_index'])
            continue_queue(folder)
    except BaseException:
        original.status('stopped_preserve_all_evidence', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-pid', type=int, required=True)
    parser.add_argument('--previous-worker', type=Path, required=True)
    parser.add_argument('--waiting-label', required=True)
    main(parser.parse_args())

