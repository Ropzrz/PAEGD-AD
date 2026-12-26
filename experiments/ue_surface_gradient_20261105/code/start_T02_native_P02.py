"""Adopt P02 only while the original T02 first production capture is unattempted."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from freeze_inputs import STAGE, checked, load, sha
import native_admission_P02 as p02
from run_aux_capture import BASE, save, utc
from run_technical_A02 import pidfd_open, send_signal

ATTEMPT = STAGE / 'independent_T02/attempt_01'
RUNTIME = ATTEMPT / 'native_runtime_P02'
EVALUATION = ATTEMPT / 'final_evaluation'
FIRST = ATTEMPT / 'final_2796_BF_r1'
LEDGER = STAGE / 'production_attempts.json'
NATIVE_PID = 2284234


def status(label, **fields):
    save(RUNTIME / 'status.json', {'status': label, 'pid': os.getpid(), 'utc': utc(), **fields})


def assert_unattempted(state):
    assert (state['pid'], state['phase'], state['repeat'], state['condition'], state['sample_id']) == (
        NATIVE_PID, 'native', 1, 'BF', '2796')
    assert not (FIRST / 'status.json').exists() and (FIRST / 'admission_wait.json').exists()
    assert not (EVALUATION / 'native_metrics.json').exists()
    assert not any(row['request']['role'] == 'final_BF_I_F_two_rounds' for row in load(LEDGER))


def take_queue():
    proc = Path('/proc') / str(NATIVE_PID)
    expected = [os.fsencode(value) for value in
                (sys.executable, '-u', str(ATTEMPT / 'run_T02_evaluation.py'), 'native')]

    def identify():
        assert proc.stat().st_uid == os.getuid()
        assert (proc / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0') == expected

    identify()
    fd = pidfd_open(NATIVE_PID)
    send_signal(fd, signal.SIGSTOP)
    stopped = True
    try:
        for _ in range(100):
            if '\nState:\tT' in (proc / 'status').read_text():
                break
            time.sleep(.02)
        else:
            raise RuntimeError('Original native worker did not enter paused state')
        identify()
        state = load(EVALUATION / 'status.json')
        assert_unattempted(state)
        assert BASE / 'guarded_collection.lock' in {path.readlink() for path in (proc / 'fd').iterdir()}
        children = (proc / 'task' / str(NATIVE_PID) / 'children').read_text().split()
        for child in children:
            try:
                argv = (Path('/proc') / child / 'cmdline').read_bytes().split(b'\0')
            except FileNotFoundError:
                continue
            assert not any(argv) or os.fsencode(BASE / 'select_ue_guarded_gpu.py') in argv
        save(RUNTIME / 'handoff.json', {'previous_status': state, 'ledger_sha256': sha(LEDGER),
                                      'unattempted_plan_sha256': sha(FIRST / 'plan.json'), 'utc': utc()})
        FIRST.rename(RUNTIME / 'original_unattempted_BF2796')
        send_signal(fd, signal.SIGTERM)
        send_signal(fd, signal.SIGCONT)
        stopped = False
    finally:
        if stopped:
            send_signal(fd, signal.SIGCONT)
        os.close(fd)


def main():
    for path, digest in load(RUNTIME / 'sources.json')['bindings'].items():
        checked(path, digest)
    p02.configure(RUNTIME)
    status('checking_P02_window_with_original_queue_retained')
    while True:
        state = load(EVALUATION / 'status.json')
        if (state['pid'] != NATIVE_PID or (FIRST / 'status.json').exists()
                or (EVALUATION / 'native_metrics.json').exists()):
            status('original_queue_progressed_P02_not_used')
            return
        assert_unattempted(state)
        choice = p02.resources.select(RUNTIME, shared=True)
        if choice and choice['a02_mode'] == 'shared':
            break
        time.sleep(20)
    # All tests of the original queue run before replacement. The new child
    # rechecks GPU admission before reserving or staging the first production frame.
    take_queue()
    script = ATTEMPT / 'run_T02_evaluation_P02.py'
    argv = [sys.executable, '-u', str(script), 'native']
    with (RUNTIME / 'native_worker.log').open('x') as log:
        child = subprocess.Popen(argv, cwd=STAGE, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
        status('P02_native_running', child_pid=child.pid)
        if child.wait():
            raise RuntimeError('P02 native child ended with a failure')
    import review_final_renders as review
    review.STAGE, review.EVALUATION = ATTEMPT, EVALUATION
    review.make_panels(ATTEMPT / 'final_render_QA')
    status('waiting_for_actual_T02_final_render_review')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        status('P02_stopped_preserve_evidence', error=traceback.format_exc())
        raise
