"""Complete the fixed remaining segments with isolated checkpoint rendering."""

from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

from freeze_inputs import STAGE, checked, load
from run_aux_capture import save, utc


revision = STAGE / 'runtime_R01_4834'


def status(name, **fields):
    save(revision / 'remaining_status.json', {'status': name, 'pid': os.getpid(), 'utc': utc(), **fields})


def command(label, script, *args):
    for filename, digest in load(revision / 'remaining_sources.json')['bindings'].items():
        checked(filename, digest)
    argv = [sys.executable, '-u', str(STAGE / 'code' / script), *args]
    with (revision / (label + '.log')).open('x') as out:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        status(label, child_pid=child.pid, command=argv)
        code = child.wait()
    if code:
        raise RuntimeError(f'{label} exited with {code}')


if __name__ == '__main__':
    try:
        status('waiting_for_existing_steps_321_to_640')
        while True:
            row = load(revision / 'segment_supervisor_status.json')
            if row['status'] == 'steps_321_to_640_complete_pending_isolated_rendering':
                break
            if row['status'].startswith('stopped'):
                raise RuntimeError(row)
            proc = Path('/proc/1679569')
            if not proc.exists() or b'start_segment_after_anchors_R01.py' not in (proc / 'cmdline').read_bytes():
                raise RuntimeError('Prior supervisor ended without a complete segment receipt')
            time.sleep(20)
        command('isolated_C0640', 'finish_segment_checkpoint_R01.py', '--step', '640')
        command('steps_641_to_960', 'run_optimization_segment_R01.py', '--start', '640')
        command('isolated_C0960_and_single_choice', 'finish_segment_checkpoint_R01.py', '--step', '960')
        status('fixed960_complete_single_F_selected_pending_independent_evaluation')
    except BaseException:
        status('stopped_preserve_remaining_segments', error=traceback.format_exc())
        raise
