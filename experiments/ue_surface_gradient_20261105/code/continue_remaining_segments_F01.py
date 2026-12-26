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
    save(revision / 'remaining_F01_status.json', {'status': name, 'pid': os.getpid(), 'utc': utc(), **fields})


def command(label, script, *args):
    for filename, digest in load(revision / 'remaining_sources.json')['bindings'].items():
        checked(filename, digest)
    argv = [sys.executable, '-u', str(STAGE / 'code' / script), *args]
    with (revision / (label + '_F01.log')).open('x') as out:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        status(label, child_pid=child.pid, command=argv)
        code = child.wait()
    if code:
        raise RuntimeError(f'{label} exited with {code}')


if __name__ == '__main__':
    try:
        for filename, digest in load(revision / 'remaining_F01_sources.json')['bindings'].items():
            checked(filename, digest)
        previous = load(revision / 'segment_supervisor_status.json')
        assert previous['status'] == 'steps_321_to_640_complete_pending_isolated_rendering'
        command('isolated_C0640', 'finish_segment_checkpoint_R01.py', '--step', '640')
        command('steps_641_to_960', 'run_optimization_segment_R01.py', '--start', '640')
        command('isolated_C0960_and_single_choice', 'finish_segment_checkpoint_R01.py', '--step', '960')
        status('fixed960_complete_single_F_selected_pending_independent_evaluation')
    except BaseException:
        status('stopped_preserve_remaining_segments', error=traceback.format_exc())
        raise
