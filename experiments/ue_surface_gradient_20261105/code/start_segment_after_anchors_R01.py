"""Observe the admitted anchor refresh and launch the preserved next segment once."""

import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from freeze_inputs import STAGE, checked, load, sha
from run_aux_capture import save, utc


revision = STAGE / 'runtime_R01_4834'


def status(name, **fields):
    save(revision / 'segment_supervisor_status.json',
         {'status': name, 'pid': os.getpid(), 'utc': utc(), **fields})


if __name__ == '__main__':
    try:
        for filename, digest in load(revision / 'segment_supervisor_sources.json')['bindings'].items():
            checked(filename, digest)
        status('waiting_for_fixed16_C0320_anchors')
        while True:
            current = load(revision / 'checkpoint_completion_status.json')
            if current['status'] == 'C0320_complete_ready_for_preserved_Adam_resume':
                break
            if current['status'].startswith('stopped'):
                raise RuntimeError(current)
            proc = Path('/proc/1669160')
            if not proc.exists() or b'finish_C0320_R01.py' not in (proc / 'cmdline').read_bytes():
                raise RuntimeError('Anchor coordinator ended without a complete receipt')
            time.sleep(20)
        script = STAGE / 'code/run_optimization_segment_R01.py'
        bindings = load(revision / 'segment_supervisor_sources.json')['bindings']
        paths = [STAGE / 'run/checkpoint_0320' / name for name in (
            'anchor_refresh.json', 'development_result.json', 'state.pt', 'texture_freeze.json')]
        with (revision / 'segment_sources.json').open('x') as out:
            import json
            json.dump({'bindings': {**bindings, **{str(p): sha(p) for p in paths}}}, out, indent=2)
        command = [sys.executable, '-u', str(script), '--start', '320']
        with (revision / 'segment_from_0320_worker.log').open('x') as out:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
            status('running_preserved_steps_321_to_640', child_pid=child.pid, command=command)
            result = child.wait()
        if result:
            raise RuntimeError(f'Segment exited with {result}')
        status('steps_321_to_640_complete_pending_isolated_rendering')
    except BaseException:
        status('stopped_preserve_segment_supervisor', error=traceback.format_exc())
        raise
