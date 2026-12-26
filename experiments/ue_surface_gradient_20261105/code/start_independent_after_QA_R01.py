"""Start independent evaluation once its real technical review is frozen."""

import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from freeze_inputs import STAGE, checked, load
from run_aux_capture import save, utc


WORKFLOW = STAGE / 'workflow_R01_independent'


def status(name, **fields):
    save(WORKFLOW / 'status.json', {'status': name, 'pid': os.getpid(), 'utc': utc(), **fields})


def run(label, script, *args):
    for filename, digest in load(STAGE / 'workflow_R01_independent_sources.json')['bindings'].items():
        checked(filename, digest)
    argv = [sys.executable, '-u', str(STAGE / 'code' / script), *map(str, args)]
    with (WORKFLOW / f'{label}.log').open('x') as log:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        status(label, child_pid=child.pid, command=argv)
        result = child.wait()
    if result:
        raise RuntimeError(f'{label} exited with {result}')


if __name__ == '__main__':
    WORKFLOW.mkdir(exist_ok=False)
    try:
        assert not (STAGE / 'final_evaluation').exists()
        gate = STAGE / 'final_technical_QA_freeze.json'
        status('waiting_for_actual_independent_technical_QA')
        while not gate.is_file():
            if (STAGE / 'final_technical_QA_stop.json').exists():
                raise RuntimeError('Frozen technical pool did not meet coverage')
            technical = load(STAGE / 'workflow_R01_final_technical/status.json')
            if technical['status'].startswith('stopped'):
                raise RuntimeError(technical)
            if technical['status'] != 'waiting_for_actual_new_final_technical_review':
                proc = Path('/proc') / str(technical['pid'])
                if not proc.exists() or b'run_final_technical_R01.py' not in (proc / 'cmdline').read_bytes():
                    raise RuntimeError('Technical coordinator ended before its review boundary')
            time.sleep(20)
        run('independent_proxy_48', 'run_independent_split_R01.py', 'proxy')
        run('independent_native_96', 'run_independent_split_R01.py', 'native')
        run('make_actual_final_review_panels', 'review_final_renders.py', 'panels',
            '--output', STAGE / 'final_render_QA')
        status('waiting_for_actual_final_render_review')
    except BaseException:
        status('stopped_preserve_independent_workflow', error=traceback.format_exc())
        raise
