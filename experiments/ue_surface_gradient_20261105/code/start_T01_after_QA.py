"""Run the isolated T01 evaluation once the actual technical gate is sealed."""

import os
import subprocess
import sys
import time
import traceback

from freeze_inputs import STAGE, checked, load
from run_aux_capture import save, utc
from run_T01_evaluation import GATE, OUTPUT, SELECTED, T01


def status(name, **extra):
    save(T01 / 'evaluation_supervisor_status.json',
         {'status': name, 'pid': os.getpid(), 'utc': utc(), **extra})


def main():
    status('waiting_for_actual_2693_technical_review_and_T01_freeze')
    while not (GATE.is_file() and SELECTED.is_file()):
        technical = load(T01 / 'technical_status.json')
        if technical['status'].startswith('T01_stopped') or (T01 / 'final_technical_QA_stop.json').exists():
            status('stopped_at_T01_technical_gate')
            return
        time.sleep(15)
    assert not OUTPUT.exists()
    for filename, digest in load(T01 / 'evaluation_sources.json')['bindings'].items():
        checked(filename, digest)
    for phase in ('proxy', 'native'):
        with (T01 / f'{phase}_worker.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(STAGE / 'code/run_T01_evaluation.py'), phase],
                                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            status(f'T01_{phase}', child_pid=child.pid)
            if child.wait():
                raise RuntimeError(f'T01 {phase} stopped; see worker log')
    import review_final_renders as review
    review.STAGE, review.EVALUATION = T01, OUTPUT
    review.make_panels(T01 / 'final_render_QA')
    status('waiting_for_actual_T01_final_render_review')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        status('T01_evaluation_stopped_preserve_evidence', error=traceback.format_exc())
        raise
