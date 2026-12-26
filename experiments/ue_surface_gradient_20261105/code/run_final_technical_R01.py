"""Drive the fixed stage, waiting at each actual visual review boundary."""

import fcntl
import os
import subprocess
import sys
import traceback

from freeze_inputs import PREVIOUS, STAGE, checked, load, sha
from optimization_capture_vulkan import NativeOOM, admit, capture_fixed
from run_aux_capture import save, utc


CODE = STAGE / 'code'
WORKFLOW = STAGE / 'workflow_R01_final_technical'


def status(name, **fields):
    save(WORKFLOW / 'status.json', {'status': name, 'pid': os.getpid(), 'utc': utc(), **fields})


def verify_sources():
    for filename, digest in load(STAGE / 'workflow_R01_final_technical_sources.json')['bindings'].items():
        checked(filename, digest)


def command(label, script, *args):
    verify_sources()
    argv = [sys.executable, '-u', str(CODE / script), *map(str, args)]
    with (WORKFLOW / (label + '.log')).open('x') as out:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        status(label, child_pid=process.pid, command=argv)
        result = process.wait()
    if result:
        raise RuntimeError(f'{label} exited with {result}. See its log.')


def capture_request(label, request):
    verify_sources()
    status(label, request=request)
    return capture_fixed(STAGE / label, request, {os.getpid()})


def main():
    from run_fixed_optimization_vulkan import read_execution_freeze
    inputs = load(STAGE / 'input_freeze.json')
    choice = load(STAGE / 'run/choice.json')
    assert choice['steps_completed'] == 960 and choice['method_frozen']
    assert choice['source_freeze_sha256'] == read_execution_freeze()
    checked(choice['png'], choice['png_sha256'])
    assert not (STAGE / 'selected_texture_freeze.json').exists()
    assert not (STAGE / 'final_evaluation').exists()

    gray = PREVIOUS / 'frozen/neutral127.png'
    missing_grays = []
    for view in inputs['final_pool']:
        sid = view['sample_id']
        request = {'role': 'final_gray', 'sample_id': sid, 'condition': 'neutral_gray', 'repeat': 1,
                   'png': str(gray), 'png_sha256': sha(gray)}
        try:
            capture_request('final_gray_' + sid, request)
        except NativeOOM:
            missing_grays.append(sid)
    save(WORKFLOW / 'technical_gray_missing.json', {'missing_after_one_recovery': missing_grays})
    status('waiting_for_final_context_GPU')
    gpu = admit(WORKFLOW, set(), stable_seconds=60)
    save(WORKFLOW / 'context_gpu_admission.json', gpu)
    command('build_new_final_geometry', 'build_final_context.py', '--output', STAGE / 'final_context_cache',
            '--gpu-preflight', WORKFLOW / 'context_gpu_admission.json')
    command('make_new_final_technical_panels', 'final_technical_qa.py', 'panels', '--output',
            STAGE / 'final_pool_QA')
    status('waiting_for_actual_new_final_technical_review',
           expected_review=str(STAGE / 'final_technical_QA_freeze.json'))


if __name__ == '__main__':
    WORKFLOW.mkdir(exist_ok=False)
    with (WORKFLOW / 'single_workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            verify_sources()
            main()
        except BaseException:
            status('stopped_preserve_all_evidence', error=traceback.format_exc())
            raise
