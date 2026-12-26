"""Drive the fixed stage, waiting at each actual visual review boundary."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from freeze_inputs import PREVIOUS, STAGE, checked, load, sha
from optimization_capture_vulkan import NativeOOM, admit, capture, capture_fixed
from run_aux_capture import save, utc


CODE = STAGE / 'code'
WORKFLOW = STAGE / 'workflow_probe_resume'


def status(name, **fields):
    save(WORKFLOW / 'status.json', {'status': name, 'pid': os.getpid(), 'utc': utc(), **fields})


def verify_sources():
    for filename, digest in load(STAGE / 'workflow_probe_resume_sources.json')['bindings'].items():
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


def await_review(name, path, passed):
    status(name, expected_review=str(path))
    while not path.is_file():
        time.sleep(30)
    review = load(path)
    if not passed(review):
        raise RuntimeError(f'Actual review failed: {path}')
    return review


def capture_request(label, request):
    verify_sources()
    status(label, request=request)
    return capture_fixed(STAGE / label, request, {os.getpid()})


def main():
    inputs = load(STAGE / 'input_freeze.json')
    opt = inputs['optimization_ids']
    assert len(opt) == 16 and opt[0] == '1541'
    uv = STAGE / 'visible_uv_freeze.json'
    gate = load(uv)
    assert gate['all16_numeric_and_visual_QA_passed'] and gate['ids'] == opt
    assert load(STAGE / 'workflow_linear/status.json')['status'] == 'stopped_preserve_all_evidence'
    probes = load(STAGE / 'color_probes/probe_freeze.json')
    probe_receipts = []
    for sid in probes['views']:
        for sign in probes['sign_order']:
            texture = probes['textures'][sign]
            request = {'role': 'probe_upper_bound', 'sample_id': sid, 'condition': sign, 'repeat': 1,
                       'png': texture['png'], 'png_sha256': texture['sha256']}
            label = f'probe_{sid}_{sign}'
            ledger = load(STAGE / 'production_attempts.json')
            prefix = [entry for entry in ledger if entry['request'] == request]
            if prefix:
                original, = prefix
                if original['status'] == 'contract_valid_pending_visual_QA':
                    receipt = Path(original['folder']) / 'production_receipt.json'
                    row = load(receipt)
                else:
                    assert (sid, sign) == ('0088', 'minus')
                    assert original['status'] == 'failed_Vulkan_OOM_without_output'
                    adjudication = load(STAGE / 'probe_0088_minus_OOM_adjudication.json')
                    assert original['adjudication_sha256'] == sha(STAGE / 'probe_0088_minus_OOM_adjudication.json')
                    assert adjudication['request'] == request
                    status('recovering_probe_0088_minus_confirmed_Vulkan_OOM', request=request)
                    row = capture(STAGE / (label + '_recovery1'), request, {os.getpid()})
            else:
                row = capture_request(label, request)
            assert row['request'] == request and row['texture_sha256'] == request['png_sha256']
            checked(row['png'], row['png_sha256'])
            entry = load(STAGE / 'production_attempts.json')[row['attempt_index']]
            assert entry['request'] == request and entry['status'] == 'contract_valid_pending_visual_QA'
            probe_receipts.append(Path(entry['folder']) / 'production_receipt.json')
    encodes = STAGE / 'fixed_response_encodes'
    command('encode_fixed_color_inputs', 'encode_response_inputs.py', '--output', encodes)
    command('make_color_probe_panels', 'review_color_probes.py', 'panels', '--receipts', *probe_receipts,
            '--output', STAGE / 'probe_QA')
    response = STAGE / 'color_response_review.json'
    command('fit_fixed_color_response', 'calibrate_response.py', '--encoded', encodes / 'encoded_entries.json',
            '--visible-uv', uv, '--probe-receipts', *probe_receipts, '--output', response)
    await_review('waiting_for_actual_eight_color_probe_review', STAGE / 'color_probe_actual_review.json',
                 lambda row: row['all_eight_probe_images_actually_reviewed']
                 and row['color_response_sha256'] == sha(response))
    command('freeze_formal_execution', 'admit_fixed_execution_vulkan.py')
    command('run_single_fixed960', 'run_fixed_optimization_vulkan.py')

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
    gate = STAGE / 'final_technical_QA_freeze.json'
    await_review('waiting_for_actual_new_final_technical_review', gate, lambda row: row['full16_coverage'])
    command('run_one_independent_BF_I_F_evaluation', 'run_independent_evaluation_vulkan.py')
    status('fixed_run_finished_pending_actual_final_QA_and_report')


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
