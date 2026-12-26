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
from optimization_capture import NativeOOM, admit, capture_fixed
from run_aux_capture import save, utc


CODE = STAGE / 'code'
WORKFLOW = STAGE / 'workflow'


def live_command(pid, token):
    path = Path(f'/proc/{pid}')
    try:
        status = (path / 'status').read_text()
        args = (path / 'cmdline').read_bytes().replace(bytes([0]), b' ').decode()
    except FileNotFoundError:
        return False
    return '\nState:\tZ' not in status and token in args


def status(name, **fields):
    save(WORKFLOW / 'status.json', {'status': name, 'pid': os.getpid(), 'utc': utc(), **fields})


def verify_sources():
    for filename, digest in load(STAGE / 'workflow_sources.json')['bindings'].items():
        checked(filename, digest)


def existing(launch, token, receipt, passed):
    """Observe the old process; the workflow never duplicates it."""
    pid = load(launch)['pid']
    status('waiting_for_existing_capture', watched_pid=pid, expected_receipt=str(receipt))
    while live_command(pid, token):
        time.sleep(30)
    result = load(receipt)
    if not passed(result):
        raise RuntimeError(f'Existing capture did not pass: {receipt}')
    return result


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


def require_editor_success(folder):
    terminal = load(folder / 'status.json')
    assert terminal['return_code'] == 0 and terminal['protected_assets_unchanged']
    receipt = load(folder / 'receipt.json')
    assert receipt['status'] == 'captured_aux_pending_alignment_QA' and len(receipt['outputs']) == 1
    return folder / 'receipt.json'


def capture_request(label, request):
    verify_sources()
    status(label, request=request)
    return capture_fixed(STAGE / label, request, {os.getpid()})


def main():
    inputs = load(STAGE / 'input_freeze.json')
    opt = inputs['optimization_ids']
    assert len(opt) == 16 and opt[0] == '1541'
    first = STAGE / 'aux_witness_1541'
    existing(STAGE / 'aux_witness_launch.json', str(first), first / 'status.json',
             lambda result: result.get('status') == 'editor_exited' and result['return_code'] == 0)
    first_qa = STAGE / 'uv_QA_1541'
    command('make_1541_witness_review', 'review_optimization_uv.py', 'panel', '--sid', '1541',
            '--receipt', require_editor_success(first), '--output', first_qa)
    witness = await_review('waiting_for_actual_1541_witness_review', first_qa / 'actual_visual_review.json',
                           lambda row: row['sample_id'] == '1541' and row['actual_full_frame_and_ROI_review_passed'])
    checked(witness['panel'], witness['panel_sha256'])
    checked(first_qa / 'numeric_QA.json', witness['numeric_QA_sha256'])
    initial = STAGE / 'initial_I_1636_production/production_receipt.json'
    existing(STAGE / 'initial_I_1636_launch.json', str(initial.parent), initial,
             lambda row: row['sample_id'] == '1636' and row['texture_sha256'] == inputs['initial_texture']['png_sha256'])
    for sid in opt[1:]:
        folder = STAGE / ('aux_view_' + sid)
        command('aux_view_' + sid, 'run_aux_capture.py', '--sid', sid, '--mode', 'capture', '--output', folder)
        command('make_UV_review_' + sid, 'review_optimization_uv.py', 'panel', '--sid', sid,
                '--receipt', require_editor_success(folder), '--output', STAGE / ('uv_QA_' + sid))
    uv = STAGE / 'visible_uv_freeze.json'
    await_review('waiting_for_actual_all16_UV_review', uv,
                 lambda row: row['all16_numeric_and_visual_QA_passed'] and row['ids'] == opt)
    probes = load(STAGE / 'color_probes/probe_freeze.json')
    probe_receipts = []
    for sid in probes['views']:
        for sign in probes['sign_order']:
            texture = probes['textures'][sign]
            request = {'role': 'probe_upper_bound', 'sample_id': sid, 'condition': sign, 'repeat': 1,
                       'png': texture['png'], 'png_sha256': texture['sha256']}
            label = f'probe_{sid}_{sign}'
            row = capture_request(label, request)
            entry = load(STAGE / 'production_attempts.json')[row['attempt_index']]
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
    command('freeze_formal_execution', 'admit_fixed_execution.py')
    command('run_single_fixed960', 'run_fixed_optimization.py')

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
    command('run_one_independent_BF_I_F_evaluation', 'run_independent_evaluation.py')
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
