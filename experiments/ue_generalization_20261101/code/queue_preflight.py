"""Detached follow-on, waits for the one live acquisition; never retries a failure."""
from stage_common import *
import datetime
import os
import subprocess
import time
import traceback

QUEUE = B / 'optimization_preflight_queue'
QUEUE.mkdir(exist_ok=False)
state = {'status': 'waiting_for_live92_baseline_acquisition', 'pid': os.getpid(),
         'source_sha256': sha(__file__), 'new_UE_frames': 0, 'new_gradients': 0,
         'automatic_optimization_started': False}


def persist():
    save(QUEUE / 'status.json', state)


try:
    launch = load(B / 'baseline_launch.json')
    acquisition = Path(launch['output'])
    while True:
        previous = load(acquisition / 'status.json')
        pid = previous['pid']
        proc = Path('/proc') / str(pid)
        if previous['status'] == 'completed92_baselines_pending_actual_visual_and_optimization_preflight':
            if not proc.exists():
                break
        elif previous['status'] == 'failed_stopped_no_retry':
            raise RuntimeError('Baseline acquisition technical failure; preserve partial data, no retry')
        else:
            assert proc.exists(), 'Baseline coordinator missing without successful terminal status'
            command = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
            assert str(B / 'code/acquire_baselines.py') in command
        state.update(observed_baseline_pid=pid, baseline_status=previous['status'],
                     baseline_process_confirmed_live=proc.exists(),
                     observation_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        persist()
        time.sleep(30)
    verify_sources()
    assert load(B / 'evidence/contract_tests.json')['status'] == 'passed'
    bindings = {str(p): sha(p) for p in (B / 'code').rglob('*.py')}
    for name in ['NUMERICAL_EXECUTION_RULES.json', 'evidence/contract_tests.json', 'config.json', 'split_freeze.json', 'protocol_freeze.json']:
        bindings[str(B / name)] = sha(B / name)
    save(QUEUE / 'preflight_source_snapshot.json', {'bindings': bindings, 'new_gradients': 0})
    gpu_file = QUEUE / 'GPU.json'
    state['status'] = 'admitting_actual_optimization_preflight'
    persist()
    save(B / 'stage_status.json', {**previous, 'status': state['status'], 'follow_on_pid': os.getpid()})
    admit_gpu(gpu_file)
    output = B / 'preflight_optimization'
    job = QUEUE / 'job.json'
    save(job, {'output': str(output), 'gpu_preflight': str(gpu_file)})
    with (QUEUE / 'worker.log').open('x') as stream:
        child = subprocess.Popen([PY, '-u', str(B / 'code/preflight_optimization.py'), str(job)], cwd=B,
                                 env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    state.update(status='running_actual_geometry_canonical_anchor_and_S0_preflight', child_pid=child.pid)
    persist()
    save(B / 'stage_status.json', {**previous, 'status': state['status'], 'follow_on_pid': os.getpid(), 'child_pid': child.pid})
    assert child.wait() == 0, 'Preflight technical failure; no retry'
    for source, digest in bindings.items():
        assert sha(source) == digest
    result = load(output / 'status.json')
    assert result['status'] == 'passed32_training_geometry_96_UE_anchor_restorations_256_frozen_S0_sets'
    state.update(status='completed_preflight_pending_actual_baseline_QA_and_final_optimization_source_freeze',
                 preflight_status_sha256=sha(output / 'status.json'), automatic_optimization_started=False)
    persist()
    save(B / 'stage_status.json', {**previous, 'status': state['status'], 'follow_on_pid': os.getpid(),
                                 'preflight_status_sha256': sha(output / 'status.json'), 'steps_completed': 0})
except BaseException:
    state.update(status='failed_stopped_no_retry', error=traceback.format_exc())
    persist()
    raise
