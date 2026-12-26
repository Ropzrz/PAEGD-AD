"""Organize128 baseline images after the single queued preflight; no automatic QA pass."""
from stage_common import *
import datetime
import os
import subprocess
import time
import traceback

OUT = B / 'baseline_QA_queue'
OUT.mkdir(exist_ok=False)
state = {'status': 'waiting_for_live_preflight_queue', 'pid': os.getpid(), 'source_sha256': sha(__file__),
         'new_UE_frames': 0, 'new_texture_updates': 0, 'automatic_visual_approval': False}


def persist():
    save(OUT / 'status.json', state)


try:
    launch = load(B / 'preflight_queue_launch.json')
    pid = launch['pid']
    while True:
        p = B / 'optimization_preflight_queue/status.json'
        prior = load(p) if p.exists() else {}
        proc = Path('/proc', str(pid))
        terminal = prior.get('status') == 'completed_preflight_pending_actual_baseline_QA_and_final_optimization_source_freeze'
        if terminal and not proc.exists():
            break
        assert prior.get('status') != 'failed_stopped_no_retry', 'Upstream technical failure; do not retry'
        assert proc.exists(), 'Preflight queue missing without successful terminal status'
        command = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
        assert str(B / 'code/queue_preflight.py') in command
        state.update(upstream_pid=pid, upstream_live=True, upstream_status=prior.get('status'),
                     observation_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        persist()
        time.sleep(30)
    verify_sources()
    for source, digest in load(B / 'optimization_preflight_queue/preflight_source_snapshot.json')['bindings'].items():
        assert sha(source) == digest
    with (OUT / 'organizer.log').open('x') as stream:
        child = subprocess.Popen([PY, '-u', str(B / 'code/baseline_inputs.py')], cwd=B,
                                 env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    state.update(status='building128_baseline_source_review_and28_QA_panels', child_pid=child.pid)
    persist()
    assert child.wait() == 0, 'Baseline organizer technical stop; no retry'
    assert len(load(B / 'baseline_QA/manifest.json')['panels']) == 28
    previous = load(B / 'stage_status.json')
    state['status'] = 'completed_baseline_organization_waiting_actual28_panel_review'
    persist()
    save(B / 'stage_status.json', {**previous, 'status': state['status'], 'baseline_QA_organizer_pid': os.getpid(),
                                  'optimization_steps': 0, 'new_UE_frames': 92})
except BaseException:
    state.update(status='failed_stopped_no_retry', error=traceback.format_exc())
    persist()
    raise
