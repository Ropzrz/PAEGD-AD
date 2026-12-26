"""Rearm the live T02 queue once after a fresh, qualified P02 window."""

import os
from pathlib import Path
import time

import assess_shared_admission_A02 as assessment
from freeze_inputs import STAGE, checked, load, sha
from native_admission_P02 import FLOOR_MIB
from run_aux_capture import save, utc


ATTEMPT = STAGE / 'independent_T02/attempt_01'
RUNTIME = ATTEMPT / 'native_runtime_P02'
OUTPUT = RUNTIME / 'shared_rearm_01'
DISABLED = RUNTIME / 'disable_shared.json'


def live_worker(pid, start_time):
    proc = Path('/proc') / str(pid)
    try:
        return (proc.stat().st_uid == os.getuid()
                and (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19] == start_time
                and (proc / 'cmdline').read_bytes().split(b'\0')[-3:-1] ==
                [os.fsencode(ATTEMPT / 'run_T02_evaluation_P02.py'), b'native'])
    except FileNotFoundError:
        return False


def status(label, **fields):
    save(OUTPUT / 'status.json', {'status': label, 'utc': utc(), **fields})


def main():
    OUTPUT.mkdir()
    pid = load(RUNTIME / 'status.json')['child_pid']
    proc = Path('/proc') / str(pid)
    start_time = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19]
    assert live_worker(pid, start_time)
    marker_hash = sha(DISABLED)
    trigger = Path(load(DISABLED)['folder'])
    assert trigger.parent == ATTEMPT
    receipt = trigger / 'production_receipt.json'
    assert receipt.is_file() and not load(trigger / 'shared_runtime_P02.json')['passed']
    assessment.OUTPUT = OUTPUT
    assessment.NATIVE_REQUIRED_MIB = FLOOR_MIB
    status('waiting_for_fresh_shared_window', worker_pid=pid,
           original_disable_sha256=marker_hash, trigger_receipt_sha256=sha(receipt),
           source_sha256=sha(__file__))
    while live_worker(pid, start_time) and DISABLED.exists():
        if any(card['free_mib'] >= FLOOR_MIB for card in assessment.sample().values()):
            assessment.assess()
            window = OUTPUT / 'latest_assessment.json'
            decisions = load(window)['decisions']
            if any(row['shared_native_candidate_for_validation'] for row in decisions.values()):
                if not live_worker(pid, start_time) or not DISABLED.exists():
                    break
                checked(DISABLED, marker_hash)
                DISABLED.rename(OUTPUT / 'original_disable_shared.json')
                status('rearmed_live_queue_pending_its_own_admission', worker_pid=pid,
                       original_disable_sha256=marker_hash, window_sha256=sha(window),
                       source_sha256=sha(__file__))
                return
        time.sleep(20)
    status('worker_or_original_marker_no_longer_present', worker_pid=pid)


if __name__ == '__main__':
    main()
