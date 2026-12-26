"""P02 resource-only admission for the unchanged T02 production renderer."""

import json
import threading
import time
from pathlib import Path

import assess_shared_admission_A02 as assess
import optimization_capture_vulkan as native
import resource_admission_A02 as resources
from run_aux_capture import save, utc

FLOOR_MIB = 13500
MAX_FOREIGN_DELTA_MIB = 512
ORIGINAL_RENDER = native.render


def configure(folder):
    assess.OUTPUT = resources.OUTPUT = folder
    assess.NATIVE_REQUIRED_MIB = resources.NATIVE_REQUIRED_MIB = FLOOR_MIB


def observe_native(folder, preflight_callback):
    gpu = preflight_callback()
    if gpu['a02_mode'] != 'shared':
        return ORIGINAL_RENDER(folder, preflight_callback=lambda *_: gpu)
    chosen = gpu['chosen']
    uid = chosen['uuid']
    baseline = {str(pid) for pid in chosen['foreign_pids_at_admission']}
    done = threading.Event()
    rows = []

    def poll():
        while not done.is_set():
            try:
                card = assess.sample()[uid]
                rows.append({'utc': utc(), **card})
            except Exception as exc:
                rows.append({'utc': utc(), 'error': repr(exc)})
            done.wait(1)

    worker = threading.Thread(target=poll, daemon=True)
    worker.start()
    try:
        return ORIGINAL_RENDER(folder, preflight_callback=lambda *_: gpu)
    finally:
        done.set()
        worker.join(timeout=15)
        path = folder / 'status.json'
        status = json.loads(path.read_text()) if path.exists() else {}
        child = str(status.get('child_pid'))
        usable = [row for row in rows if 'processes' in row]
        foreign = [{k: v for k, v in row['processes'].items() if k != child} for row in usable]
        process_ids_stable = all(set(row) == baseline for row in foreign)
        occupancies = [sum(row.values()) for row in foreign]
        delta = max(occupancies) - min(occupancies) if occupancies else None
        minimum = min((row['free_mib'] for row in usable), default=0)
        stable = (len(usable) >= 20 and len(usable) == len(rows) and process_ids_stable
                  and delta is not None and delta <= MAX_FOREIGN_DELTA_MIB and minimum >= 2500
                  and status.get('status') == 'completed_awaiting_quality_and_memory_review')
        save(folder / 'shared_runtime_P02.json', {'passed': stable, 'utc': utc(), 'samples': rows,
             'admission': chosen, 'foreign_delta_mib': delta, 'foreign_ids_stable': process_ids_stable,
             'minimum_free_mib': minimum, 'own_child_pid': child})
        if not stable:
            save(resources.OUTPUT / 'disable_shared.json',
                 {'utc': utc(), 'reason': 'shared lifecycle outside envelope', 'folder': str(folder)})


def admit(folder, own_pids, stable_seconds=20):
    while True:
        shared = not (resources.OUTPUT / 'disable_shared.json').exists()
        choice = resources.select(folder, shared=shared)
        if choice:
            return choice
        save(folder / 'admission_wait.json', {'status': 'waiting_for_qualified_P02_or_original', 'utc': utc()})
        time.sleep(20)
