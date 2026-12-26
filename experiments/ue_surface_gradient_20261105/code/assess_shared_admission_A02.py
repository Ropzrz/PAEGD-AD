"""Measure a native-render admission window without launching or stopping jobs."""

import csv
import os
from pathlib import Path
import re
import subprocess
import time

from freeze_inputs import STAGE
from run_aux_capture import BASE, RUNTIME, save, utc


OUTPUT = STAGE / 'runtime_resource_A02'
NATIVE_REQUIRED_MIB = 14500
STABILITY_SECONDS = 60
MAX_FOREIGN_GROWTH_MIB = 512


def query(scope, fields):
    result = subprocess.check_output(
        ['nvidia-smi', f'--query-{scope}={fields}', '--format=csv,noheader,nounits'], text=True)
    return [list(map(str.strip, row)) for row in csv.reader(result.splitlines())]


def sample():
    processes = {}
    for uuid, pid, memory in query('compute-apps', 'gpu_uuid,pid,used_gpu_memory'):
        processes.setdefault(uuid, {})[pid] = int(memory)
    return {uuid: {'physical_index': int(index), 'free_mib': int(free),
                   'processes': processes.get(uuid, {})}
            for index, uuid, free in query('gpu', 'index,uuid,memory.free')}


def budgets():
    env = {**os.environ, 'LD_LIBRARY_PATH': f'{RUNTIME}:{RUNTIME}/pulseaudio',
           'VK_ICD_FILENAMES': '/usr/share/vulkan/icd.d/nvidia_icd.json',
           'VK_DRIVER_FILES': '/usr/share/vulkan/icd.d/nvidia_icd.json'}
    result = subprocess.run([str(BASE / 'runtime/usr/bin/vulkaninfo')], env=env,
                            capture_output=True, text=True, check=True, timeout=45)
    (OUTPUT / 'vulkaninfo_latest.txt').write_text(result.stdout)
    chunks = re.split(r'deviceUUID[ \t]*=[ \t]*', result.stdout)[1:]
    found = {}
    for chunk in chunks:
        uuid = 'GPU-' + chunk.split()[0]
        heap = re.search(r'memoryHeaps[[]0[]]:(.*?)(?:memoryHeaps[[]1[]]:)', chunk, re.S)
        if heap is None:
            continue
        budget = re.search(r'budget[ \t]*=[ \t]*([0-9]+)', heap.group(1))
        usage = re.search(r'usage[ \t]*=[ \t]*([0-9]+)', heap.group(1))
        assert budget and usage
        found[uuid] = (int(budget.group(1)) - int(usage.group(1))) // (1024 * 1024)
    assert len(found) == 4
    return found


def assess():
    history = []
    started = time.monotonic()
    while True:
        history.append({'utc': utc(), 'gpus': sample()})
        if time.monotonic() - started >= STABILITY_SECONDS:
            break
        time.sleep(5)
    available = budgets()
    decisions = {}
    for uuid, latest in history[-1]['gpus'].items():
        cards = [row['gpus'][uuid] for row in history]
        same_processes = all(set(card['processes']) == set(cards[0]['processes']) for card in cards)
        foreign_growth = max(sum(card['processes'].values()) for card in cards) - min(
            sum(card['processes'].values()) for card in cards)
        free = min(card['free_mib'] for card in cards)
        original = free >= 20000 and all(not card['processes'] for card in cards)
        shared = (free >= NATIVE_REQUIRED_MIB and available[uuid] >= NATIVE_REQUIRED_MIB
                  and same_processes and foreign_growth <= MAX_FOREIGN_GROWTH_MIB)
        decisions[uuid] = {'physical_index': latest['physical_index'],
                           'free_mib_min': free, 'vulkan_heap0_available_mib': available[uuid],
                           'fixed_20000_gate_passed': free >= 20000,
                           'no_external_process_gate_passed': all(not card['processes'] for card in cards),
                           'process_ids_stable': same_processes, 'foreign_growth_mib': foreign_growth,
                           'original_admission_passed': original,
                           'shared_native_candidate_for_validation': bool(shared and not original)}
    save(OUTPUT / 'latest_assessment.json',
         {'utc': utc(), 'native_peak_observed_mib': 10358, 'reserved_extra_mib': 4142,
          'shared_native_required_mib': NATIVE_REQUIRED_MIB, 'stable_seconds': STABILITY_SECONDS,
          'max_foreign_growth_mib': MAX_FOREIGN_GROWTH_MIB, 'history': history, 'decisions': decisions,
          'shared_rendering_validated': False, 'no_capture_or_process_changes': True,
          'optimization_threshold_revision_validated': False})


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True)
    assess()
