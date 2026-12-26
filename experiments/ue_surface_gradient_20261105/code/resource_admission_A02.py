"""A02 production admission. Original policy takes precedence over shared use."""

import os
from pathlib import Path
import subprocess
import time

from assess_shared_admission_A02 import NATIVE_REQUIRED_MIB, OUTPUT, assess, sample
from freeze_inputs import load
from run_aux_capture import BASE, save, utc


def select(folder, shared=False):
    cards = sample()
    if not any(c['free_mib'] >= (NATIVE_REQUIRED_MIB if shared else 20000) for c in cards.values()):
        return None
    assess()
    evidence = load(OUTPUT / 'latest_assessment.json')
    decisions = evidence['decisions']
    original = {uid for uid, row in decisions.items() if row['original_admission_passed']}
    eligible = original or {uid for uid, row in decisions.items()
                            if shared and row['shared_native_candidate_for_validation']}
    if not eligible:
        return None
    minimum = 20000 if original else NATIVE_REQUIRED_MIB
    path = folder / 'gpu_preflight.json'
    exclude = ','.join(str(card['physical_index']) for uid, card in cards.items() if uid not in eligible)
    command = ['python3', str(BASE / 'select_ue_guarded_gpu.py'), '--min-free-mib', str(minimum),
               '--stable-seconds', '0', '--exclude-gpus', exclude, '--output', str(path)]
    subprocess.run(command, capture_output=True, check=False)
    choice = load(path)
    gpu = choice['chosen']
    if not gpu:
        return None
    uid = gpu['uuid']
    now = sample()
    current = now[uid]
    observed = evidence['history'][-1]['gpus'][uid]['processes']
    foreign_ids = set(map(str, gpu['foreign_pids_at_admission']))
    if current['free_mib'] < minimum or foreign_ids != set(current['processes']):
        return None
    if original:
        if current['processes']:
            return None
    elif (set(current['processes']) != set(observed)
          or sum(current['processes'].values()) - sum(observed.values()) > 512
          or any(c['free_mib'] >= 20000 and not c['processes'] for c in now.values())):
        return None
    choice.update(a02_mode='original' if original else 'shared', assessment=evidence)
    save(path, choice)
    return choice


def admit(folder, own_pids, stable_seconds=20):
    validated = OUTPUT / 'validation_result.json'
    while True:
        shared = validated.exists() and load(validated)['passed']
        choice = select(folder, shared=shared)
        if choice:
            return choice
        save(folder / 'admission_wait.json',
             {'status': 'waiting_for_original_or_validated_A02' if shared else 'waiting_for_original',
              'utc': utc()})
        time.sleep(20)
