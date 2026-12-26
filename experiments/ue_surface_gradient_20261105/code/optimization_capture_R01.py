"""Run the production adapter between fixed update segments on an admitted GPU."""

import csv
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from capture_budget_R01 import charged_outputs, finish, reserve
from freeze_inputs import R, load, sha
from production_capture import prepare, render
from run_aux_capture import BASE, save, utc


class NativeOOM(RuntimeError):
    """A confirmed no-output Vulkan OOM eligible for one fixed recovery."""


def admit(folder, own_pids, stable_seconds=60):
    """The admitted compute and codec handles may stay resident on the card."""
    def start_time(pid):
        try:
            return Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]
        except FileNotFoundError:
            return None

    def query(scope, fields):
        output = subprocess.check_output(['nvidia-smi', f'--query-{scope}={fields}',
                                          '--format=csv,noheader,nounits'], text=True)
        return list(csv.reader(output.splitlines()))

    owned_starts = {pid: start_time(pid) for pid in own_pids}
    while True:
        live_owned = {pid for pid, birth in owned_starts.items() if birth and start_time(pid) == birth}
        index = {uid.strip(): int(i) for i, uid in query('gpu', 'index,uuid')}
        busy = {index[uid.strip()] for uid, pid in query('compute-apps', 'gpu_uuid,pid')
                if int(pid) not in live_owned}
        path = folder / 'gpu_preflight.json'
        result = subprocess.run(['python3', str(BASE / 'select_ue_guarded_gpu.py'), '--min-free-mib', '20000',
                                 '--stable-seconds', str(stable_seconds), '--exclude-gpus',
                                 ','.join(map(str, sorted(busy))), '--output', str(path)], capture_output=True)
        choice = load(path)
        candidate = choice.get('chosen')
        still_owned = {pid for pid in live_owned if start_time(pid) == owned_starts[pid]}
        if result.returncode == 0 and candidate and not set(candidate['foreign_pids_at_admission']) - still_owned:
            return choice
        save(folder / 'admission_wait.json', {'status': 'waiting_for_20GB_and_no_foreign_compute', 'utc': utc()})
        time.sleep(30)


def capture(folder, request, own_pids):
    prepare(folder, request)
    with (BASE / 'guarded_collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        gpu = admit(folder, own_pids)
        index = reserve(folder, request)
        try:
            render(folder, preflight_callback=lambda *_: gpu)
            sys.path.insert(0, str(R / 'experiments/ue_generalization_20261101/code'))
            from native_capture import inspect
            result = inspect(folder)
            row, = result['rows']
            assert row['sample_id'] == request['sample_id'] and row['texture_sha256'] == request['png_sha256']
            assert charged_outputs(folder) == 1
            record = {**row, 'request': request, 'attempt_index': index, 'plan_sha256': sha(folder / 'plan.json')}
            save(folder / 'production_receipt.json', record)
        except Exception as exc:
            label = load(folder / 'plan.json')['jobs'][0]['label']
            path = folder / (label + '_engine.log')
            log = path.read_text(errors='replace').lower() if path.is_file() else ''
            oom = any(signature in log for signature in (
                'vk_error_out_of_device_memory', 'out of device memory',
                'out of memory on vulkan; memorytypeindex='))
            if oom and not charged_outputs(folder):
                finish(index, 'failed_Vulkan_OOM_without_output')
                raise NativeOOM(str(folder)) from exc
            finish(index, 'failed_technical')
            raise
        finish(index, 'contract_valid_pending_visual_QA')
        return record


def capture_fixed(folder, request, own_pids):
    try:
        return capture(folder, request, own_pids)
    except NativeOOM:
        recovery = folder.with_name(folder.name + '_recovery1')
        return capture(recovery, request, own_pids)
