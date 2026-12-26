"""Execute the frozen T02 proxy with bounded single-image CUDA memory."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import time

ATTEMPT = Path(sys.argv[1])
sys.path.insert(0, str(ATTEMPT))
import run_T02_evaluation as evaluation
import run_independent_split_R01 as runner
from freeze_inputs import checked, load
from run_aux_capture import save, utc


def bounded_proxy_admit(output, own_pids, stable_seconds=60):
    def query():
        values = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
             '--format=csv,noheader,nounits'], text=True)
        return {uid: {'uuid': uid, 'physical_index': int(index), 'free_mib': int(free),
                      'utilization': int(util)}
                for index, uid, free, util in csv.reader(values.splitlines(), skipinitialspace=True)}

    while True:
        first = query()
        if any(row['free_mib'] >= 6000 for row in first.values()):
            time.sleep(5)
            second = query()
            eligible = [row for uid, row in second.items()
                        if min(row['free_mib'], first[uid]['free_mib']) >= 6000]
            if eligible:
                break
        save(output / 'proxy_admission_wait_P01.json', {'status': 'waiting_for_6000_MiB', 'utc': utc()})
        time.sleep(15)
    chosen = min(eligible, key=lambda row: (row['utilization'], -row['free_mib'], row['physical_index']))
    os.environ['CUDA_VISIBLE_DEVICES'] = chosen['uuid']
    import torch
    assert not torch.cuda.is_initialized()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.18, 0)
    result = {'chosen': chosen, 'utc': utc(), 'allocation_fraction': .18, 'batch_size': 1}
    save(output / 'proxy_admission_P01.json', result)
    return result


if __name__ == '__main__':
    p01 = load(ATTEMPT / 'proxy_runtime_P01.json')
    for filename, digest in p01['bindings'].items():
        checked(filename, digest)
    runner.admit = bounded_proxy_admit
    evaluation.evaluation('proxy')
