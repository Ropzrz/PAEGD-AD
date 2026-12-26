"""Wait for authorized GPU2 and hold the shared UE lock during full training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from native_launch_lock import admitted_native_launch

ap = argparse.ArgumentParser()
ap.add_argument('root', type=Path)
ap.add_argument('run', type=Path)
args = ap.parse_args()
root, run = args.root.resolve(), args.run.resolve()
stage = root / 'experiments/full_texture_multiposition'
sys.path.insert(0, str(root / 'experiments/ue_surface_gradient_20261105/code'))
from run_aux_capture import BASE, save
selector = stage / 'execution_main/launch_logs/long_gpu54_admission_probe.py'
run.mkdir(parents=True, exist_ok=False)
def idle(folder):
    while True:
        evidence = folder / f'admission_{time.time_ns()}.json'
        try:
            proc = subprocess.run(['python3', str(selector), '--min-free-mib','20000','--stable-seconds','60',
                                   '--exclude-gpus','0,1','--output',str(evidence)], timeout=420)
            if proc.returncode == 0 and evidence.exists():
                data = json.loads(evidence.read_bytes())
                if data.get('chosen') and data['chosen']['physical_index'] == 2 and not data['chosen']['foreign_pids_at_admission']:
                    return data
        except subprocess.TimeoutExpired:
            pass
        time.sleep(30)
save(run / 'worker.json', {'status':'waiting_for_GPU2', 'pid':os.getpid()})
with admitted_native_launch(run, BASE / 'guarded_collection.lock', idle) as gpu:
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu['chosen']['uuid']
    cmd = [sys.executable, str(stage / 'code/train_paired_a78.py'), str(root),
           str(stage / 'paired_training_data_20261119.json'), str(stage / 'legacy_pair_migration_audit_20261118.json'),
           str(run / 'training')]
    with (run / 'training.log').open('x') as log:
        child = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        save(run / 'worker.json', {'status':'running_smoke_then_training','pid':os.getpid(), 'child_pid':child.pid, 'gpu':gpu['chosen'], 'command':cmd})
        code = child.wait()
    save(run / 'worker.json', {'status':'completed' if code == 0 else 'failed_inspect_log', 'exit_code':code, 'pid':os.getpid()})
