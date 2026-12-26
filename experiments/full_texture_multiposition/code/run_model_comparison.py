"""Run identical route-A attacks serially, differing only in frozen PRN weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import fcntl

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('execution', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    root, execution, out = args.root.resolve(), args.execution.resolve(), args.output.resolve()
    stage = root / 'experiments/full_texture_multiposition'
    spec = read(execution)
    schedule = read(spec['schedule'])
    assert len(schedule['schedule']) == 4000 and sum(schedule['exposures'].values()) == 8000
    assert len(spec['training_rows']) == 263 and len(spec['heldout_ids']) == 24
    models = {'a78': (root / 'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt',
                      'a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'),
              'retrained': (stage / 'paired_a78_retrain_20261119/training/best.pt',
                            '92ae11ecd44e8e2812c7d0fe6cc81e8dcb57e2b7f22dc373f7f33665eb9c4cc3')}
    assert all(sha(path) == digest for path,digest in models.values())
    out.mkdir(parents=True, exist_ok=True)
    contract = {'execution':str(execution), 'execution_sha256':sha(execution), 'schedule':spec['schedule'],
                'schedule_sha256':sha(spec['schedule']), 'models':{k:{'path':str(v[0]),'sha256':v[1]} for k,v in models.items()},
                'method':'route A pure PRN, fixed a78-derived initial retention baseline and sampling schedule for both models',
                'steps_per_model':4000, 'same_initial_png_sha256':spec['initial_png_sha256'],
                'shared_initial_scores':'a78-derived scores used identically for both; no model-specific tuning',
                'runner_sha256':sha(Path(__file__)), 'segment_adapter_sha256':sha(stage / 'code/run_model_comparison_segment.py')}
    contract_path = out / 'contract.json'
    if contract_path.exists():
        assert read(contract_path) == contract
    else:
        with contract_path.open('x', encoding='utf-8') as f: json.dump(contract,f,indent=2)
    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for name,(model,digest) in models.items():
                folder = out / name
                folder.mkdir(exist_ok=True)
                while True:
                    commit = folder / 'commit.json'
                    step = read(commit)['step'] if commit.exists() else 0
                    if step == 4000: break
                    assert step in (0,1000,2000,3000)
                    log = folder / f'segment_{step:04d}.log'
                    if log.exists(): raise RuntimeError(f'Prior attempt requires inspection: {log}')
                    command = [sys.executable,str(stage / 'code/run_model_comparison_segment.py'),str(root),str(execution),str(folder),str(model),digest]
                    with log.open('x') as stream:
                        child = subprocess.Popen(command,cwd=root,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
                        save(out/'worker.json',{'status':'running','model':name,'committed_step':step,'child_pid':child.pid,'pid':os.getpid(),'log':str(log)})
                        code = child.wait()
                    if code: raise RuntimeError(f'{name} segment {step} exited {code}: {log}')
                    assert read(commit)['step'] == step + 1000
            save(out/'worker.json',{'status':'both_attacks_complete','pid':os.getpid(),'contract_sha256':sha(contract_path)})
        except BaseException as exc:
            save(out/'worker.json',{'status':'stopped_inspect','pid':os.getpid(),'error':repr(exc)})
            raise

if __name__ == '__main__': main()
