"""Run frozen a78 training-only baseline scoring under GPU2 admission."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from native_launch_lock import admitted_native_launch

root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
stage = root / 'experiments/full_texture_multiposition'
work = output.parent
work.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / 'experiments/ue_surface_gradient_20261105/code'))
from run_aux_capture import BASE, save
import initial_original_scores
selector = stage / 'execution_main/launch_logs/long_gpu54_admission_probe.py'
def idle(folder):
    while True:
        path = folder / f'admission_{time.time_ns()}.json'
        try:
            result = subprocess.run(['python3',str(selector),'--min-free-mib','20000','--stable-seconds','60',
                                     '--exclude-gpus','0,1','--output',str(path)],timeout=420)
            if result.returncode == 0 and path.exists():
                item = json.loads(path.read_bytes())
                if item.get('chosen') and item['chosen']['physical_index'] == 2 and not item['chosen']['foreign_pids_at_admission']:
                    return item
        except subprocess.TimeoutExpired:
            pass
        time.sleep(30)
save(work / 'worker.json', {'status':'waiting_for_GPU2', 'pid':os.getpid()})
with admitted_native_launch(work, BASE / 'guarded_collection.lock', idle) as gpu:
    chosen = gpu['chosen']
    initial_original_scores.admit = lambda: {'uuid':chosen['uuid'], 'index':2,
        'free_mib':chosen['free_mib'], 'utilization':0}
    target = stage / 'moved_training_gap_sightlines/score_training_gap_PRN.py'
    sys.argv = [str(target),str(root),str(stage / 'moved_training_gap_sightlines/training_technical_review_complete.json'),str(output)]
    save(work / 'worker.json', {'status':'scoring', 'pid':os.getpid(), 'gpu':chosen})
    try:
        runpy.run_path(str(target), run_name='__main__')
    except BaseException as exc:
        save(work / 'worker.json', {'status':'failed', 'error':repr(exc), 'pid':os.getpid()})
        raise
    save(work / 'worker.json', {'status':'complete', 'pid':os.getpid(), 'output':str(output)})
