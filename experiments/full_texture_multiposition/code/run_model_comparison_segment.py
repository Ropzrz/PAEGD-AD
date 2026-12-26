"""Adapt the existing route-A segment to a specified frozen model and GPU2."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time
import fcntl

root, execution, output, model, expected = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
root, execution, output, model = (p.resolve() for p in (root,execution,output,model))
assert hashlib.sha256(model.read_bytes()).hexdigest() == expected
stage = root / 'experiments/full_texture_multiposition'
sys.path[:0] = [str(stage / 'code'), str(root / 'experiments/ue_surface_gradient_20261105/code'),
                str(root / 'experiments/prn_ue_loop_20261103/code'), str(root / 'code')]
import optimization_capture_vulkan
import a78_prior_execution
from run_aux_capture import BASE
OriginalPrior = a78_prior_execution.A78Prior
class ComparisonPrior(OriginalPrior):
    def __init__(self, ids, device='cuda:0'):
        super().__init__(ids, device=device)
        if expected != 'a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea':
            from prn_texture_preserve import load_checkpoint
            assert hashlib.sha256(model.read_bytes()).hexdigest() == expected
            self.model = load_checkpoint(model,device).eval().requires_grad_(False)
            self.before = {k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
            self.bindings[str(model)] = expected
a78_prior_execution.A78Prior = ComparisonPrior
selector = stage / 'execution_main/launch_logs/long_gpu54_admission_probe.py'
def admit(folder, own_pids, stable_seconds=60):
    assert not own_pids
    while True:
        path = folder / f'admission_gpu2_{time.time_ns()}.json'
        try:
            result = subprocess.run(['python3',str(selector),'--min-free-mib','20000','--stable-seconds','60',
                                     '--exclude-gpus','0,1','--output',str(path)],timeout=420)
            if result.returncode == 0 and path.exists():
                data = json.loads(path.read_bytes())
                if data.get('chosen') and data['chosen']['physical_index'] == 2 and not data['chosen']['foreign_pids_at_admission']:
                    return data
        except subprocess.TimeoutExpired:
            pass
        time.sleep(30)
optimization_capture_vulkan.admit = admit
segment = stage / 'code/run_attack_segment.py'
sys.argv = [str(segment),str(root),str(execution),'A',str(output)]
with (BASE / 'guarded_collection.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    runpy.run_path(str(segment),run_name='__main__')
