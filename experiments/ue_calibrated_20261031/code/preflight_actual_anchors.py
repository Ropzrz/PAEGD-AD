"""Fresh frozen-PRN equality on24 actual-coded existing anchors; zero updates."""
from stage_common import *
import os,traceback
OUT=B/'preflight_actual_anchors';OUT.mkdir(exist_ok=False);state={'status':'waiting_for_GPU_preflight_only','pid':os.getpid(),'new_texture_updates':0,'new_UE_frames':0}
save(OUT/'status.json',state)
try:
 paths=[B/'code/stage_common.py',B/'code/proxy_engine.py',B/'code/calibration.py',Path(__file__),B/'initial_calibration_sources.json',B/'protocol_freeze.json']
 bindings={str(p):sha(p) for p in paths};bindings.update(load(PARENT/'optimization_source_freeze.json')['bindings'])
 for p,h in load(B/'protocol_freeze.json')['bindings'].items():assert sha(p)==h
 assert all(sha(p)==h for p,h in bindings.items());save(OUT/'source_snapshot.json',{'bindings':bindings})
 gpu=admit_gpu(OUT/'gpu_preflight.json');os.environ['CUDA_VISIBLE_DEVICES']=gpu['chosen']['uuid'];state.update(status='running_fresh_actual_coded_PRN_anchor_check',physical_gpu=gpu['chosen']['physical_index'],gpu_uuid=gpu['chosen']['uuid']);save(OUT/'status.json',state)
 import torch
 from proxy_engine import ProxyEngine
 torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 e=ProxyEngine('cuda:0');e.verify_anchors(load(B/'initial_calibration_sources.json')['anchors'],OUT/'result.json');assert all(sha(p)==h for p,h in bindings.items());state.update(status='passed24_fresh_actual_coded_PRN_anchor_RGB8_exact',result_sha256=sha(OUT/'result.json'),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20);save(OUT/'status.json',state)
 s=load(B/'stage_status.json');s.update(fresh_anchor_preflight_status=state['status'],fresh_anchor_preflight_result=str(OUT/'result.json'),optimization_started=False);save(B/'stage_status.json',s);print(state['status'],flush=True)
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());save(OUT/'status.json',state);raise
