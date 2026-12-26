"""Pre-gradient canonical actual-coded anchors and strict exact UE restoration."""
from stage_common import *
import os,traceback
OUT=B/'preflight_canonical_anchors';OUT.mkdir(exist_ok=False);state={'status':'waiting_for_GPU_canonical_preflight_only','pid':os.getpid(),'new_texture_updates':0,'new_UE_frames':0};save(OUT/'status.json',state)
try:
 paths=[B/'code/stage_common.py',B/'code/proxy_engine.py',B/'code/calibration.py',Path(__file__),B/'NUMERICAL_EXECUTION_RULES.json',B/'initial_calibration_sources.json',B/'protocol_freeze.json'];bindings={str(p):sha(p) for p in paths};bindings.update(load(PARENT/'optimization_source_freeze.json')['bindings'])
 for p,h in load(B/'protocol_freeze.json')['bindings'].items():assert sha(p)==h
 assert all(sha(p)==h for p,h in bindings.items());save(OUT/'source_snapshot.json',{'bindings':bindings});gpu=admit_gpu(OUT/'gpu_preflight.json');os.environ['CUDA_VISIBLE_DEVICES']=gpu['chosen']['uuid'];state.update(status='running_canonical_actual_coded_anchor_check',physical_gpu=gpu['chosen']['physical_index'],gpu_uuid=gpu['chosen']['uuid']);save(OUT/'status.json',state)
 import torch
 from proxy_engine import ProxyEngine
 torch.set_num_threads(4);torch.manual_seed(2026);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 e=ProxyEngine('cuda:0');e.prepare_anchor_cache(load(B/'initial_calibration_sources.json')['anchors'],OUT/'anchor_cache');m=load(OUT/'anchor_cache/manifest.json');assert len(m['reviews'])==24 and sum(len(r['UE_inputs']) for r in m['reviews'])==48 and all(u['exact_UE_input'] for r in m['reviews'] for u in r['UE_inputs']);assert all(sha(p)==h for p,h in bindings.items());state.update(status='passed24_canonical_actual_coded_anchors_48_exact_UE_inputs',manifest_sha256=sha(OUT/'anchor_cache/manifest.json'),legacy_exact_replay_claimed=False,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20);save(OUT/'status.json',state)
 s=load(B/'stage_status.json');s.update(status='canonical_preflight_passed_full_controller_and_source_freeze_pending',fresh_anchor_preflight_status=state['status'],canonical_anchor_preflight_manifest=str(OUT/'anchor_cache/manifest.json'),legacy_exact_preflight_failure_preserved=True,optimization_started=False);save(B/'stage_status.json',s);print(state['status'],flush=True)
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());save(OUT/'status.json',state);raise
