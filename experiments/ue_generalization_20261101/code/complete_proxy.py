"""Validation/test complete proxy only: no gradients, candidate sets or residuals."""
from stage_common import *
import os
import traceback
job = load(sys.argv[1])
OUT = Path(job['output'])
OUT.mkdir(exist_ok=False)
gpu = load(job['gpu_preflight'])['chosen']
os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
import torch
from proxy_engine import ProxyEngine, save_png
from official_metrics import Evaluator

state = {'status': 'starting_complete_proxy_evaluation', 'pid': os.getpid(),
         'physical_gpu': gpu['physical_index'], 'role': job['role'], 'texture_updates': 0,
         'PRN_updates': 0, 'residual_calibration_used': False, 'source_sha256': sha(__file__)}
save(OUT / 'status.json', state)
try:
    verify_sources()
    assert job['role'] in ['validation', 'test']
    ids = VALID if job['role'] == 'validation' else FINAL
    gray = None
    if job['role'] == 'test':
        test_access_ready()
        gray = load(job['gray_manifest'])['rows']
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    levels = load(job['levels'])['levels']
    engine = ProxyEngine('cuda:0', ids, gray, levels)
    evaluate = Evaluator()
    rows = {sid: {} for sid in ids}
    with torch.no_grad():
        for condition, entry in job['entries'].items():
            chain = engine.chain(entry)
            digest = load(entry)['png_sha256']
            for sid in ids:
                file = OUT / (sid + '_' + condition + '.png')
                save_png(engine.scene(sid, chain[levels[sid]]), file)
                rows[sid][condition] = {**evaluate.measure(file, sid), 'texture_sha256': digest,
                    'resident_level': levels[sid], 'actual_codec_entry': entry, 'actual_codec_entry_sha256': sha(entry),
                    'residual_calibrated': False}
    engine.unchanged()
    verify_sources()
    save(OUT / 'metrics.json', {'targets': rows, 'source_bindings': engine.bindings,
                               'geometry_iou': engine.geometry_iou, 'role': job['role'],
                               'no_residuals_or_gradients': True})
    state.update(status='completed_complete_proxy_no_residual_no_gradient',
                 metrics_sha256=sha(OUT / 'metrics.json'), PRN_unchanged=True)
    save(OUT / 'status.json', state)
except BaseException:
    state.update(status='failed_stopped_no_retry', error=traceback.format_exc())
    save(OUT / 'status.json', state)
    raise
