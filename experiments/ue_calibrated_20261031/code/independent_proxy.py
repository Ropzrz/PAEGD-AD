"""New6 full-proxy I/F only. No residuals fitted from independent native images."""
from stage_common import *
import os,traceback
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(exist_ok=False);gpu=load(job['gpu_preflight'])['chosen'];os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
import torch
from proxy_engine import ProxyEngine,save_png
from official_metrics import Evaluator
state={'status':'starting_independent_full_proxy','pid':os.getpid(),'physical_gpu':gpu['physical_index'],'PRN_updates':0,'texture_updates':0,'residual_calibration_on_new_tests':False}
save(OUT/'status.json',state)
try:
 verify_sources();test_access_ready();torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;chosen=load(B/'selected_png_freeze.json');gray=load(job['gray_manifest'])['rows'];levels=load(job['levels'])['levels'];e=ProxyEngine('cuda:0',FINAL,gray,levels);evaluate=Evaluator();rows={sid:{} for sid in FINAL}
 for condition,entry in [('I',chosen['initial_codec_entry']),('F',chosen['selected_codec_entry'])]:
  chain=e.chain(entry);texture_sha=load(entry)['png_sha256'];assert texture_sha==chosen['initial_png_sha256' if condition=='I' else 'png_sha256']
  with torch.no_grad():
   for sid in FINAL:
    file=OUT/(sid+'_'+condition+'.png');save_png(e.scene(sid,chain[levels[sid]]),file);rows[sid][condition]={**evaluate.measure(file,sid),'texture_sha256':texture_sha,'resident_level':levels[sid],'actual_codec_entry':entry,'residual_calibrated':False}
 e.unchanged();verify_sources();save(OUT/'metrics.json',{'targets':rows,'source_bindings':e.bindings,'new_test_residual_calibration_used':False});state.update(status='completed_new6_frozen_full_proxy_no_test_residual',PRN_unchanged=True,metrics_sha256=sha(OUT/'metrics.json'));save(OUT/'status.json',state)
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());save(OUT/'status.json',state);raise
