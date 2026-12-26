"""Original initial texture only: capture12, measure residency, CPU formal metrics."""
from common import *
import os,subprocess,traceback
from native import inspect
folder=Path(sys.argv[1]);state={'status':'starting_initial12','pid':os.getpid(),'new_UE_images':0,'final6_images_read':0,'prn_updates':0,'optimization_steps':0}
def persist():save(folder/'coordinator_status.json',state)
try:
 with (folder/'native_supervisor.log').open('x') as log:
  env=os.environ.copy();env.pop('CUDA_VISIBLE_DEVICES',None);p=subprocess.Popen([PY,'-u',str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)],cwd=B,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);state.update(status='rendering_initial12',child_pid=p.pid,child_command=[PY,str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)]);persist();assert p.wait()==0
 result=inspect(folder);state.update(status='scoring_initial12',new_UE_images=12);persist();from metrics import Evaluator;e=Evaluator();rows={r['sample_id']:{**r,**e.measure(r['png'],r['sample_id'])} for r in result['rows']};save(folder/'official_evaluation.json',{'status':'completed_initial12_CPU_metrics','rows':rows});levels={r['sample_id']:r['resident_level'] for r in result['rows']};assert set(levels)==set(OPT);save(B/'resident_levels.json',{'status':'measured_initial12_stable_last10_draws','levels':levels,'source_contract_review':str(folder/'contract_review.json'),'source_sha256':sha(folder/'contract_review.json'),'method':'stable resident base only; per-fragment sampling approximation unchanged'});state.update(status='completed_initial12_pending_actual_visual_review',levels=levels);persist()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
