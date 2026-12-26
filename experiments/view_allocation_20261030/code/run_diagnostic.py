"""Detached fresh-admission launcher for the single fixed D diagnostic."""
import os,sys,subprocess,traceback
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/view_allocation_20261030';sys.path.insert(0,str(R/'experiments/ue_feedback_20261030/code'))
from feedback_common import load,save,sha,admit_gpu
OUT=Path(sys.argv[1]);state={'status':'admitting_d_diagnostic','pid':os.getpid(),'source_sha256':sha(__file__),'output':str(OUT),'new_UE_images':0}
def persist():save(OUT/'supervisor_status.json',state)
try:
 persist();admit_gpu(OUT/'gpu_preflight.json');job={'output':str(OUT/'diagnostic'),'gpu_preflight':str(OUT/'gpu_preflight.json')};save(OUT/'job.json',job)
 command=['/data/zhurunze/miniforge3-taco/envs/taco/bin/python','-u',str(B/'code/diagnose_d.py'),str(OUT/'job.json')]
 with (OUT/'diagnostic.log').open('x') as log:
  child=subprocess.Popen(command,cwd=B,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);state.update(status='running_d_diagnostic',child_pid=child.pid,command=command);persist();code=child.wait()
 assert code==0;result=load(OUT/'diagnostic/status.json');assert result['status']=='completed_bounded_d_combination_gradient_diagnosis';state.update(status='completed_d_diagnostic',selected_branch=result['selected_branch']);persist()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
