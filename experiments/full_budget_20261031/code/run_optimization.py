"""Keep one optimizer and real codec job alive independent of SSH; no retry."""
from common import *
import os,subprocess,time,traceback,signal
OUT=Path(sys.argv[1]);state={'status':'starting','pid':os.getpid(),'output':str(OUT),'prn_updates':0,'final6_images_read':0};children=[]
def persist():save(OUT/'supervisor_status.json',state)
def child(cmd,log):
 with Path(log).open('x') as f:p=subprocess.Popen(cmd,cwd=B,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 children.append(p);return p
try:
 persist();codec=child([PY,'-u',str(B/'code/codec_engine.py'),str(OUT/'codec_session')],OUT/'codec_supervisor.log');state.update(status='waiting_for_real_codec_ready',codec_supervisor_pid=codec.pid);persist();started=time.monotonic()
 while not (OUT/'codec_session/ready.json').exists():
  assert codec.poll() is None,'Codec terminated before ready';assert time.monotonic()-started<1800;time.sleep(2)
 state.update(status='admitting_optimizer_GPU');persist();admit_gpu(OUT/'optimize_gpu_preflight.json');job={'output':str(OUT/'optimize'),'codec_session':str(OUT/'codec_session'),'gpu_preflight':str(OUT/'optimize_gpu_preflight.json')};save(OUT/'optimize_job.json',job);worker=child([PY,'-u',str(B/'code/optimize.py'),str(OUT/'optimize_job.json')],OUT/'optimize.log');state.update(status='running960_actual_codec_attack',optimizer_pid=worker.pid,physical_gpu=load(OUT/'optimize_gpu_preflight.json')['chosen']['physical_index']);persist()
 assert worker.wait()==0,'Optimizer failure; no restart';assert codec.wait(timeout=900)==0;from select_png import main as select_png;select_png(OUT);state.update(status='completed960_and_selected_PNG_starting_native_transfer',selected_png_sha256=load(B/'selected_png_freeze.json')['png_sha256']);persist();transfer=OUT/'transfer';capture=child([PY,'-u',str(B/'code/run_transfer.py'),str(transfer)],OUT/'transfer_supervisor.log');save(B/'transfer_launch.json',{'pid':capture.pid,'output':str(transfer),'source_sha256':sha(B/'code/run_transfer.py'),'selected_png_freeze_sha256':sha(B/'selected_png_freeze.json'),'detached_parent':os.getpid()});state.update(status='running_frozen_PNG_native_transfer',transfer_pid=capture.pid);persist();assert capture.wait()==0,'Native transfer technical stop; no retry';state.update(status='completed960_and78UE_pending_actual_visual_and_final_audit');persist()
except BaseException:
 state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist()
 # Stop only owned process groups, and only after technical failure, never contention.
 for p in children:
  if p.poll() is None:
   try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=60)
   except (ProcessLookupError,subprocess.TimeoutExpired):pass
 raise
