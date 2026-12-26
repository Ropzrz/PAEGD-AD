"""Detached organizer for the one existing baseline PID; never relaunches UE."""
from pathlib import Path
import json,os,time,traceback
from evaluate_native import evaluate,dump,sha
B=Path('/data/zhurunze/TACO_Reproduction/experiments/ue_feedback_20261030')
launch=json.loads((B/'baseline_launch.json').read_text());folder=Path(launch['output']);pid=launch['pid']
statusfile=B/'baseline_organizer_status.json';record={'status':'waiting_on_existing_baseline_pid','pid':os.getpid(),'capture_pid':pid,'baseline':str(folder),'source_sha256':sha(__file__),'evaluator_sha256':sha(Path(__file__).with_name('evaluate_native.py'))};dump(statusfile,record)
try:
 while True:
  sf=folder/'status.json';state=json.loads(sf.read_text()) if sf.exists() else {}
  if state.get('status')=='completed_awaiting_quality_and_memory_review':break
  if state.get('status','').startswith('failed'):raise RuntimeError('Native capture stopped; preserve all results, no retry: '+str(state))
  proc=Path('/proc')/str(pid)/'stat'
  if not proc.exists() or proc.read_text().split(') ',1)[1].split()[0]=='Z':raise RuntimeError('Capture PID terminal/missing without successful completion; no retry')
  cmd=(Path('/proc')/str(pid)/'cmdline').read_bytes()
  assert str(folder).encode() in cmd and b'run_draw_capture.py' in cmd,'PID identity changed'
  time.sleep(10)
 record['status']='evaluating_completed_baseline_cpu';dump(statusfile,record);r=evaluate(folder)
 record.update(status='completed_baseline_cpu_evaluation_pending_visual_and_candidate_implementation',evaluation=str(folder/'official_evaluation.json'),evaluation_sha256=sha(folder/'official_evaluation.json'),calibration=r['calibration'],E=r['E'],captured=6,total_development_budget=24,remaining_development_budget=18);dump(statusfile,record)
except BaseException:
 record.update(status='failed_stopped_preserve_no_retry',error=traceback.format_exc());dump(statusfile,record);raise
