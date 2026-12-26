"""Detached organizer for one existing baseline; never relaunches a capture."""
from pathlib import Path
import os,sys,time,traceback
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/survival_anchor_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import load,save,sha
launch=load(B/'baseline_launch.json');folder=Path(launch['output']);pid=launch['pid']
record={'status':'waiting_for_existing_baseline','pid':os.getpid(),'capture_pid':pid,'folder':str(folder),'source_sha256':sha(__file__),'metric_source_sha256':sha(B/'code/evaluate_factorial.py')}
save(B/'baseline_organizer_status.json',record)
try:
 while True:
  p=folder/'status.json';state=load(p) if p.exists() else {}
  if state.get('status')=='completed_awaiting_quality_and_memory_review':break
  if state.get('status','').startswith('failed'):raise RuntimeError('Existing baseline stopped; preserve no retry: '+str(state))
  proc=Path('/proc')/str(pid);cmd=proc/'cmdline'
  if not cmd.exists() or str(folder).encode() not in cmd.read_bytes():raise RuntimeError('Baseline PID missing/identity changed without successful result')
  time.sleep(10)
 record['status']='evaluating_existing_baseline_cpu';save(B/'baseline_organizer_status.json',record)
 from evaluate_factorial import evaluate
 from review_native import inspect
 report=evaluate(folder);inspect(folder)
 record.update(status='completed_baseline_metrics_contract_pending_visual',evaluation=str(folder/'official_evaluation.json'),evaluation_sha256=sha(folder/'official_evaluation.json'),qa_panel=str(folder/'qa_all_development.png'),GS=report['GS'],GV=report['GV'],new_UE_images=6,remaining_frame_budget=18);save(B/'baseline_organizer_status.json',record)
except BaseException:
 record.update(status='failed_stopped_preserve_no_retry',error=traceback.format_exc());save(B/'baseline_organizer_status.json',record);raise
