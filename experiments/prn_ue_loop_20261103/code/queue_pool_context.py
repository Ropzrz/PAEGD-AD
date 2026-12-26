"""Detached technical-context queue; preserves gray coordinator until terminal."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,subprocess,sys,time,traceback
from native_budget import Budget
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';BASE=Path('/data/zhurunze/ue-gray-migration');PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python'
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 out=Path(sys.argv[1]);out.mkdir(exist_ok=False);proof=load(B/'context_source_freeze.json');launch=load(B/'gray_launch.json');gray=Path(launch['output']);state={'pid':os.getpid(),'status':'queued_waiting_for_fixed_gray_attempts','output':str(out),'new_native_images':0,'texture_updates':0};owns_phase=False
 def persist():
  save(out/'status.json',state)
  if owns_phase:
   cost=Budget().summary();state.update(native_cost=cost,new_native_images=cost['actual_native_PNGs_produced'],gray_successes=load(gray/'status.json').get('gray_successes',0))
   save(B/'stage_status.json',state)
 def run(cmd,label):
  with (out/(label+'.log')).open('x') as log:p=subprocess.Popen(cmd,cwd=B,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  state.update(status=label,child_pid=p.pid,child_command=cmd);persist();assert p.wait()==0,label
 try:
  persist()
  for p,h in proof['bindings'].items():assert sha(p)==h,p
  while True:
   try:s=load(gray/'status.json')
   except (FileNotFoundError,json.JSONDecodeError):time.sleep(1);continue
   if s['status']=='completed_fixed_pool24_gray_attempts_pending_geometry_and_actual_visual_QA':break
   if s['status'].startswith('failed_'):raise RuntimeError('Gray phase substantive stop; do not shrink to its prefix: '+s.get('error',''))
   proc=Path('/proc')/str(launch['pid'])/'cmdline'
   try:cmd=proc.read_bytes().decode().split('\0')[:-1]
   except OSError:cmd=[]
   assert cmd==launch['command'],'Gray handle missing without terminal evidence; inspect, do not restart it'
   time.sleep(30)
  lock=(B/'data/phase_controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX);owns_phase=True
  while True:
   state['status']='waiting_for_GPU_to_build_pool_geometry_no_PRN';persist()
   p=subprocess.run(['python3',str(BASE/'select_ue_guarded_gpu.py'),'--min-free-mib','20000','--stable-seconds','20','--exclude-gpus','','--output',str(out/'gpu_preflight.json')],capture_output=True,text=True)
   if p.returncode==0:break
   assert load(out/'gpu_preflight.json').get('status')=='no_idle_candidate',p.stdout+p.stderr;time.sleep(30)
  job=out/'context_job.json';save(job,{'gpu_preflight':str(out/'gpu_preflight.json'),'output':str(out/'contexts'),'gray_rows':str(gray/'gray_rows.json')})
  run([PY,str(B/'code/build_pool_context.py'),str(job)],'building_pool_technical_contexts')
  run([PY,str(B/'code/make_pool_QA_panels.py')],'producing_actual_pool_QA_panels')
  state.update(status='completed_pool_contexts_pending_actual_visual_QA_and_frozen_valid_subset',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());persist()
 except BaseException:
  state.update(status='failed_pool_context_queue_substantive_stop',error=traceback.format_exc());persist();raise
if __name__=='__main__':main()
