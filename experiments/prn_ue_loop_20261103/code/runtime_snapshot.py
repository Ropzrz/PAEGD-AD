"""Read-only actual handles for current PRN-prior UE-loop preparation/run."""
from pathlib import Path
import datetime,json,subprocess,time
B=Path('/data/zhurunze/TACO_Reproduction/experiments/prn_ue_loop_20261103')
def load(p):
 for i in range(3):
  try:return json.loads(Path(p).read_text())
  except (FileNotFoundError,json.JSONDecodeError):
   if i==2:return {}
   time.sleep(.1)
def command(pid):
 try:return (Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\0')[:-1]
 except (OSError,TypeError):return []
def main():
 s=load(B/'stage_status.json');design=load(B/'design_freeze.json');launches=[(x,load(B/x)) for x in ['stage_launch.json','context_launch.json','gray_launch.json','asset_launch.json'] if (B/x).exists()];name,launch=next(((n,l) for n,l in launches if l.get('pid')==s.get('pid')),launches[0] if launches else (None,{}));pid=launch.get('pid');child=s.get('child_pid')
 result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':'prn_ue_loop_20261103','status':s.get('status','preparing_fixed_sources_not_launched'),'coordinator_pid':pid,'coordinator_handle_live':bool(launch.get('command') and command(pid)==launch['command']),'child_pid':child,'child_handle_live':bool(s.get('child_command') and command(child)==s['child_command']),'optimization_updates_completed':s.get('texture_updates',0),'optimization_updates_frozen':design.get('updates'),'new_native_images':s.get('new_native_images',0),'successful_native_cap':480,'normal_success_plan_cap':448,'final_pool_size':len(design.get('final_pool_ids',[])),'source_implementation_admission_complete':(B/'execution_source_freeze.json').exists(),'new_PRN_or_corrector_training_updates':0,'previous_shared_corrector_result_is_historical':True}
 if s.get('error'):result['terminal_error']=s['error']
 result['phase_handles']=[{'launch_file':n,'pid':l.get('pid'),'actual_handle_live':bool(l.get('command') and command(l.get('pid'))==l['command']),'status':load(Path(l['output'])/'status.json').get('status')} for n,l in launches if l.get('output')]
 result['gray_successes']=s.get('gray_successes',0);result['gray_missing']=s.get('gray_missing',[]);result['native_cost']=s.get('native_cost')
 child_args=command(child)
 if result['coordinator_handle_live'] and result['child_handle_live'] and '--plan-dir' in child_args:
  folder=Path(child_args[child_args.index('--plan-dir')+1]);native=load(folder/'status.json');epid=native.get('child_pid');label=native.get('job_label');engine_args=command(epid)
  result['native_status']={k:native.get(k) for k in ['status','gpu','job_label','child_pid']}
  result['native_engine_handle_live']=bool(engine_args and '-abslog='+str(folder/(str(label)+'_engine.log')) in engine_args)
 p=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True);result['GPU_index_freeMiB_utilization']=p.stdout.strip().splitlines() if p.returncode==0 else None
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
