"""One bounded641 actual codec service on a newly admitted GPU, no dummy requests."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';BASE=Path('/data/zhurunze/ue-gray-migration')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 job=load(sys.argv[1]);S=Path(job['session']);S.mkdir(exist_ok=False)
 for name in ['requests','responses','payloads','client_pngs']:(S/name).mkdir()
 proof=load(job['attack_source_freeze'])
 for p,h in proof['bindings'].items():assert sha(p)==h,p
 assert proof['shared_gradient_preflight_passed']
 state={'status':'admitting_actual641_codec','pid':os.getpid(),'max_requests':641,'new_UE_frames':0};save(S/'status.json',state)
 try:
  while True:
   select=subprocess.run(['python3',str(BASE/'select_ue_guarded_gpu.py'),'--min-free-mib','20000','--stable-seconds','20','--exclude-gpus','','--output',str(S/'gpu_preflight.json')],capture_output=True,text=True)
   if select.returncode==0:break
   assert (S/'gpu_preflight.json').exists() and load(S/'gpu_preflight.json').get('status')=='no_idle_candidate',select.stdout+select.stderr
   state['status']='waiting_for_idle_GPU_before_actual_codec_launch';save(S/'status.json',state);time.sleep(30)
  gpu=load(S/'gpu_preflight.json');assert gpu['chosen']['physical_index'] in [0,1,2,3]
  save(S/'python_gpu_preflight.json',{'physical_index':gpu['chosen']['physical_index'],'uuid':gpu['chosen']['uuid'],'source_gpu_preflight_sha256':sha(S/'gpu_preflight.json')})
  editor=R/'code/ue_codec_online_editor.py';project=BASE/'codec_bridge/20261028_160425_UTC';env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None);env['TACO_CODEC_ONLINE_SESSION']=str(S)
  save(S/'session.json',{'max_requests':641,'attack_source_freeze_sha256':sha(job['attack_source_freeze']),'editor_sha256':sha(editor),'source_sha256':sha(__file__)})
  cmd=[str(BASE/'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'),str(project/'CodecProbe.uproject'),'/Engine/Maps/Entry','-ddc=InstalledNoZenLocalFallback','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],'-RenderOffscreen','-nohmd','-corelimit=8','-ExecutePythonScript='+str(editor),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout','-FullStdOutLogOutput','-abslog='+str(S/'engine.log')]
  save(S/'launch.json',{'command':cmd,'gpu':gpu['chosen'],'foreign_process_action':'log_only_no_proactive_yield'})
  with (S/'stdout.log').open('x') as log:
   engine=subprocess.Popen(cmd,cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   state.update(status='actual641_codec_service_running',engine_pid=engine.pid,physical_gpu=gpu['chosen']['physical_index']);save(S/'status.json',state);code=engine.wait()
  assert code==0 and load(S/'worker_completed.json')['requests']==641
  state.update(status='completed641_actual_codec_requests',requests=641);save(S/'status.json',state)
 except BaseException:
  state.update(status='failed_stopped_no_retry',error=traceback.format_exc());save(S/'status.json',state);raise
if __name__=='__main__':main()
