"""Detached, source-bound NullRHI pool asset preparation. No native images."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,subprocess,sys,time,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/ue_surface_gradient_20261105';BASE=Path('/data/zhurunze/ue-gray-migration')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 out=Path(sys.argv[1]);out.mkdir(exist_ok=False);proof=load(B/'asset_source_freeze.json')
 state={'status':'starting_CPU_asset_preparation_no_native_images','pid':os.getpid(),'output':str(out),'new_native_images':0,'PRN_or_corrector_training_updates':0,'texture_updates':0}
 def persist():save(out/'status.json',state);save(B/'asset_preparation_status.json',state)
 def verify():
  for p,h in proof['bindings'].items():assert sha(p)==h,p
 try:
  persist();verify();lock=(BASE/'guarded_organizer.lock').open('a')
  while True:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:state['status']='waiting_before_CPU_asset_preparation_for_own_UE_lock';persist();time.sleep(30)
  env=os.environ.copy();env.update(proof['environment']);env['CUDA_VISIBLE_DEVICES']=''
  for role,script in [('prepare_pool24_assets','prepare_pool_assets_editor.py'),('readback_pool24_channels','read_pool_assets_editor.py')]:
   verify();cmd=[proof['engine_cmd'],proof['project'],'/Game/CityStreets/Maps/CityStreets','-ddc=InstalledNoZenLocalFallback','-editor','-nullrhi','-unattended','-nohmd','-corelimit=8','-ExecutePythonScript='+str(B/'code'/script),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-nosplash','-nosound','-stdout','-abslog='+str(out/(role+'_engine.log'))]
   with (out/(role+'_stdout.log')).open('x') as stream:
    p=subprocess.Popen(cmd,cwd=B,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    state.update(status=role,child_pid=p.pid,child_command=cmd);persist()
    try:rc=p.wait(timeout=2400)
    except subprocess.TimeoutExpired:
     p.terminate();p.wait(timeout=30);raise RuntimeError('Own CPU asset editor exceeded frozen40min timeout')
    assert rc==0,(role,rc)
  assets=load(B/'prepared_assets_pool24.json');readback=load(B/'data/pool24_camera_asset_readback.json')
  assert not assets['original_assets_saved'] and len(assets['views'])==len(readback['rows'])==24
  assert readback['MRQ_or_image_calls']==0 and readback['assets_saved'] is False
  verify();state.update(status='completed_CPU_pool24_asset_creation_and_saved_channel_readback_pending_gray_capture',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),GPU_or_native_capture_started=False);persist()
 except BaseException:
  state.update(status='failed_CPU_asset_preparation_no_automatic_retry',error=traceback.format_exc());persist();raise
if __name__=='__main__':main()
