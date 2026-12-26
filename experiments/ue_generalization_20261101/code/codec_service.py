# Derived from immutable parent codec_engine.py SHA256=1f68ee1d7e41a8e3077f615a3cbd3cb801e5a0e12f3c211eccd1e404616254e5; stage paths/gates only, parent file unchanged.
"""Detached bounded actual-codec service; real requests only, original assets untouched."""
from stage_common import *
import os,subprocess,time,traceback
S=Path(sys.argv[1]);S.mkdir(exist_ok=False)
for n in ['requests','responses','payloads','client_pngs']:(S/n).mkdir()
state={'status':'admitting_actual_codec','pid':os.getpid(),'max_requests':641,'source_sha256':sha(__file__)}
def persist():save(S/'status.json',state)
engine=None
try:
 persist();gpu=load(sys.argv[2]) if len(sys.argv)>2 else admit_gpu(S/'gpu_preflight.json');assert gpu['chosen']['physical_index'] in range(4);save(S/'gpu_preflight.json',gpu);project=BASE/'codec_bridge/20261028_160425_UTC';editor=R/'code/ue_codec_online_editor.py';env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None);env['TACO_CODEC_ONLINE_SESSION']=str(S);save(S/'session.json',{'max_requests':641,'protocol_freeze_sha256':sha(B/'protocol_freeze.json'),'source_freeze_sha256':sha(B/'optimization_source_freeze.json'),'editor_sha256':sha(editor)})
 cmd=[str(BASE/'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'),str(project/'CodecProbe.uproject'),'/Engine/Maps/Entry','-ddc=InstalledNoZenLocalFallback','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],'-RenderOffscreen','-nohmd','-corelimit=8','-ExecutePythonScript='+str(editor),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout','-FullStdOutLogOutput','-abslog='+str(S/'engine.log')];save(S/'launch.json',{'command':cmd,'gpu':gpu['chosen'],'engine_editor_sha256':sha(editor)})
 with (S/'stdout.log').open('x') as log:
  engine=subprocess.Popen(cmd,cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=False);state.update(status='actual_codec_service_running',engine_pid=engine.pid,physical_gpu=gpu['chosen']['physical_index'],gpu_uuid=gpu['chosen']['uuid']);persist();code=engine.wait()
 assert code==0 and load(S/'worker_completed.json')['requests']==641;state.update(status='completed641_actual_codec_requests',requests=641);persist()
except BaseException:
 state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist()
 if engine and engine.poll() is None:engine.terminate();engine.wait(timeout=60)
 raise
