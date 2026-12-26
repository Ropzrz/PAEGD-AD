"""Exactly one bounded actual UE encoding request after fresh GPU admission."""
import os,sys,subprocess,traceback,time
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');sys.path.insert(0,str(R/'code'))
from feedback_common import B,sha,load,save,admit_gpu
PNG=Path(sys.argv[1]);SESSION=Path(sys.argv[2]);SESSION.mkdir(parents=True,exist_ok=False)
for n in ['requests','responses','payloads','client_pngs']:(SESSION/n).mkdir()
report={'status':'admitting_actual_codec','png_sha256':sha(PNG),'source_sha256':sha(__file__),'pid':os.getpid()};save(SESSION/'status.json',report)
engine=None
try:
 gpu=admit_gpu(SESSION/'gpu_preflight.json');project=Path('/data/zhurunze/ue-gray-migration/codec_bridge/20261028_160425_UTC');editor=R/'code/ue_codec_online_editor.py'
 save(SESSION/'session.json',{'max_requests':1,'png_sha256':sha(PNG),'editor_sha256':sha(editor)})
 env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None);env['TACO_CODEC_ONLINE_SESSION']=str(SESSION)
 cmd=['/data/zhurunze/ue-gray-migration/UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd',str(project/'CodecProbe.uproject'),'/Engine/Maps/Entry','-ddc=InstalledNoZenLocalFallback','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],'-RenderOffscreen','-nohmd','-corelimit=8','-ExecutePythonScript='+str(editor),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout','-FullStdOutLogOutput','-abslog='+str(SESSION/'engine.log')]
 save(SESSION/'launch.json',{'command':cmd,'gpu':gpu['chosen'],'project_sha256':sha(project/'CodecProbe.uproject')})
 with (SESSION/'stdout.log').open('x') as log:
  engine=subprocess.Popen(cmd,cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  report.update(status='actual_codec_running',engine_pid=engine.pid,physical_gpu=gpu['chosen']['physical_index']);save(SESSION/'status.json',report)
  os.environ['CUDA_VISIBLE_DEVICES']=''
  from ue_codec_client import UECodecClient
  client=UECodecClient(SESSION,timeout=600);client.encode_png(PNG)
  result=client.last_response;meta=result['metadata']
  assert meta['pixel_format']=='PF_DXT1' and meta['srgb'] and meta['encoder']=='UE5 Oodle Texture' and meta['oodle_rdo']==0 and meta['oodle_effort']==20 and len(meta['mips'])==10
  assert engine.wait(timeout=900)==0 and load(SESSION/'worker_completed.json')['requests']==1
 mips=[]
 for i,m in enumerate(meta['mips']):
  assert m['index']==i and m['width']==m['height']==max(1,512//2**i)
  mips.append({**m,'sha256':sha(m['file'])})
 entry={'png_sha256':sha(PNG),'png':str(PNG),'mips':mips,'actual_new_requests':1,'response':str(SESSION/'responses/000000.json'),'response_sha256':sha(SESSION/'responses/000000.json'),'encoder':meta['encoder'],'oodle_rdo':0,'oodle_effort':20,'source_sha256':sha(__file__)};save(SESSION/'entry.json',entry)
 report.update(status='completed_actual_codec',entry=str(SESSION/'entry.json'),entry_sha256=sha(SESSION/'entry.json'));save(SESSION/'status.json',report)
except BaseException:
 report.update(status='failed_stopped_no_retry',error=traceback.format_exc());save(SESSION/'status.json',report)
 if engine and engine.poll() is None:engine.terminate();engine.wait(timeout=60)
 raise
