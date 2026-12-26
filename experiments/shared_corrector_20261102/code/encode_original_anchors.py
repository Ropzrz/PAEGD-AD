"""One bounded249-texture actual UE/Oodle encoding job; zero native captures."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,time,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';BASE=Path('/data/zhurunze/ue-gray-migration')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');S=B/('original_codec_'+stamp);S.mkdir()
for name in ['requests','responses','payloads','client_pngs','entries']:(S/name).mkdir()
state={'status':'admitting_GPU','pid':os.getpid(),'max_requests':249,'completed_requests':0,'new_UE_frames':0,'training_updates':0};engine=None
def persist():save(S/'status.json',state)
try:
 persist();manifest=B/'data/original_anchor_manifest.json';inputs=load(manifest);assert inputs['camera_count']==inputs['unique_prepared_texture_count']==249
 for p,h in inputs['source_bindings'].items():assert sha(p)==h,p
 selection=subprocess.run(['python3',str(BASE/'select_ue_guarded_gpu.py'),'--min-free-mib','20000','--stable-seconds','20','--exclude-gpus','','--output',str(S/'gpu_preflight.json')],capture_output=True,text=True)
 assert selection.returncode==0,selection.stdout+selection.stderr
 gpu=load(S/'gpu_preflight.json');env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None);env['TACO_CODEC_ONLINE_SESSION']=str(S)
 editor=R/'code/ue_codec_online_editor.py';project=BASE/'codec_bridge/20261028_160425_UTC';binary=BASE/'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'
 save(S/'session.json',{'max_requests':249,'source_manifest_sha256':sha(manifest),'editor_sha256':sha(editor),'source_sha256':sha(__file__)})
 cmd=[str(binary),str(project/'CodecProbe.uproject'),'/Engine/Maps/Entry','-ddc=InstalledNoZenLocalFallback','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],'-RenderOffscreen','-nohmd','-corelimit=8','-ExecutePythonScript='+str(editor),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout','-FullStdOutLogOutput','-abslog='+str(S/'engine.log')]
 save(S/'launch.json',{'command':cmd,'gpu':gpu['chosen'],'foreign_process_action':'log_only_no_proactive_yield','source_manifest_sha256':sha(manifest)})
 with (S/'stdout.log').open('x') as log:
  engine=subprocess.Popen(cmd,cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
 state.update(status='waiting_actual_UE_codec_ready',engine_pid=engine.pid,physical_gpu=gpu['chosen']['physical_index']);persist();started=time.monotonic()
 while not (S/'ready.json').exists():
  assert engine.poll() is None and time.monotonic()-started<1200,'Actual codec readiness failed'
  time.sleep(2)
 sys.path.insert(0,str(R/'code'))
 from ue_codec_client import UECodecClient
 client=UECodecClient(S,timeout=600);entries={}
 for h,row in sorted(inputs['textures'].items()):
  assert sha(row['png'])==h;client.encode_png(row['png']);response=client.last_response;m=response['metadata']
  assert m['encoder']=='UE5 Oodle Texture' and m['pixel_format']=='PF_DXT1' and m['srgb'] and m['oodle_effort']==20 and m['oodle_rdo']==0 and len(m['mips'])==10 and not response['assets_saved']
  mips=[{**x,'sha256':sha(x['file'])} for x in m['mips']];rp=S/'responses'/f'{client.next_id-1:06d}.json';ep=S/'entries'/(h+'.json')
  save(ep,{'png':row['png'],'png_sha256':h,'response':str(rp),'response_sha256':sha(rp),'mips':mips,'cache_hit':response['cache_hit']})
  entries[h]={'entry':str(ep),'entry_sha256':sha(ep)};state.update(status='encoding_original249_actual_UE_Oodle',completed_requests=client.next_id);persist()
 assert engine.wait(timeout=600)==0 and load(S/'worker_completed.json')['requests']==249
 save(S/'manifest.json',{'status':'completed249_original_training_texture_actual_codec_chains','entries':entries,'source_manifest_sha256':sha(manifest),'new_UE_frames':0,'training_updates':0,'source_sha256':sha(__file__)})
 state.update(status='completed249_original_training_texture_actual_codec_chains',manifest_sha256=sha(S/'manifest.json'));persist()
except BaseException:
 state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist()
 if engine and engine.poll() is None:engine.terminate();engine.wait(timeout=60)
 raise
