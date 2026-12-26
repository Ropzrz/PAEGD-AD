"""Frozen PNG only, fixed72 native texture images+6 gray total including initial12."""
from common import *
import os,subprocess,traceback,time
from native import prepare,inspect,template
from metrics import Evaluator
from qa_panels import panels
OUT=Path(sys.argv[1]);OUT.mkdir(exist_ok=False);chosen=load(B/'selected_png_freeze.json');assert chosen['optimization_steps_completed']==960;state={'status':'starting_frozen_PNG_transfer','pid':os.getpid(),'source_sha256':sha(__file__),'selected_png_freeze_sha256':sha(B/'selected_png_freeze.json'),'new_native_frames_total':12,'new_frames_this_transfer':0,'final6_opened':False,'prn_updates':0,'folders':{}};e=Evaluator();results={sid:{c:[] for c in ['I','F']} for sid in ALL};I=B/'frozen/initial.png';F=B/'frozen/selected.png';basefolder=Path(load(B/'baseline_launch.json')['output']);baseline=load(basefolder/'official_evaluation.json')['rows']
for sid,row in baseline.items():results[sid]['I'].append({**row,'repeat':1})
def persist():save(OUT/'status.json',state)
def run(cmd,log,env=None):
 with Path(log).open('x') as f:p=subprocess.Popen(cmd,cwd=B,env=env or {**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);state.update(child_pid=p.pid,child_command=cmd);persist();code=p.wait()
 assert code==0,('Technical failure; preserve, no retry',cmd,str(log))
def native(key,requests,rep):
 folder=prepare(OUT/key,requests,'Frozen selected PNG transfer, no optimization/selection, fixed78 total');plan=load(folder/'plan.json');plan['bound_dependencies'].update(load(B/'optimization_source_freeze.json')['bindings']);plan['bound_dependencies'].update({str(p):sha(p) for p in [B/'optimization_source_freeze.json',B/'selected_png_freeze.json']});assert all(sha(p)==h for p,h in load(B/'optimization_source_freeze.json')['bindings'].items());save(folder/'plan.json',plan);state['folders'][key]=str(folder);state['status']='rendering_'+key;persist();run([PY,'-u',str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)],folder/'supervisor.log');review=inspect(folder);state['new_native_frames_total']+=len(requests);state['new_frames_this_transfer']+=len(requests);persist()
 for row in review['rows']:
  if row['condition'].startswith('gray'):continue
  condition=row['condition'][0];r={**row,**e.measure(row['png'],row['sample_id']),'repeat':rep};results[row['sample_id']][condition].append(r)
 save(OUT/'all_native_evaluation.json',{'targets':results});return review
try:
 assert sha(I)==chosen['initial_png_sha256'] and sha(F)==chosen['png_sha256'];persist();native('optimization_F_r1',[(sid,'F_r1',F) for sid in reversed(OPT)],1)
 # The only entry to final6: all updates/selection completed and immutable already.
 assert sha(B/'selected_png_freeze.json')==state['selected_png_freeze_sha256'];state.update(status='preparing_final6_after_PNG_freeze',final6_opened=True);persist();gpu=admit_gpu(OUT/'final6_prepare_gpu.json');env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None);project=template()['project'];cmd=[str(BASE/'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'),project,'/Game/CityStreets/Maps/CityStreets','-ddc=InstalledNoZenLocalFallback','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],'-RenderOffscreen','-nohmd','-corelimit=8','-ExecutePythonScript='+str(B/'code/prepare_final6_editor.py'),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout'];run(cmd,OUT/'prepare_final6.log',env);assert load(B/'final6_assets.json')['original_assets_saved']==False
 from PIL import Image
 neutral=OUT/'neutral127.png';Image.new('RGB',(512,512),(127,127,127)).save(neutral);gray={};finallevels={}
 for sid in FINAL:
  review=native('final_'+sid+'_r1',[(sid,'gray',neutral),(sid,'I_r1',I),(sid,'F_r1',F)],1);gray[sid]=next({'png':r['png'],'sha256':r['png_sha256']} for r in review['rows'] if r['condition']=='gray');finallevels[sid]=next(r['resident_level'] for r in review['rows'] if r['condition']=='I_r1')
 save(OUT/'final6_gray_manifest.json',{'status':'new_independent_final6_gray_only_not_added_to313','rows':gray,'selected_png_freeze_sha256':state['selected_png_freeze_sha256']});save(OUT/'final6_resident_levels.json',{'levels':finallevels,'source':'initialI only; same preregistered stable draw rule'})
 requests=[]
 for k,sid in enumerate(reversed(ALL)):
  for condition in (['I','F'] if k%2==0 else ['F','I']):requests.append((sid,condition+'_r2',I if condition=='I' else F))
 native('all18_repeat',requests,2)
 assert state['new_native_frames_total']==78 and all(len(results[sid][c])==2 for sid in ALL for c in ['I','F']);state['status']='computing_postfreeze_final6_proxy';persist();admit_gpu(OUT/'final_proxy_gpu.json');job={'output':str(OUT/'final_proxy'),'gpu_preflight':str(OUT/'final_proxy_gpu.json'),'gray_manifest':str(OUT/'final6_gray_manifest.json'),'levels':str(OUT/'final6_resident_levels.json')};save(OUT/'final_proxy_job.json',job);run([PY,'-u',str(B/'code/final_proxy.py'),str(OUT/'final_proxy_job.json')],OUT/'final_proxy.log');proxy={sid:{} for sid in FINAL}
 for row in load(OUT/'final_proxy/status.json')['rows']:proxy[row['sample_id']][row['condition']]={**row,**e.measure(row['png'],row['sample_id'])}
 save(OUT/'final6_proxy_evaluation.json',{'targets':proxy})
 for repeat in [1,2]:
  pairs={sid:[('I round'+str(repeat),results[sid]['I'][repeat-1]['png']),('F round'+str(repeat),results[sid]['F'][repeat-1]['png'])] for sid in ALL};panels(OUT/('qa_pairs_r'+str(repeat)),ALL,pairs)
 pairs={sid:[('original fixed reference',next((R/'MovieRenders'/sid).glob('LS_TruckRendering.rgb.'+sid+'.*'))),('new neutral127 gray',gray[sid]['png'])] for sid in FINAL};panels(OUT/'qa_final_gray',FINAL,pairs);assert sha(F)==chosen['png_sha256'] and sha(B/'selected_png_freeze.json')==state['selected_png_freeze_sha256'];state.update(status='completed78_native_plus_final_proxy_pending_all_visual_and_audit',optimization_may_resume=False,additional_frames_allowed=False);persist()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
