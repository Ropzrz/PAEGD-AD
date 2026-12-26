"""One detached four-block protocol, one UE choice, one confirmation, conditional new6."""
from stage_common import *
import os,time,subprocess,traceback,signal,shutil
from native_capture import prepare,inspect,template
from official_metrics import Evaluator
from decisions import judge,choose,confirmation
from qa_panels import panels
OUT=Path(sys.argv[1]);assert OUT.is_dir();state={**load(B/'stage_status.json'),'status':'starting_complete_fixed_protocol','pid':os.getpid(),'output':str(OUT),'steps_completed':0,'new_UE_frames':0,'native_folders':{},'checkpoints':{},'optimization_started':False,'prn_updates':0,'new_test_images_read':False,'source_sha256':sha(__file__)};children=[];qa=[];evaluator=Evaluator();initial=load(B/'initial_calibration_sources.json')['anchors'];reference={sid:initial[1]['rows'][sid]['native'] for sid in OPT};bank=initial;candidate_rows={};test_levels={}
def persist():save(OUT/'status.json',state);save(B/'stage_status.json',state)
def start(cmd,log,env=None):
 with Path(log).open('x') as f:p=subprocess.Popen(cmd,cwd=B,env=env or {**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 children.append(p);state.update(child_pid=p.pid,child_command=cmd);persist();return p
def run(cmd,log,env=None):
 p=start(cmd,log,env);assert p.wait()==0,('Technical stop, no retry',cmd,str(log))
def sheets(name,ids,pairs):
 folder=OUT/'qa'/name;folder.parent.mkdir(exist_ok=True);panels(folder,ids,pairs)
 for p in sorted(folder.glob('panel_*.png')):qa.append({'panel':str(p),'sha256':sha(p),'group':name})
 save(OUT/'qa_manifest.json',{'panels':qa,'actual_visual_review_complete':False});return folder
def native(name,requests,repeat):
 folder=prepare(OUT/name,requests,'UE feedback fixed4x240, max90 new frames, no automatic retry');p=load(folder/'plan.json');p['bound_dependencies'].update(load(B/'execution_source_freeze.json')['bindings']);p['bound_dependencies'][str(B/'execution_source_freeze.json')]=sha(B/'execution_source_freeze.json')
 for name2 in ['selected_png_freeze.json','new_test_correspondence_gate.json']:
  f=B/name2
  if f.exists():p['bound_dependencies'][str(f)]=sha(f)
 save(folder/'plan.json',p);state['native_folders'][name]=str(folder);state['status']='rendering_'+name;persist();run([PY,'-u',str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)],folder/'supervisor.log');review=inspect(folder);metrics={}
 for row in review['rows']:
  sid=row['sample_id'];condition=row['condition']
  if sid in FINAL and not condition.startswith('gray'):
   if sid in test_levels:assert row['resident_level']==test_levels[sid],(sid,'independent I/F residency changed')
   else:assert condition=='I_test_r1';test_levels[sid]=row['resident_level']
  if not condition.startswith('gray'):metrics[sid]={**row,**evaluator.measure(row['png'],sid),'repeat':repeat}
 state['new_UE_frames']+=len(review['rows']);assert state['new_UE_frames']<=90;persist();save(folder/'official_metrics.json',{'rows':metrics});return review,metrics
def finish(reason):
 verify_sources();state.update(status='completed_fixed_protocol_pending_actual_visual_and_requirement_audit',branch=reason,steps_completed=960,optimization_started=True,additional_optimization_allowed=False,additional_native_frames_allowed=False);persist();save(OUT/'decisions_and_metrics.json',{'checkpoints':state['checkpoints'],'choice':load(OUT/'choice.json'),'confirmation':state.get('confirmation'),'branch':reason,'native_frames':state['new_UE_frames'],'new_test_metrics':state.get('new_test_metrics')})
def main():
 global bank
 verify_sources();assert load(B/'preflight_canonical_anchors/status.json')['status']=='passed24_canonical_actual_coded_anchors_48_exact_UE_inputs';persist()
 for block in [1,2,3,4]:
  verify_sources();bankfile=OUT/f'anchor_bank_{block}.json';save(bankfile,{'anchors':bank,'block':block,'retention':'latest2 chronological, rejected candidates included'});gpu_file=OUT/f'block_{block}_GPU.json';state['status']='waiting_for_block_GPU_'+str(block);persist();admit_gpu(gpu_file);session=OUT/f'codec_{block}';codec=start([PY,'-u',str(B/'code/codec_service.py'),str(session),str(gpu_file)],OUT/f'codec_{block}.log');started=time.monotonic()
  while not (session/'ready.json').exists():
   assert codec.poll() is None and time.monotonic()-started<1800,'Codec not ready';time.sleep(2)
  # One admission covers this real codec+optimizer block. Recheck observation,
  # but never yield/kill the admitted codec because a foreign process appears.
  snapshot=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True);(OUT/f'block_{block}_pre_optimizer_gpu_snapshot.txt').write_text(snapshot.stdout)
  job={'block':block,'output':str(OUT/f'block_{block}'),'codec_session':str(session),'gpu_preflight':str(gpu_file),'anchor_bank':str(bankfile),'previous_checkpoint':state['checkpoints'].get(str((block-1)*240),{}).get('checkpoint_file')};jobfile=OUT/f'block_{block}_job.json';save(jobfile,job);state.update(status='running_robust_block_'+str(block),optimization_started=True);persist();worker=start([PY,'-u',str(B/'code/optimize_block.py'),str(jobfile)],OUT/f'block_{block}.log');assert worker.wait()==0,'Optimizer technical stop; no restart';assert codec.wait(timeout=900)==0,'Codec did not complete241 requests';infofile=OUT/f'block_{block}/checkpoint.json';info=load(infofile);assert info['step']==block*240;state['steps_completed']=block*240;state['checkpoints'][str(block*240)]={'checkpoint_file':str(infofile),'checkpoint_sha256':sha(infofile)};persist()
  review,rows=native(f'development_{block}',[(sid,'C'+str(info['step']),Path(info['png'])) for sid in OPT],1);candidate_rows[str(info['step'])]=rows;decision=judge(reference,rows);save(OUT/f'development_{block}/decision.json',decision);state['checkpoints'][str(info['step'])].update(UE_rows=rows,decision=decision);persist();sheets('development_'+str(block),OPT,{sid:[('T0 existing UE r1',reference[sid][0]['png']),('C'+str(info['step'])+' UE',rows[sid]['png'])] for sid in OPT})
  new={'anchor':'C'+str(info['step']),'texture':info['png'],'texture_sha256':info['png_sha256'],'codec_entry':info['codec_entry'],'codec_entry_sha256':info['codec_entry_sha256'],'rows':{sid:{'native':[rows[sid]],'full_proxy':info['full_proxy_rows'][sid]} for sid in OPT}};bank=[*bank,new][-2:]
 assert state['steps_completed']==960 and state['new_UE_frames']==48;selection=choose(reference,candidate_rows);save(OUT/'choice.json',selection);key=selection['selected_step'];png=B/'frozen/selected.png';assert not png.exists()
 if key is None:chosen_source=B/'frozen/initial.png';entry=initial[1]['codec_entry'];selected_rows=None
 else:info=load(state['checkpoints'][str(key)]['checkpoint_file']);chosen_source=Path(info['png']);entry=info['codec_entry'];selected_rows=candidate_rows[str(key)]
 shutil.copyfile(chosen_source,png);chosen={'optimization_steps_completed':960,'selected_step':key,'png':str(png),'png_sha256':sha(png),'initial_png':str(B/'frozen/initial.png'),'initial_png_sha256':CFG['initial_png_sha256'],'initial_codec_entry':initial[1]['codec_entry'],'selected_codec_entry':entry,'choice_sha256':sha(OUT/'choice.json'),'execution_source_freeze_sha256':sha(B/'execution_source_freeze.json'),'independent_images_opened':False,'fallback_to_T0':key is None,'created_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()};save(B/'selected_png_freeze.json',chosen)
 if key is None:finish('no_candidate_accepted_fixed960_complete_no_new_tests');return
 _,confirmed=native('selected_confirmation',[(sid,'selected_confirm',png) for sid in reversed(OPT)],2);pairs={sid:[selected_rows[sid],confirmed[sid]] for sid in OPT};decision=confirmation(reference,pairs);state['confirmation']=decision;save(OUT/'confirmation.json',decision);sheets('selected_confirmation',OPT,{sid:[('T0 existing UE r2',reference[sid][1]['png']),('chosen UE r2',confirmed[sid]['png'])] for sid in OPT})
 if not decision['open_new_test_gate']:finish('development_confirmation_or_substantial_gain_gate_failed_no_new_tests');return
 state.update(status='preparing_new6_after_finalPNG_freeze',new_test_images_read=False);persist();gpu=admit_gpu(OUT/'prepare_new6_GPU.json');env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None);project=template()['project'];cmd=[str(BASE/'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'),project,'/Game/CityStreets/Maps/CityStreets','-ddc=InstalledNoZenLocalFallback','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],'-RenderOffscreen','-nohmd','-corelimit=8','-ExecutePythonScript='+str(B/'code/prepare_new_tests_editor.py'),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout'];run(cmd,OUT/'prepare_new6.log',env);assert not load(B/'new_test_assets.json')['original_assets_saved']
 from PIL import Image
 neutral=OUT/'neutral127.png';Image.new('RGB',(512,512),(127,127,127)).save(neutral);review,_=native('new6_gray',[(sid,'gray',neutral) for sid in FINAL],0);gray={r['sample_id']:{'png':r['png'],'sha256':r['png_sha256']} for r in review['rows']};save(OUT/'new6_gray_manifest.json',{'rows':gray,'not_added_to_original313':True});state.update(status='awaiting_actual_new6_correspondence_review',new_test_images_read=True);persist();sheets('new6_correspondence',FINAL,{sid:[('old reference',next((R/'MovieRenders'/sid).glob('LS_TruckRendering.rgb.'+sid+'.*'))),('new neutral gray',gray[sid]['png'])] for sid in FINAL})
 gate=B/'new_test_correspondence_gate.json'
 while not gate.exists():time.sleep(30)
 validity=load(gate);assert validity['sample_ids']==list(FINAL) and validity['selected_png_freeze_sha256']==sha(B/'selected_png_freeze.json');state['new6_correspondence_gate_sha256']=sha(gate)
 if validity['status']!='passed_all6_actual_correspondence_review':finish('independent_inputs_invalid_no_replacement_no_attack_images');return
 _,firstI=native('new6_I_r1',[(sid,'I_test_r1',B/'frozen/initial.png') for sid in FINAL],1);save(OUT/'new6_resident_levels.json',{'levels':test_levels,'source':'only first actual T0 production draw perview'})
 state['status']='computing_independent_full_proxy_no_test_residual';persist();gpu_file=OUT/'independent_proxy_GPU.json';admit_gpu(gpu_file);jobfile=OUT/'independent_proxy_job.json';save(jobfile,{'output':str(OUT/'independent_proxy'),'gpu_preflight':str(gpu_file),'gray_manifest':str(OUT/'new6_gray_manifest.json'),'levels':str(OUT/'new6_resident_levels.json')});
 try:run([PY,'-u',str(B/'code/independent_proxy.py'),str(jobfile)],OUT/'independent_proxy.log')
 except AssertionError:
  diagnostic=load(OUT/'independent_proxy/status.json')
  if 'geometric IoU below existing contract' not in diagnostic.get('error',''):raise
  sheets('new6_initial_geometry_invalid',FINAL,{sid:[('old reference',next((R/'MovieRenders'/sid).glob('LS_TruckRendering.rgb.'+sid+'.*'))),('new T0 UE',firstI[sid]['png'])] for sid in FINAL});state['independent_geometry_failure_preserved']=str(OUT/'independent_proxy/status.json');finish('independent_input_geometry_invalid_after_initial_no_replacement');return
 _,firstF=native('new6_F_r1',[(sid,'F_test_r1',png) for sid in FINAL],1);_,secondF=native('new6_F_r2',[(sid,'F_test_r2',png) for sid in reversed(FINAL)],2);_,secondI=native('new6_I_r2',[(sid,'I_test_r2',B/'frozen/initial.png') for sid in reversed(FINAL)],2);native_test={sid:{'I':[firstI[sid],secondI[sid]],'F':[firstF[sid],secondF[sid]]} for sid in FINAL};state['new_test_metrics']=native_test;save(OUT/'new6_native_metrics.json',{'targets':native_test})
 for repeat in [1,2]:sheets('new6_pairs_r'+str(repeat),FINAL,{sid:[('T0 UE r'+str(repeat),native_test[sid]['I'][repeat-1]['png']),('selected UE r'+str(repeat),native_test[sid]['F'][repeat-1]['png'])] for sid in FINAL})
 assert state['new_UE_frames']==90;finish('completed_development_confirmation_and_new6_independent_evaluation')
try:main()
except BaseException:
 state.update(status='failed_stopped_no_retry',error=traceback.format_exc());state['actual_completed_native_frames']=sum(len(load(Path(p)/'status.json').get('results',{})) for p in state['native_folders'].values() if (Path(p)/'status.json').exists());persist()
 for p in children:
  if p.poll() is None:
   try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=60)
   except (ProcessLookupError,subprocess.TimeoutExpired):pass
 raise
