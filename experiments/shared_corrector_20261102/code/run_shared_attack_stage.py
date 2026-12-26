"""One fixed2560/160-native stage, explicit manual-QA gates, no automatic retries."""
from pathlib import Path
import datetime,hashlib,json,os,signal,subprocess,sys,time,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';BASE=Path('/data/zhurunze/ue-gray-migration');OLD=R/'experiments/ue_generalization_20261101';PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
sys.path.append(str(OLD/'code'))
from decisions import choose,confirmation
from shared_native_capture import prepare,inspect
from shared_official_metrics import Evaluator
from shared_qa import panels,test_geometry_panels

def main():
 OUT=Path(sys.argv[1]);OUT.mkdir(exist_ok=False);design=load(B/'attack_design_freeze.json');budget=load(B/'render_budget_freeze.json');proof=load(B/'attack_source_freeze.json');preflight=load(B/'shared_gradient_preflight_review.json');assert proof['shared_gradient_preflight_passed'] and preflight['texture_updates']==0
 assert not (B/'selected_texture_freeze.json').exists();children=[];qa=[];state={'status':'starting_single_shared_attack_stage','pid':os.getpid(),'output':str(OUT),'steps_completed':0,'new_UE_frames':0,'new_UE_budget':160,'scheduled_native_frames':0,'reused_baselines':24,'checkpoints':{},'native_folders':{},'test_inputs_opened':False,'PRN_updates':0,'corrector_updates':0}
 def persist():save(OUT/'status.json',state);save(B/'stage_status.json',state)
 def verify():
  for p,h in proof['bindings'].items():assert sha(p)==h,p
 def start(cmd,log,env=None):
  with Path(log).open('x') as stream:p=subprocess.Popen(cmd,cwd=B,env=env or os.environ.copy(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  children.append(p);state.update(child_pid=p.pid,child_command=cmd);persist();return p
 def run(cmd,log,env=None):
  p=start(cmd,log,env);assert p.wait()==0,('Technical stop, no automatic retry',cmd,str(log))
 def admit(name):
  path=OUT/(name+'_GPU.json')
  while True:
   state['status']='waiting_for_idle_GPU_'+name;persist();r=subprocess.run(['python3',str(BASE/'select_ue_guarded_gpu.py'),'--min-free-mib','20000','--stable-seconds','20','--exclude-gpus','','--output',str(path)],capture_output=True,text=True)
   if r.returncode==0:break
   assert path.exists() and load(path).get('status')=='no_idle_candidate',r.stdout+r.stderr
   time.sleep(30)
  g=load(path);flat=path.with_name(path.stem+'_python.json');save(flat,{'physical_index':g['chosen']['physical_index'],'uuid':g['chosen']['uuid'],'source_preflight_sha256':sha(path)});return g,flat
 evaluator=Evaluator();textures={'BF':budget['original_bf']['png'],'I':budget['initial_texture']['png']};registry={sid:{'BF':[],'I':[]} for sid in budget['development_ids']}
 def sheet(name,ids,pairs):
  folder=OUT/'qa'/name;folder.parent.mkdir(exist_ok=True);qa.extend(panels(folder,ids,pairs));save(OUT/'qa_manifest.json',{'panels':qa,'actual_visual_review_complete':False});return folder
 def native(name,scheduled):
  verify();folder=prepare(OUT/name,scheduled,textures,state['scheduled_native_frames']);state['scheduled_native_frames']+=len(scheduled);state['native_folders'][name]=str(folder);state['status']='rendering_'+name;persist()
  run([PY,'-u',str(OLD/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)],folder/'supervisor.log');review=inspect(folder);result=[]
  for row,item in zip(review['rows'],scheduled):
   if item['condition']=='neutral_gray':result.append({**row,'repeat':item['repeat']})
   else:result.append({**row,**evaluator.measure(row['png'],row['sample_id']),'repeat':item['repeat']})
  state['new_UE_frames']+=len(result);assert state['new_UE_frames']<=160;save(folder/'formal_rows.json',result);persist();return result,folder
 def wait_gate(file,status,expected):
  state['status']=status;persist()
  while not Path(file).exists():time.sleep(3)
  value=load(file)
  for key,wanted in expected.items():assert value.get(key)==wanted,(str(file),key)
  return value
 def editor(script,name,project):
  verify();gpu,_=admit(name);env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None)
  cmd=[str(BASE/'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'),project,'/Game/CityStreets/Maps/CityStreets','-ddc=InstalledNoZenLocalFallback','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],'-RenderOffscreen','-nohmd','-corelimit=8','-ExecutePythonScript='+str(script),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout']
  state['status']=name;persist();run(cmd,OUT/(name+'.log'),env)
 def proxy(name,ids,entries,test_context=None):
  _,gpu=admit(name);job=OUT/(name+'_job.json');save(job,{'output':str(OUT/name),'ids':ids,'entries':entries,'gpu_preflight':str(gpu),'test_context_manifest':test_context});run([PY,'-u',str(B/'code/shared_complete_proxy.py'),str(job)],OUT/(name+'.log'));return load(OUT/name/'metrics.json')
 try:
  persist();verify()
  for old in budget['reused_baselines']:
   assert sha(old['native_png'])==old['native_png_sha256'];registry[old['sample_id']][old['condition']].append({**evaluator.measure(old['native_png'],old['sample_id']),'repeat':old['repeat'],'texture_sha256':old['texture_sha256'],'source':'reused_bound_native'})
  initial_schedule=[r for r in budget['new_native_schedule'] if r['group']=='development_baseline'];new,_=native('development_missing_baselines',initial_schedule)
  for row in new:registry[row['sample_id']][row['condition']].append(row)
  for sid in registry:
   for c in ['BF','I']:registry[sid][c].sort(key=lambda r:r['repeat']);assert [r['repeat'] for r in registry[sid][c]]==[1,2]
  save(OUT/'development_baselines.json',registry)
  for baseline in ['BF','I']:
   sheet('development_'+baseline+'_repeat',budget['development_ids'],{sid:[(baseline+' r1',registry[sid][baseline][0]['png']),(baseline+' r2',registry[sid][baseline][1]['png'])] for sid in registry})
  wait_gate(B/'baseline_native_actual_QA.json','awaiting_actual_baseline_native_QA',{'actual_visual_review_complete':True,'baseline_registry_sha256':sha(OUT/'development_baselines.json')})
  reference={sid:registry[sid]['I'] for sid in registry};candidates={};old=load(OLD/'selected_png_freeze.json');initial_entry=old['selected_codec_entry'];bf_entry=old['original_bf_codec_entry']
  proxy('training_and_development_initial_proxy',design['training_ids']+budget['development_ids'],{'BF':bf_entry,'I':initial_entry})
  for block in [1,2,3,4]:
   verify();session=OUT/('codec_%d'%block);codecjob=OUT/('codec_%d_job.json'%block);save(codecjob,{'session':str(session),'attack_source_freeze':str(B/'attack_source_freeze.json')});codec=start([PY,'-u',str(B/'code/shared_codec_service.py'),str(codecjob)],OUT/('codec_%d.log'%block));began=time.monotonic()
   while not (session/'ready.json').exists():
    assert codec.poll() is None,('Codec service terminated',str(session))
    current=load(session/'status.json') if (session/'status.json').exists() else {}
    if current.get('status')=='waiting_for_idle_GPU_before_actual_codec_launch':began=time.monotonic()
    assert time.monotonic()-began<1800,'Actual engine readiness timeout';time.sleep(2)
   job=OUT/('block_%d_job.json'%block);save(job,{'block':block,'output':str(OUT/('block_%d'%block)),'codec_session':str(session),'gpu_preflight':str(session/'python_gpu_preflight.json'),'attack_source_freeze':str(B/'attack_source_freeze.json'),'selected_corrector':str(B/'selected_corrector_freeze.json'),'candidate_sets':preflight['candidate_sets'],'previous_checkpoint':state['checkpoints'].get(str((block-1)*640),{}).get('checkpoint_file')})
   state['status']='running_shared_attack_block_%d'%block;persist();run([PY,'-u',str(B/'code/optimize_shared_block.py'),str(job)],OUT/('block_%d.log'%block));assert codec.wait(timeout=900)==0
   cpfile=OUT/('block_%d/checkpoint.json'%block);cp=load(cpfile);step=block*640;assert cp['step']==step;textures['C%d'%step]=cp['png'];state['checkpoints'][str(step)]={**cp,'checkpoint_file':str(cpfile),'checkpoint_sha256':sha(cpfile)};state['steps_completed']=step
   scheduled=[r for r in budget['new_native_schedule'] if r['group']=='development_checkpoint' and r['step']==step];rows,_=native('development_C%d'%step,scheduled);candidates[str(step)]={r['sample_id']:r for r in rows}
   sheet('development_C%d'%step,budget['development_ids'],{sid:[('I r1',reference[sid][0]['png']),('C%d'%step,candidates[str(step)][sid]['png'])] for sid in reference});persist()
  choice=choose(reference,candidates);save(OUT/'choice.json',choice);chosen=state['checkpoints'][str(choice['selected_step'])];textures['selected']=textures['F']=chosen['png']
  selected={'optimization_steps_completed':2560,'selected_step':choice['selected_step'],'png':chosen['png'],'png_sha256':chosen['png_sha256'],'selected_codec_entry':chosen['codec_entry'],'initial_codec_entry':initial_entry,'original_bf_codec_entry':bf_entry,'choice_sha256':sha(OUT/'choice.json'),'corrector_selection':str(B/'selected_corrector_freeze.json'),'corrector_selection_sha256':sha(B/'selected_corrector_freeze.json'),'method_and_corrector_frozen':True,'attack_source_freeze_sha256':sha(B/'attack_source_freeze.json'),'new_test_inputs_opened':False,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};save(B/'selected_texture_freeze.json',selected)
  rows,_=native('development_unique_confirmation',[r for r in budget['new_native_schedule'] if r['group']=='development_unique_confirmation']);second={r['sample_id']:r for r in rows};confirm=confirmation(reference,{sid:[candidates[str(choice['selected_step'])][sid],second[sid]] for sid in reference});save(OUT/'development_confirmation.json',confirm)
  row=next(r for group in load(B/'data/source_review_and_split.json')['groups'].values() for r in group if r['sample_id']==budget['development_ids'][0]);project=load(row['plan'])['project']
  editor(B/'code/prepare_shared_test_assets_editor.py','prepare_test16_assets',project);editor(B/'code/read_shared_test_assets_editor.py','readback_test16_assets',project)
  from PIL import Image
  neutral=OUT/'neutral127.png';Image.new('RGB',(512,512),(127,127,127)).save(neutral);textures['neutral_gray']=str(neutral)
  gray,grayfolder=native('test16_gray',[r for r in budget['new_native_schedule'] if r['group']=='test_gray']);save(OUT/'test_gray_rows.json',gray);state['test_inputs_opened']=True
  _,gpu=admit('test16_geometry_context');ctxjob=OUT/'test16_context_job.json';save(ctxjob,{'gray_contract_review':str(grayfolder/'shared_contract_review.json'),'gpu_preflight':str(gpu),'output':str(OUT/'test16_context')});run([PY,'-u',str(B/'code/prepare_shared_test_context.py'),str(ctxjob)],OUT/'test16_context.log')
  grey={r['sample_id']:r for r in gray};context=load(B/'test_context_manifest.json');ids=budget['test_ids'];sheet('test16_reference_gray',ids,{sid:[('original reference',context['rows'][sid]['inputs']['reference']['path']),('new actual neutral gray',grey[sid]['png'])] for sid in ids})
  qa.extend(test_geometry_panels(OUT/'qa/test16_geometry_depth',B/'test_context_manifest.json',ids));save(OUT/'qa_manifest.json',{'panels':qa,'actual_visual_review_complete':False})
  wait_gate(B/'test_correspondence_gate.json','awaiting_actual_new16_correspondence_QA',{'all16_valid':True,'actual_visual_review_complete':True,'ids':ids,'gray_rows_sha256':sha(OUT/'test_gray_rows.json'),'test_context_manifest_sha256':sha(B/'test_context_manifest.json'),'camera_asset_readback_sha256':sha(B/'data/test_camera_asset_readback.json')})
  proxy('test16_complete_proxy',ids,{'BF':bf_entry,'I':initial_entry,'F':chosen['codec_entry']},str(B/'test_context_manifest.json'))
  testrows={}
  for condition,repeat in [('BF',1),('I',1),('F',1),('F',2),('BF',2),('I',2)]:
   scheduled=[r for r in budget['new_native_schedule'] if r['group']=='test_texture' and r['condition']==condition and r['repeat']==repeat];rows,_=native('test16_%s_r%d'%(condition,repeat),scheduled);testrows[condition+'_r'+str(repeat)]={r['sample_id']:r for r in rows}
   for base in ['BF','I']:
    bk=base+'_r'+str(repeat);fk='F_r'+str(repeat);name='test16_'+base+'_F_r'+str(repeat)
    if bk in testrows and fk in testrows and not (OUT/'qa'/name).exists():sheet(name,ids,{sid:[(bk,testrows[bk][sid]['png']),(fk,testrows[fk][sid]['png'])] for sid in ids})
   save(OUT/'test16_native_metrics.json',testrows)
  assert state['steps_completed']==2560 and state['new_UE_frames']==state['scheduled_native_frames']==160
  state.update(status='completed_shared2560_and160_pending_actual_QA_and_final_result_audit',further_optimization_allowed=False,further_native_frames_allowed=False,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());persist()
 except BaseException:
  state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist()
  for p in reversed(children):
   if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
  raise
if __name__=='__main__':main()
