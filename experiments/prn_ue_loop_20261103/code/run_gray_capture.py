"""Detached24 gray requests, one bounded OOM recovery each, no detector calls."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,subprocess,sys,traceback
from native_plan import prepare,inspect
from native_budget import Budget,save
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python'
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 out=Path(sys.argv[1]);out.mkdir(exist_ok=False);proof=load(B/'gray_capture_source_freeze.json');ids=load(B/'final24_pool_freeze.json')['ids'];budget=Budget();rows=[];missing=[]
 state={'status':'starting_frozen_pool24_gray_capture','pid':os.getpid(),'output':str(out),'texture_updates':0,'new_native_images':0,'gray_successes':0,'gray_missing':missing,'PRN_or_corrector_training_updates':0}
 def persist():state['native_cost']=budget.summary();save(out/'status.json',state);save(B/'stage_status.json',state)
 def verify():
  for p,h in proof['bindings'].items():assert sha(p)==h,p
 try:
  lock=(B/'data/phase_controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);persist();verify()
  admission=load(B/'gray_admission.json');assert admission['source_freeze_sha256']==sha(B/'gray_capture_source_freeze.json') and admission['static_contract_passed']
  for pos,sid in enumerate(ids):
   request={'group':'pool_gray','sample_id':sid,'condition':'neutral_gray','repeat':1,'png':str(B/'frozen/neutral127.png'),'png_sha256':sha(B/'frozen/neutral127.png')}
   for recovery in [0,1]:
    verify();folder=out/('gray_%02d_%s_attempt%d'%(pos,sid,recovery));prepare(folder,request);index=budget.reserve(folder,request,recovery)
    cmd=[PY,'-u',str(B/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)]
    with (folder/'supervisor.log').open('x') as stream:
     p=subprocess.Popen(cmd,cwd=B,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
     state.update(status='capturing_pool_gray_'+sid,child_pid=p.pid,child_command=cmd,current_native_folder=str(folder),current_technical_recovery=recovery);persist();rc=p.wait()
    receipt=budget.finish(index,rc);state['new_native_images']=budget.summary()['actual_native_PNGs_produced']
    if rc==0:
     review=inspect(folder);row=review['rows'][0];budget.mark_contract(index,folder/'stage_contract_review.json');rows.append({**row,'native_folder':str(folder),'budget_ledger_index':index});state['gray_successes']=len(rows);break
    if not receipt['actual_Vulkan_OOM']:
     raise RuntimeError('Non-OOM native failure: substantive source/config/unknown failure needs diagnosis; no automatic infrastructure change: '+str(folder))
    if recovery==0 and budget.summary()['technical_recoveries']<32:continue
    missing.append({'sample_id':sid,'reason':'bounded_technical_capture_missing_not_attack_outcome','last_folder':str(folder)});break
   save(out/'gray_rows.json',{'rows':rows,'capture_incomplete':missing,'new_detector_or_PRN_calls':0});persist()
  verify();state.update(status='completed_fixed_pool24_gray_attempts_pending_geometry_and_actual_visual_QA',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_implementation_admission_complete=False);persist()
 except BaseException:
  state.update(status='failed_gray_capture_substantive_stop',error=traceback.format_exc());persist();raise
if __name__=='__main__':main()
