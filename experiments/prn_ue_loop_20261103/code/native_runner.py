"""One stage's serialized native calls; reuse receipts, never outcome-driven retry."""
from pathlib import Path
import hashlib,json,math,subprocess
from native_plan_execution import prepare,inspect
from native_budget import Budget,key
B=Path('/data/zhurunze/TACO_Reproduction/experiments/prn_ue_loop_20261103');PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python'
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
class NativeRunner:
 def __init__(self,output,evaluator,on_child,physical_gpu):
  self.output=Path(output);self.evaluator=evaluator;self.on_child=on_child;self.gpu=physical_gpu;self.budget=Budget()
 def measure_receipt(self,receipt):
  folder=Path(receipt['folder']);request=receipt['request'];assert receipt['status']=='captured_contract_valid_pending_actual_QA'
  cached=folder/'formal_rows.json'
  if cached.exists():row=load(cached)[0]
  else:
   contract=load(folder/'stage_contract_review.json')['rows'][0]
   row={**contract,**self.evaluator.measure(contract['png'],contract['sample_id']),'repeat':request['repeat']}
   assert all(math.isfinite(row[k]) for k in ['loss','max_vehicle_candidate','max_all_candidate'])
   with cached.open('x') as f:f.write(json.dumps([row],indent=2)+'\n')
  assert row['sample_id']==request['sample_id'] and row['texture_sha256']==request['png_sha256'] and sha(row['png'])==row['png_sha256']
  if request['group']=='final_texture':
   expected=load(B/'pool_context_manifest.json')['rows'][request['sample_id']]['resident_level']
  else:
   source=load(B.parent/'shared_corrector_20261102/data/source_review_and_split.json')
   levels={r['resident_level'] for rows in source['groups'].values() for r in rows if r['sample_id']==request['sample_id']};assert len(levels)==1;expected=levels.pop()
  assert row['resident_level']==expected,'Native residency differs from actual gray/PRN contract; substantive stop, no score retry'
  return row
 def capture(self,request,required=True):
  request={**request,'physical_gpu':self.gpu}
  while True:
   records=self.budget.read()['records'];previous=[r for r in records if key(r['request'])==key(request)]
   if previous:
    assert all(r['request']['png_sha256']==request['png_sha256'] for r in previous),'Same logical target changed PNG'
    latest=previous[-1]
    if latest['status']=='captured_contract_valid_pending_actual_QA':return self.measure_receipt(latest)
    if latest['status']=='captured_pending_contract':
     inspect(latest['folder']);self.budget.mark_contract(latest['index'],Path(latest['folder'])/'stage_contract_review.json');continue
    if latest['status']!='capture_incomplete_no_detection_outcome':raise RuntimeError('Unresolved prior native handle: inspect it; never restart from observation timeout: '+latest['folder'])
    if not latest['actual_Vulkan_OOM']:raise RuntimeError('Substantive native error, not a score/noise retry: '+latest['folder'])
    if latest['recovery'] or self.budget.summary()['technical_recoveries']>=32:
     if required:raise RuntimeError('Required UE query unavailable after frozen recovery allowance; coefficient update forbidden: '+latest['folder'])
     return None
    recovery=1
   else:recovery=0
   index=len(records);folder=self.output/('native_%03d_%s_%s_r%d_a%d'%(index,request['sample_id'],request['condition'],request['repeat'],recovery))
   prepare(folder,request);idx=self.budget.reserve(folder,request,recovery);assert idx==index
   cmd=[PY,'-u',str(B/'code/native_adapter/run_draw_capture.py'),'--plan-dir',str(folder)]
   with (folder/'supervisor.log').open('x') as stream:p=subprocess.Popen(cmd,cwd=B,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
   self.on_child(p.pid,cmd,folder);rc=p.wait();receipt=self.budget.finish(index,rc)
   if rc==0:
    inspect(folder);self.budget.mark_contract(index,folder/'stage_contract_review.json')
   elif not receipt['actual_Vulkan_OOM']:raise RuntimeError('Source/config/unknown native failure: '+str(folder))
