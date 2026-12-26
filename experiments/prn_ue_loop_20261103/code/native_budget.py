"""Append-only logical requests, actual starts/images and bounded recoveries."""
from pathlib import Path
import datetime,hashlib,json
B=Path('/data/zhurunze/TACO_Reproduction/experiments/prn_ue_loop_20261103')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def key(r):return (r['group'],r['sample_id'],r['condition'],r['repeat'])
class Budget:
 def __init__(self):
  self.path=B/'data/native_budget_ledger.json'
  if not self.path.exists():save(self.path,{'status':'finite_native_cost_not_goal_completion','normal_logical_cap':448,'successful_image_cap':480,'recovery_attempt_cap':32,'records':[]})
 def read(self):return load(self.path)
 def reserve(self,folder,request,recovery):
  d=self.read();rows=d['records'];prior=[r for r in rows if key(r['request'])==key(request)]
  assert recovery in [0,1]
  if recovery==0:assert not prior and sum(r['recovery']==0 for r in rows)<448
  else:
   assert len(prior)==1 and prior[0]['recovery']==0 and prior[0]['recovery_eligible'] and prior[0]['request']['png_sha256']==request['png_sha256']
   assert sum(r['recovery']==1 for r in rows)<32
  assert sum(len(r.get('raw_pngs',[])) for r in rows)<480 and len(rows)<480
  index=len(rows);rows.append({'index':index,'request':request,'folder':str(folder),'recovery':recovery,'reserved_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'prepared_waiting_or_running_not_an_engine_start_claim','plan_sha256':sha(Path(folder)/'plan.json')});save(self.path,d);return index
 def finish(self,index,returncode):
  d=self.read();r=d['records'][index];p=Path(r['folder']);s=load(p/'status.json') if (p/'status.json').exists() else {};label=r['request']['sample_id']+'_'+r['request']['condition']+'_r'+str(r['request']['repeat']);engine=p/(label+'_engine.log');text=engine.read_text(errors='replace').lower() if engine.exists() else ''
  files=list((p/'images').rglob('*.png')) if (p/'images').exists() else []
  oom='out of memory on vulkan' in text or 'vk_error_out_of_device_memory' in text
  r.update(status='captured_pending_contract' if returncode==0 else 'capture_incomplete_no_detection_outcome',returncode=returncode,native_status=s.get('status'),UE_exit_code=s.get('exit_code'),actual_engine_start_evidence=engine.exists() and (p/(label+'_launch.json')).exists(),actual_Vulkan_OOM=oom,recovery_eligible=bool(returncode!=0 and oom and r['recovery']==0),raw_pngs=[{'png':str(f),'sha256':sha(f)} for f in files],finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
  assert sum(len(x.get('raw_pngs',[])) for x in d['records'])<=480
  save(self.path,d);return r
 def mark_contract(self,index,contract_path):
  d=self.read();r=d['records'][index];assert r['status']=='captured_pending_contract';r.update(status='captured_contract_valid_pending_actual_QA',contract=str(contract_path),contract_sha256=sha(contract_path));save(self.path,d)
 def summary(self):
  rows=self.read()['records'];return {'prepared_driver_requests':len(rows),'normal_logical_requests':sum(r['recovery']==0 for r in rows),'technical_recoveries':sum(r['recovery']==1 for r in rows),'actual_engine_starts':sum(r.get('actual_engine_start_evidence',False) for r in rows),'actual_native_PNGs_produced':sum(len(r.get('raw_pngs',[])) for r in rows),'contract_valid_native':sum(r['status']=='captured_contract_valid_pending_actual_QA' for r in rows),'capture_incomplete_attempts':sum(r['status']=='capture_incomplete_no_detection_outcome' for r in rows)}
