"""Independent synthetic cross-domain/missing/recovery/budget contracts, no models."""
from pathlib import Path
import datetime,hashlib,json,tempfile
from paired_metrics import summarize,engineering_target
import native_budget as nb
B=Path('/data/zhurunze/TACO_Reproduction/experiments/prn_ue_loop_20261103')
def row(v):return {'matched':{'vehicle':float(v)},'region':{'count':int(v)},'max_all_candidate':.8 if v else .1}
def denied(call):
 try:call()
 except AssertionError:return
 raise AssertionError('Expected frozen bound to reject request')
def main():
 ids=['both','initial_miss','proxy_only','UE_only','missing_final','missing_initial','unstable_initial']
 pb={s:row(1) for s in ids};pf={s:row(0) for s in ids};pb['initial_miss']=row(0);pf['UE_only']=row(1)
 ub={s:[row(1),row(1)] for s in ids};uf={s:[row(0),row(0)] for s in ids};ub['initial_miss']=[row(0),row(0)];uf['proxy_only']=[row(0),row(1)];uf['missing_final']=[row(0),None];ub['missing_initial']=[None,row(1)];ub['unstable_initial']=[row(1),row(0)]
 s=summarize(ids,pb,pf,ub,uf)
 for kind in ['vehicle','region']:
  r=s[kind];assert r['corresponding_dual_domain_eligible']==['both','proxy_only','UE_only'] and r['corresponding_dual_domain_success']==['both'] and r['corresponding_dual_domain_rate']==1/3
  assert r['UE_confirmed_success']==['both','UE_only'] and r['UE_incomplete_known_eligible']==['missing_final'] and r['UE_initial_observations_missing']==['missing_initial'] and r['UE_initial_unstable']==['unstable_initial']
 assert engineering_target(s)['both_passed'] is False
 z=summarize(['initial_miss'],{'initial_miss':row(0)},{'initial_miss':row(0)},{'initial_miss':[row(0),row(0)]},{'initial_miss':[row(0),row(0)]});assert engineering_target(z)['both_passed'] is None
 actual_root=nb.B
 with tempfile.TemporaryDirectory(prefix='taco_finite_budget_contract_') as temp:
  nb.B=Path(temp);(nb.B/'data').mkdir();budget=nb.Budget()
  def request(s):return {'group':'synthetic_fixture_only','sample_id':s,'condition':'Q','repeat':1,'png_sha256':'constant_identical_texture'}
  def folder(name):
   p=nb.B/name;p.mkdir();(p/'plan.json').write_text('{}');return p
  p=folder('normal0');index=budget.reserve(p,request('0000'),0)
  denied(lambda:budget.reserve(folder('duplicate'),request('0000'),0))
  label='0000_Q_r1';(p/'status.json').write_text(json.dumps({'status':'failed_stopped_no_retry','exit_code':-11,'gpu_error':False}));(p/(label+'_engine.log')).write_text('Out of memory on Vulkan');(p/(label+'_launch.json')).write_text('{}')
  r=budget.finish(index,1);assert r['recovery_eligible'] and r['actual_Vulkan_OOM'] and r['actual_engine_start_evidence']
  q=folder('recovery0');ri=budget.reserve(q,request('0000'),1);(q/'status.json').write_text(json.dumps({'status':'failed_stopped_no_retry','exit_code':-11}));(q/(label+'_engine.log')).write_text('Out of memory on Vulkan');budget.finish(ri,1)
  denied(lambda:budget.reserve(folder('second_recovery'),request('0000'),1))
  # Fixed synthetic ledger states exercise global bounds without any UE starts.
  d=budget.read();d['records']=[{'index':i,'request':request(str(i)),'folder':'synthetic','recovery':0,'status':'capture_incomplete_no_detection_outcome','recovery_eligible':True} for i in range(33)]
  d['records'] += [{'index':33+i,'request':request(str(i)),'folder':'synthetic','recovery':1,'status':'capture_incomplete_no_detection_outcome','recovery_eligible':False} for i in range(32)];nb.save(budget.path,d)
  denied(lambda:budget.reserve(folder('global_recovery33'),request('32'),1))
  d['records']=[{'index':i,'request':request(str(i)),'folder':'synthetic','recovery':0,'status':'synthetic'} for i in range(448)];nb.save(budget.path,d)
  denied(lambda:budget.reserve(folder('normal449'),request('extra'),0))
  d['records']=[{'index':0,'request':request('old'),'folder':'synthetic','recovery':0,'status':'synthetic','raw_pngs':[{}]*480}];nb.save(budget.path,d)
  denied(lambda:budget.reserve(folder('PNG481'),request('new'),0))
 nb.B=actual_root
 result={'status':'passed_synthetic_dual_domain_missing_and_finite_budget_contracts','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'joint_rate_not_either_domain_rate':True,'missing_or_initial_miss_not_filled_zero':True,'zero_denominator_not_pass':True,'same_logical_normal_request_cannot_repeat':True,'legacy_false_OOM_flag_does_not_hide_engine_log':True,'recovery_per_target_once_and_global32':True,'normal448_and_all_rawPNG480_bounds':True,'experiment_native_model_detector_calls':0,'actual_stage_ledger_modified':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 with (B/'evidence/decision_budget_CPU_contract.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
