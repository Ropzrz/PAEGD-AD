"""One full-source admission, including actual technical inputs; no UE/model call."""
from pathlib import Path
import ast,datetime,hashlib,json,py_compile,sys
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';PRE=R/'experiments/shared_corrector_20261102';BASE=Path('/data/zhurunze/ue-gray-migration')
sys.path[:0]=[str(B/'code'),str(R/'code')]
from native_adapter.relocated_sources import source_sha,resolve,ZIP
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
def write(p,o):
 with Path(p).open('x') as f:f.write(json.dumps(o,indent=2)+'\n')
def main():
 bindings={};archived=[];verified_logical={}
 def bind(p,h=None):
  p=Path(p)
  if str(p) in bindings:
   assert h is None or bindings[str(p)]==h,str(p);return p
  assert p.is_file(),str(p);v=sha(p);assert h is None or v==h,str(p)
  assert source_sha(p)==v,('Plan source resolver disagrees with physical import',str(p))
  bindings[str(p)]=v;return p
 for n in ['gray_capture_source_freeze.json','context_source_freeze.json','cpu_prior_source_freeze.json']:
  p=bind(B/n)
  for f,h in load(p)['bindings'].items():bind(f,h)
 for n in ['final_technical_QA_freeze.json','pool_context_manifest.json','data/pool_QA_manifest.json','docs/PROTOCOL.md','docs/IMPLEMENTATION_AND_CODEC_BUDGET.md','design_freeze.json','final24_pool_freeze.json','evidence/cpu_prior_contract.json','evidence/lowdim_CPU_contract.json','evidence/gray_static_contract.json','evidence/decision_budget_CPU_contract.json','data/native_adapter_derivation.json','data/codec_editor_derivation.json']:
  bind(B/n)
 gate=load(B/'final_technical_QA_freeze.json');design=load(B/'design_freeze.json');assert gate['actual_visual_review_complete'] and gate['final_attack_results_read']==0
 assert gate['valid_ids']==[s for s in design['final_pool_ids'] if s in gate['all_technical_pass_ids']][:16]
 for f,h in gate['source_bindings'].items():bind(f,h)
 # Current imports and private adapter are physical files. Archived logical
 # template dependencies are checked separately using the unchanged resolver.
 for directory in [B/'code',R/'code',R/'experiments/ue_generalization_20261101/code',R/'experiments/survival_anchor_20261030/code']:
  for p in sorted(directory.rglob('*.py')):bind(p);py_compile.compile(str(p),doraise=True)
 import official_metrics
 parent=PRE/'code/shared_official_metrics.py';bind(parent)
 def cls(p):return next(n for n in ast.parse(Path(p).read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Evaluator')
 assert ast.dump(cls(B/'code/official_metrics.py'))==ast.dump(cls(parent))
 for sid in design['optimization_ids']+design['development_ids']:
  c=load(PRE/'input_cache_20261102_023042_UTC/manifest.json')['cameras'][sid]
  bind(c['file'],c['sha256']);bind(c['geometry'],c['geometry_sha256'])
  rs=[r for rows in load(PRE/'data/source_review_and_split.json')['groups'].values() for r in rows if r['sample_id']==sid];assert len({r['resident_level'] for r in rs})==1
  for r in rs:
   for v in r['inputs'].values():bind(v['path'],v['sha256'])
   p=bind(r['plan']);plan=load(p)
   for f,h in plan['bound_dependencies'].items():
    if f in verified_logical:assert verified_logical[f]==h;continue
    assert source_sha(f)==h,f
    verified_logical[f]=h
    q=resolve(f)
    if q.is_file() and sha(q)==h:bind(q,h)
    else:archived.append({'logical_path':f,'sha256':h,'archive':str(ZIP)})
   for job in plan['jobs']:
    if job['sample_id']==sid:
     manifest=Path(job['manifest']);manifest=manifest if manifest.is_absolute() else (BASE/'probe_inputs'/manifest).resolve();bind(manifest,job['manifest_sha256'])
   for f,h in plan.get('protected_asset_sha256',{}).items():bind(f,h)
 old=load(PRE/'selected_texture_freeze.json');bind(PRE/'selected_texture_freeze.json');bind(PRE/'selected_corrector_freeze.json')
 for k in ['initial_codec_entry','original_bf_codec_entry']:
  p=bind(old[k]);entry=load(p);bind(entry['png'],entry['png_sha256']);bind(entry['response'],entry['response_sha256'])
  assert len(entry['mips'])==10
  for m in entry['mips']:bind(m['file'],m['sha256'])
 for k in ['initial_texture','original_bf']:bind(design[k]['png'],design[k]['png_sha256'])
 bind(design['frozen_PRN']['path'],design['frozen_PRN']['sha256']);bind(R/'yolov8x.pt')
 for n in ['completion_status.json','selected_corrector_freeze.json','selected_texture_freeze.json','evidence/mandatory_stop_execution_review_v2.json']:
  bind(PRE/n)
 completed=load(PRE/'completion_status.json')
 for f,h in completed['verified_completion_evidence'].items():bind(R/f,h)
 # Bind actual installed plugin and project configuration used for the68 codec
 # requests, not every engine/runtime binary.
 project=BASE/'codec_bridge/20261028_160425_UTC';bind(project/'CodecProbe.uproject')
 for directory in [project/'Plugins',project/'Config']:
  for p in sorted(directory.rglob('*')):
   if p.is_file() and (p.suffix in ['.cpp','.h','.cs','.uplugin','.ini'] or p.name=='libUnrealEditor-CodecProbe.so'):bind(p)
 bind(BASE/'select_ue_guarded_gpu.py');bind(R/'archive/cleanup_20261030/plan.json');bind(ZIP)
 cpu=load(B/'evidence/cpu_prior_contract.json');assert cpu['status'].startswith('passed_CPU_actual_coded_I')
 decisions=load(B/'evidence/decision_budget_CPU_contract.json');assert decisions['status'].startswith('passed_') and not decisions['actual_stage_ledger_modified']
 proof={'status':'frozen_full_execution_before64_updates_and_new_development_detections','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'bindings':bindings,'archived_logical_dependencies_verified':archived,'GPU_contract_required_in_same_process':True,'Evaluator_AST_identical_to_parent':True,'normal_native_cap':448,'absolute_raw_PNG_cap':480,'technical_recovery_cap':32,'logical_codec_requests':68,'actual_visual_QA_pass_count':len(gate['all_technical_pass_ids']),'final_valid_ids':gate['valid_ids'],'new_UE_model_detector_or_update_calls':0}
 write(B/'execution_source_freeze.json',proof)
 from native_plan_execution import prepare
 smoke=B/'evidence/execution_static_plans';smoke.mkdir(exist_ok=False)
 # Real plan construction and source validation, without driver launch/budget.
 cases=[('development_baseline',s,'I',{}) for s in design['development_ids']]
 for s in design['optimization_ids']:
  step=next(r['step'] for r in design['schedule'] if s in r['optimization_ids']);cases.append(('optimization',s,'Q%04dP'%step,{'step':step,'sign':1}))
 for group,sid,cond,extra in cases:
  request={'group':group,'sample_id':sid,'condition':cond,'repeat':1,'png':design['initial_texture']['png'],'png_sha256':design['initial_texture']['png_sha256'],'physical_gpu':0,**extra};folder=smoke/(group+'_'+sid);prepare(folder,request)
  p=load(folder/'plan.json');assert p['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10' and p['temporarily_excluded_gpus']==[1,2,3]
 assert not (B/'selected_texture_freeze.json').exists()
 write(B/'execution_admission.json',{'status':'admitted_fixed64_subject_to_same_process_GPU_numerical_contract','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_freeze_sha256':sha(B/'execution_source_freeze.json'),'CPU_prior_contract_passed':True,'GPU_contract_in_same_process_required':True,'static_native_plans_passed':True,'no_additional_training':True,'new_native_or_detector_calls':0,'texture_updates':0})
 print(json.dumps({'status':'admitted_pending_runtime_GPU_contract','bindings':len(bindings),'proof_sha256':sha(B/'execution_source_freeze.json'),'final_ids':gate['valid_ids']}))
if __name__=='__main__':main()
