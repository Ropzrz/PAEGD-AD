"""Fixed-scope native requests around a private, profile-identical UE adapter."""
from pathlib import Path
import copy,datetime,hashlib,json,sys
from native_adapter.relocated_sources import source_sha
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';BASE=Path('/data/zhurunze/ue-gray-migration');PRE=R/'experiments/shared_corrector_20261102';OLD=R/'experiments/ue_generalization_20261101'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def prepare(folder,request):
 design=load(B/'design_freeze.json');pool=load(B/'final24_pool_freeze.json');sid=request['sample_id'];condition=request['condition'];group=request['group'];repeat=request['repeat']
 assert repeat in [1,2] and condition.replace('_','').isalnum()
 png=Path(request['png']);assert sha(png)==request['png_sha256']
 if group=='pool_gray':
  assert sid in pool['ids'] and condition=='neutral_gray' and repeat==1
  assert png==B/'frozen/neutral127.png';proof_file=B/'gray_capture_source_freeze.json'
 elif group=='optimization':
  step=request['step'];assert 1<=step<=64 and repeat==1 and request['sign'] in [-1,1]
  assert sid in design['schedule'][step-1]['optimization_ids']
  assert condition==('Q%04d%s'%(step,'P' if request['sign']==1 else 'M'))
  proof_file=B/'execution_source_freeze.json'
 elif group=='development_baseline':
  assert sid in design['development_ids'] and condition in ['BF','I']
  initial=design['original_bf'] if condition=='BF' else design['initial_texture'];assert request['png_sha256']==initial['png_sha256'];proof_file=B/'execution_source_freeze.json'
 elif group=='development_checkpoint':
  assert sid in design['development_ids'] and request['step'] in design['checkpoints'] and repeat==1 and condition=='C%04d'%request['step'];proof_file=B/'execution_source_freeze.json'
 elif group in ['development_confirmation','final_texture']:
  selected=load(B/'selected_texture_freeze.json');assert selected['updates_completed']==64 and selected['method_frozen']
  if group=='development_confirmation':assert sid in design['development_ids'] and condition=='F' and repeat==2
  else:
   gate=load(B/'final_technical_QA_freeze.json');assert gate['actual_visual_review_complete'] and gate['final_attack_results_read']==0
   assert sid in gate['valid_ids'] and condition in ['BF','I','F']
  expected=selected['png_sha256'] if condition=='F' else (design['original_bf'] if condition=='BF' else design['initial_texture'])['png_sha256']
  assert request['png_sha256']==expected;proof_file=B/'execution_source_freeze.json'
 else:raise ValueError('Unknown frozen request role: '+str(group))
 proof=load(proof_file)
 for p,h in proof['bindings'].items():assert sha(p)==h,p
 source=load(PRE/'data/source_review_and_split.json');flat=[r for rows in source['groups'].values() for r in rows];base=next(r for r in flat if r['sample_id']==design['development_ids'][0]);template=load(base['plan'])
 folder=Path(folder);folder.mkdir(exist_ok=False);bound=copy.deepcopy(template['bound_dependencies']);protected=copy.deepcopy(template.get('protected_asset_sha256',{}));job=copy.deepcopy(template['jobs'][0])
 if sid in pool['ids']:
  assets=load(B/'prepared_assets_pool24.json');readback=load(B/'data/pool24_camera_asset_readback.json');assert assets['pool_freeze_sha256']==sha(B/'final24_pool_freeze.json') and readback['assets_manifest_sha256']==sha(B/'prepared_assets_pool24.json')
  assert sid in {r['sample_id'] for r in assets['views']} and sid in {r['sample_id'] for r in readback['rows']}
  namespace=assets['namespace'];src=BASE/'collection_inputs/queue_2632.utxt';changes=[]
  def replace(x,path=''):
   if isinstance(x,dict):return {k:replace(v,path+'/'+k) for k,v in x.items()}
   if isinstance(x,list):return [replace(v,path+'/'+str(i)) for i,v in enumerate(x)]
   if not isinstance(x,str):return x
   y=x.replace('TACO_LitGray_2632','TACO_LitGray_'+sid).replace('/LS_Gray_2632.LS_Gray_2632','/LS_Gray_'+sid+'.LS_Gray_'+sid)
   if x.endswith(chr(92)+'2632') and 'TACOLitGrayNative' in x:y=x[:-4]+sid
   if y!=x:changes.append(path)
   return y
  utxt=replace(load(src));assert len(changes)==3
  utxt=json.loads(json.dumps(utxt).replace('/Game/TACOReplay/LitGrayNativeSubset_20261027_015744_699396_UTC/',namespace+'/'))
  manifest=folder/('queue_'+sid+'.utxt');save(manifest,utxt)
  seq=namespace+'/LS_Gray_'+sid+'.LS_Gray_'+sid;materials={str(i):namespace+f'/MI_Neutral_{i}.MI_Neutral_{i}' for i in [0,3]}
  for asset in [seq,*materials.values()]:
   p=Path(template['project']).parent/'Content'/Path(asset.split('.',1)[0].removeprefix('/Game/')).with_suffix('.uasset');protected[str(p)]=sha(p)
  job['texture_replay']['materials']=materials
  for p in [B/'prepared_assets_pool24.json',B/'data/pool24_camera_asset_readback.json',src]:bound[str(p)]=sha(p)
 else:
  row=next(r for r in flat if r['sample_id']==sid);oldplan=load(row['plan']);job=copy.deepcopy(next(j for j in oldplan['jobs'] if j['label']==Path(row['native_png']).parent.name));manifest=Path(job['manifest']);bound.update(oldplan['bound_dependencies']);protected.update(oldplan.get('protected_asset_sha256',{}))
 if not manifest.is_absolute():
  manifest=(BASE/'probe_inputs'/manifest).resolve();assert sha(manifest)==job['manifest_sha256'],'Historical relative manifest content changed'
 label=sid+'_'+condition+'_r'+str(repeat);job.update(label=label,sample_id=sid,variant=condition,manifest=str(manifest),manifest_sha256=sha(manifest));job.pop('frozen_resident_base_mip',None)
 job['texture_replay'].update(png=str(png),png_sha256=sha(png),transient_namespace='/Game/TACOReplay/LitAttackTransient_PRNUE20261103_'+folder.name+'_'+label)
 adapter=B/'code/native_adapter';job['observation']['original_replay_sha256']=sha(adapter/'replay_materials_editor.py')
 bound.update(protected);bound.update(proof['bindings']);bound[str(proof_file)]=sha(proof_file)
 for p in [manifest,png,R/'MovieRenders'/sid/('LS_TruckRendering_'+sid+'.json')]:bound[str(p)]=sha(p)
 for p in [B/'selected_texture_freeze.json',B/'final_technical_QA_freeze.json']:
  if p.exists():bound[str(p)]=sha(p)
 assert all(source_sha(p)==h for p,h in bound.items())
 exclusions=[]
 if 'physical_gpu' in request:
  assert request['physical_gpu'] in [0,1,2,3];exclusions=[i for i in range(4) if i!=request['physical_gpu']]
 plan=copy.deepcopy(template);plan.update(jobs=[job],bound_dependencies=bound,protected_asset_sha256=protected,
  purpose='Frozen PRN-prior UE-loop query/gray/evaluation; normal448/max480 and bounded technical recovery',
  new_frame_budget_total=480,current_stage_frames=1,temporarily_excluded_gpus=exclusions,
  minimum_free_mib=19000 if group=='pool_gray' else 15500,
  response_protocol_file=str(B/'docs/PROTOCOL.md'),response_protocol_sha256=sha(B/'docs/PROTOCOL.md'),
  created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage_request=request,stage_native_wrapper_sha256=sha(__file__))
 for key,name in [('driver_sha256','draw_capture_core.py'),('editor_sha256','ue_draw_probe_editor.py'),('collection_supervisor_sha256','run_draw_capture.py')]:plan[key]=sha(adapter/name)
 assert plan['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
 save(folder/'plan.json',plan);return folder

def inspect(folder):
 # Reuse the established, hash-bound profile, material, draw-origin, actual mip,
 # PNG and stable-last10 validation. It performs no detector or PRN forward.
 sys.path[:0]=[str(R/'code'),str(OLD/'code')]
 import native_capture as legacy
 result=legacy.inspect(Path(folder));assert len(result['rows'])==1
 request=load(Path(folder)/'plan.json')['stage_request'];row=result['rows'][0]
 assert row['sample_id']==request['sample_id'] and row['texture_sha256']==request['png_sha256']
 result.update(stage_request=request,stage_native_wrapper_sha256=sha(__file__))
 save(Path(folder)/'stage_contract_review.json',result);return result
