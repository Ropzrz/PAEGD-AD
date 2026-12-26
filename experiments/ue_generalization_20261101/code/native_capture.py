# Derived from immutable parent native.py SHA256=e5b984f22196efd8efa43e35826bc276d3ec98c76316b7092e8a94e85af7699c; stage paths/gates only, parent file unchanged.
"""Build bounded native plans without changing production quality or originals."""
from stage_common import *
import copy,re,json,math
from datetime import datetime,timezone
from relocated_sources import source_sha

def template():return load(Path(load(PRE/'baseline_launch.json')['output'])/'plan.json')

def manifest(sid,folder):
 assert sid in ALL
 if sid in FINAL:test_access_ready(False)
 paths=[BASE/'collection_inputs'/('queue_'+sid+'.utxt'),BASE/'probe_inputs'/('queue_'+sid+'.utxt')]
 if sid in SPLIT['training_original12']:
  for p in paths:
   if p.exists():return p,None
 namespace='/Game/TACOReplay/UEGeneralization_20261101'+('_Test' if sid in FINAL else '')
 src=BASE/'collection_inputs/queue_2632.utxt';changes=[]
 def replace(x,path=''):
  if isinstance(x,dict):return {k:replace(v,path+'/'+k) for k,v in x.items()}
  if isinstance(x,list):return [replace(v,path+'/'+str(i)) for i,v in enumerate(x)]
  if not isinstance(x,str):return x
  new=x.replace('TACO_LitGray_2632','TACO_LitGray_'+sid).replace('/LS_Gray_2632.LS_Gray_2632','/LS_Gray_'+sid+'.LS_Gray_'+sid)
  if x.endswith(chr(92)+'2632') and 'TACOLitGrayNative' in x:new=x[:-4]+sid
  if new!=x:changes.append({'path':path,'old':x,'new':new})
  return new
 result=replace(load(src));assert len(changes)==3
 result=json.loads(json.dumps(result).replace('/Game/TACOReplay/LitGrayNativeSubset_20261027_015744_699396_UTC/',namespace+'/'))
 p=folder/('queue_'+sid+'.utxt');p.write_text(json.dumps(result,indent=2));return p,{'source':str(src),'source_sha256':sha(src),'changes':changes,'namespace':namespace,'manifest':str(p),'sha256':sha(p)}

def prepare(folder,requests,purpose):
 folder=Path(folder);folder.mkdir(exist_ok=False);t=template();jobs=[];derived=[];protected={};bound=copy.deepcopy(t['bound_dependencies']);bound.update(load(B/'protocol_freeze.json')['bindings'])
 for sid,condition,png in requests:
  assert sid in ALL;png=Path(png);m,der=manifest(sid,folder)
  if der:derived.append(der)
  match=re.search(r'Object:(/Game/TACOReplay/[^"\s]+/LS_Gray_'+sid+r'\.LS_Gray_'+sid+r')',m.read_text());assert match,sid;seq=match.group(1);package=seq.rsplit('/',1)[0];materials={str(k):package+f'/MI_Neutral_{k}.MI_Neutral_{k}' for k in [0,3]}
  for asset in [seq,*materials.values()]:
   p=Path(t['project']).parent/'Content'/Path(asset.split('.',1)[0].removeprefix('/Game/')).with_suffix('.uasset');protected[str(p)]=sha(p)
  j=copy.deepcopy(t['jobs'][0]);label=sid+'_'+condition;j.update(label=label,sample_id=sid,variant=condition,manifest=str(m),manifest_sha256=sha(m));j.pop('frozen_resident_base_mip',None);j['texture_replay'].update(png=str(png),png_sha256=sha(png),materials=materials,transient_namespace='/Game/TACOReplay/LitAttackTransient_UECalibrated_'+folder.name+'_'+label);jobs.append(j);bound[str(m)]=sha(m);bound[str(png)]=sha(png)
 bound.update(protected);assert all(source_sha(p)==h for p,h in bound.items());save(folder/'manifest_derivation.json',derived);plan=copy.deepcopy(t);plan.update(jobs=jobs,bound_dependencies=bound,protected_asset_sha256=protected,purpose=purpose,temporarily_excluded_gpus=[],response_protocol_file=str(B/'docs/PROTOCOL.md'),response_protocol_sha256=sha(B/'docs/PROTOCOL.md'),new_frame_budget_total=372,current_stage_frames=len(jobs),created_utc=datetime.now(timezone.utc).isoformat());plan['driver_sha256']=sha(B/'code/native_adapter/draw_capture_core.py');plan['editor_sha256']=sha(B/'code/native_adapter/ue_draw_probe_editor.py');plan['collection_supervisor_sha256']=sha(B/'code/native_adapter/run_draw_capture.py');
 for j in jobs:j['observation']['original_replay_sha256']=sha(B/'code/native_adapter/replay_materials_editor.py')
 save(folder/'plan.json',plan);return folder

def inspect(folder):
 from PIL import Image
 folder=Path(folder);p=load(folder/'plan.json');s=load(folder/'status.json');assert s['status']=='completed_awaiting_quality_and_memory_review' and s['plan_sha256']==sha(folder/'plan.json');assert p['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10';rows=[]
 for j in p['jobs']:
  sid=j['sample_id'];label=j['label'];editor=load(folder/(label+'_editor_result.json'));assert editor['status']=='completed' and editor['native_success'] and editor['profile_sha256']==p['profile_sha256'];assert editor['effective_settings']['cvars']==p['profile']['cvars'];binding=load(folder/(label+'_texture_binding.json'));post=load(folder/(label+'_post_draw.json'));trace=[json.loads(x) for x in (folder/(label+'_draw_trace.jsonl')).read_text().splitlines() if x.strip()];trace=[x for x in trace if x['unscaled_view_width']==1920 and x['unscaled_view_height']==1080 and not x['scene_capture']][-10:];assert len(trace)==10
  widths={x['rhi_width'] for x in trace};assert len(widths)==1;w=widths.pop();level=int(round(math.log2(512/w)));assert w==512//2**level and 0<=level<=9
  meta=load(R/'MovieRenders'/sid/('LS_TruckRendering_'+sid+'.json'));pos=meta['camera_position']
  for x in trace:
   assert x['rhi_width']==x['rhi_height']==w and abs(x['view_material_texture_mip_bias']+.3)<1e-6;assert all(abs(x[k]-v)<1e-3 for k,v in zip(['origin_x','origin_y','origin_z'],pos)),(sid,pos,x)
  assert binding['png_sha256']==sha(j['texture_replay']['png']) and binding['srgb'] and binding['address']=='repeat' and not binding['assets_saved'] and {x['slot'] for x in binding['bindings']}=={0,3};assert post['success'] and not post['assets_saved'] and post['rhi_format']=='PF_DXT1' and post['rhi_srgb_flag'] and post['rhi_width']==post['rhi_height']==w
  if sid in SPLIT['training_original12']:assert level==load(FULL/'resident_levels.json')['levels'][sid],(sid,'New native resident level differs from frozen development rule')
  r=s['results'][label];assert sha(r['png'])==r['sha256']
  with Image.open(r['png']) as im:assert im.size==(1920,1080);im.verify()
  rows.append({'label':label,'sample_id':sid,'condition':j['variant'],'png':r['png'],'png_sha256':r['sha256'],'texture_sha256':sha(j['texture_replay']['png']),'resident_level':level,'last10_width':w,'camera_position':pos,'binding_sha256':sha(folder/(label+'_texture_binding.json')),'post_sha256':sha(folder/(label+'_post_draw.json')),'trace_sha256':sha(folder/(label+'_draw_trace.jsonl'))})
 result={'status':'passed_native_binding_pose_profile_stable_residency_pending_visual','rows':rows,'plan_sha256':sha(folder/'plan.json'),'source_sha256':sha(__file__)};save(folder/'contract_review.json',result);return result
