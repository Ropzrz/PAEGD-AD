"""Freeze16 new test views from metadata/Mask only; no RGB or detector access."""
from pathlib import Path
import collections,datetime,hashlib,json,math
import numpy as np
import cv2
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 dest=B/'new_test_ids_freeze.json';assert not dest.exists(),'No reroll'
 grayfile=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json';gray=load(grayfile)
 assert sha(grayfile)=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
 excluded={r['sample_id'] for r in gray['samples']};plans={}
 for p in sorted((R/'experiments').rglob('plan.json')):
  if B in p.parents:continue
  d=load(p)
  if not isinstance(d,dict) or not isinstance(d.get('jobs'),list):continue
  ids={str(j['sample_id']) for j in d['jobs'] if isinstance(j,dict) and 'sample_id' in j}
  if ids:plans[str(p)]={'sha256':sha(p),'sample_ids':sorted(ids)};excluded.update(ids)
 # Explicit historical test freezes protect against omitted archived plan layouts.
 for stage,name,key in [('ue_generalization_20261101','split_freeze.json','test'),('ue_calibrated_20261031','new_test_ids_freeze.json','ids')]:
  p=R/'experiments'/stage/name;d=load(p);excluded.update(d[key]);plans[str(p)]={'sha256':sha(p),'sample_ids':d[key]}
 excluded.update(['1377','4010','0437','4904','3043','4161','0007','3365','2128','1636'])
 meta={};bindings={};centers=[]
 for p in sorted((R/'MovieRenders').glob('*/LS_TruckRendering_*.json')):
  d=load(p);sid=p.parent.name;meta[sid]=(p,d);bindings[str(p)]=sha(p)
  az,el=math.radians(d['camera_azimuth']),math.radians(d['camera_elevation']);dist=d['camera_distance'];off=[dist*math.cos(el)*math.cos(az),dist*math.cos(el)*math.sin(az),dist*math.sin(el)]
  centers.append([v-o for v,o in zip(d['camera_position'],off)])
 assert len(meta)==5000 and np.abs(np.array(centers)-[2250,-12970,-20]).max()<.001
 def rank(sid):return hashlib.sha256(('shared_corrector_20261102:test:'+sid).encode()).hexdigest()
 selected=[];rejections=[]
 for az in range(8):
  for distance_group in ['near_800_1500','far_1500_3001']:
   ids=[sid for sid,(_,d) in meta.items() if sid not in excluded and sid not in selected and int((d['camera_azimuth']%360)//45)==az and ('near_800_1500' if d['camera_distance']<1500 else 'far_1500_3001')==distance_group and 800<=d['camera_distance']<=3001 and 5<=d['camera_elevation']<=55]
   for sid in sorted(ids,key=rank):
    p,d=meta[sid];masks=list(p.parent.glob('LS_TruckRendering.Mask.'+sid+'.*'));assert len(masks)==1
    with Image.open(masks[0]) as im:mask=np.array(im.convert('L'))>=128
    assert mask.shape==(1080,1920);yy,xx=np.where(mask)
    if not len(xx):rejections.append({'sample_id':sid,'reason':'empty_mask'});continue
    bbox=[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1];border=min(bbox[0],bbox[1],1920-bbox[2],1080-bbox[3]);_,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8);largest=float(stats[1:,cv2.CC_STAT_AREA].max()/mask.sum())
    if not(.008<=mask.mean()<=.25 and border>=24 and largest>=.95):rejections.append({'sample_id':sid,'reason':'fixed_mask_visibility','area':float(mask.mean()),'border':border,'largest_component':largest});continue
    selected.append(sid);break
   else:raise RuntimeError(('No new valid geometric cell',az,distance_group))
 rows=[]
 for sid in selected:
  p,d=meta[sid];mask=next(p.parent.glob('LS_TruckRendering.Mask.'+sid+'.*'))
  rows.append({'sample_id':sid,'metadata':str(p),'metadata_sha256':sha(p),'mask':str(mask),'mask_sha256':sha(mask),'azimuth_bin':int((d['camera_azimuth']%360)//45),'distance_group':'near_800_1500' if d['camera_distance']<1500 else 'far_1500_3001','distance_cm':d['camera_distance'],'elevation':d['camera_elevation'],'ranking_sha256':rank(sid)})
 result={'status':'frozen16_new_geometry_only_test_views','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'ids':selected,'rows':rows,
 'excluded_ids':sorted(excluded),'historical_plan_and_test_freeze_bindings':plans,'all5000_metadata_bindings':bindings,'geometric_rejections':rejections,
 'source_sha256':sha(__file__),'gray_manifest_sha256':sha(grayfile),'RGB_reads':0,'detector_or_proxy_calls':0,'UE_attack_reads':0,
 'world_scope':'same CityStreets fixed truck location2250,-12970,-20cm; position_index not a new vehicle position',
 'input_gate':'method, selected corrector, selection rules and final texture frozen before any new test RGB/gray/depth/model inputs; then actual correspondence gate, no replacement',
 'method_or_PNG_frozen':False,'render_budget_frozen':False}
 dest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['status','ids','RGB_reads','detector_or_proxy_calls']}),flush=True)
if __name__=='__main__':main()
