"""One deterministic geometric selection; no detector, RGB or attack input read."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
import cv2
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/ue_calibrated_20261031'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())

def main():
 destination=B/'new_test_ids_freeze.json';assert not destination.exists();cfg=load(B/'config.json');manifest=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json';g=load(manifest);assert len(g['samples'])==313 and sha(manifest)=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
 excluded={x['sample_id'] for x in g['samples']}|set(cfg['development_ids'])|set(cfg['historical_test_ids'])|{'0007','3365','2128','1636'};history={}
 for p in (R/'experiments').rglob('plan.json'):
  if B in p.parents:continue
  d=load(p)
  if isinstance(d,dict) and isinstance(d.get('jobs'),list):
   ids={str(j['sample_id']) for j in d['jobs'] if isinstance(j,dict) and 'sample_id' in j};excluded|=ids
   if ids:history[str(p)]={'sha256':sha(p),'ids':sorted(ids)}
 bins={k:[] for k in range(6)};rejects=[]
 for p in sorted((R/'MovieRenders').glob('*/LS_TruckRendering_*.json')):
  sid=p.parent.name
  if sid in excluded:continue
  m=load(p);distance=float(m['camera_distance']);elevation=float(m['camera_elevation']);azimuth=float(m['camera_azimuth'])%360
  if not (1700<=distance<=5500 and 10<=elevation<=40):continue
  rank=hashlib.sha256(('ue_calibrated_20261031:'+sid).encode()).hexdigest();bins[int(azimuth//60)].append((rank,sid,p,m))
 rows=[]
 for index in range(6):
  for rank,sid,p,m in sorted(bins[index]):
   masks=list(p.parent.glob('LS_TruckRendering.Mask.'+sid+'.*'));assert len(masks)==1
   with Image.open(masks[0]) as im:mask=np.array(im.convert('L'))>=128
   assert mask.shape==(1080,1920);ys,xs=np.nonzero(mask)
   if not len(xs):rejects.append({'sample_id':sid,'reason':'empty_original_mask'});continue
   box=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1];fraction=float(mask.mean());border=min(box[0],box[1],1920-box[2],1080-box[3]);n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8);largest=float(stats[1:,cv2.CC_STAT_AREA].max()/mask.sum())
   if not (.008<=fraction<=.25 and border>=24 and largest>=.95):rejects.append({'sample_id':sid,'reason':'predeclared_mask_visibility','fraction':fraction,'border':border,'largest_component':largest});continue
   rows.append({'sample_id':sid,'azimuth_bin':index,'azimuth':float(m['camera_azimuth'])%360,'elevation':float(m['camera_elevation']),'distance_cm':float(m['camera_distance']),'ranking_hash':rank,'metadata':str(p),'metadata_sha256':sha(p),'mask':str(masks[0]),'mask_sha256':sha(masks[0]),'mask_bbox':box,'mask_area_fraction':fraction,'minimum_border_pixels':border,'largest_component_fraction':largest});break
  else:raise RuntimeError('No eligible view in predefined azimuth bin '+str(index)+'; no rule widening or replacement')
 assert len(rows)==len({r['sample_id'] for r in rows})==6 and not ({r['sample_id'] for r in rows}&excluded)
 result={'status':'frozen_geometric_only_new6_before_new_optimization','rows':rows,'ids':[r['sample_id'] for r in rows],'source_sha256':sha(__file__),'config_sha256':sha(B/'config.json'),'prior313_manifest_sha256':sha(manifest),'prior_native_plan_bindings':history,'excluded_ids':sorted(excluded),'rejected_by_predeclared_mask_rules':rejects,'detector_or_proxy_calls':0,'RGB_or_attack_image_reads':0,'native_inputs_allowed_only_after_finalPNG_freeze':True};destination.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'ids':result['ids'],'excluded_count':len(excluded),'mask_rejections':len(rejects)}))
if __name__=='__main__':main()
