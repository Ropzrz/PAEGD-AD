"""Geometry-selected development8; exact160-new/24-reused native schedule."""
from pathlib import Path
import datetime,hashlib,json
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 dest=B/'render_budget_freeze.json';assert not dest.exists()
 source=load(B/'data/source_review_and_split.json');qa=load(B/'data/actual_QA_complete41.json');assert qa['all_actual_visual_review_complete']
 old=R/'experiments/ue_generalization_20261101';I=old/'frozen/selected.png';BF=old/'frozen/original_bf.png';ih,bh=sha(I),sha(BF)
 rows={}
 for group in source['groups'].values():
  for row in group:
   if row['original_PRN_role']=='validation':rows.setdefault(row['sample_id'],[]).append(row)
 eligible={};rejected={}
 for sid,observations in rows.items():
  r=observations[0];meta=load(r['inputs']['metadata']['path']);distance=meta['camera_distance'];el=meta['camera_elevation']
  with Image.open(r['inputs']['target_mask']['path']) as im:m=np.array(im.convert('L'))>=128
  yy,xx=np.where(m);bbox=[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1];border=min(bbox[0],bbox[1],1920-bbox[2],1080-bbox[3])
  if not(800<=distance<=3001 and 5<=el<=55 and .008<=m.mean()<=.4 and border>=16) or sid in qa['technical_quarantine_ids']:
   rejected[sid]={'reason':'fixed_development_geometry_visibility','distance':distance,'elevation':el,'area':float(m.mean()),'border':border};continue
  eligible[sid]={'metadata':meta,'metadata_binding':r['inputs']['metadata'],'mask_binding':r['inputs']['target_mask'],'azimuth_bin':int((meta['camera_azimuth']%360)//45)}
 assert len(eligible)==8,('Unexpected number of geometry-eligible existing validation cameras; stop, no outcome-based fallback',sorted(eligible))
 ids=sorted(eligible,key=lambda sid:(eligible[sid]['azimuth_bin'],sid));schedule=[];reused=[]
 for condition,texture in [('BF',bh),('I',ih)]:
  for sid in ids:
   candidates=sorted([r for r in rows[sid] if r['texture_sha256']==texture],key=lambda r:r['native_png'])
   assert 1<=len(candidates)<=2
   for repeat in [1,2]:
    if repeat<=len(candidates):
     row=candidates[repeat-1];assert sha(row['native_png'])==row['native_png_sha256'];reused.append({'sample_id':sid,'condition':condition,'repeat':repeat,'native_png':row['native_png'],'native_png_sha256':row['native_png_sha256'],'source_plan':row['plan'],'source_plan_sha256':row['plan_sha256'],'texture_sha256':texture})
    else:schedule.append({'group':'development_baseline','sample_id':sid,'condition':condition,'repeat':repeat,'texture_sha256':texture})
 for step in [640,1280,1920,2560]:
  for sid in ids:schedule.append({'group':'development_checkpoint','sample_id':sid,'condition':'C%d'%step,'repeat':1,'step':step})
 for sid in reversed(ids):schedule.append({'group':'development_unique_confirmation','sample_id':sid,'condition':'selected','repeat':2})
 tests=load(B/'new_test_ids_freeze.json')['ids'];assert len(tests)==16 and not set(tests)&set(ids)
 for sid in tests:schedule.append({'group':'test_gray','sample_id':sid,'condition':'neutral_gray','repeat':1})
 for condition,repeat in [('BF',1),('I',1),('F',1),('F',2),('BF',2),('I',2)]:
  for sid in tests if repeat==1 else reversed(tests):schedule.append({'group':'test_texture','sample_id':sid,'condition':condition,'repeat':repeat})
 assert len(reused)==24 and len(schedule)==160 and len(schedule)+len(reused)==184
 result={'status':'frozen_exact160_new_native_plus24_cached_baselines','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'development_ids':ids,'development_geometry':eligible,'excluded_development_geometry':rejected,'test_ids':tests,'new_native_budget':160,'reused_native_count':24,'new_native_schedule':schedule,'reused_baselines':reused,
 'new_native_breakdown':{'development_missing_baselines':8,'four_development_checkpoints':32,'unique_development_confirmation':8,'test_gray':16,'test_BF_I_F_two_rounds':96},
 'initial_texture':{'png':str(I),'sha256':ih},'original_bf':{'png':str(BF),'sha256':bh},
 'training_new_native_budget':0,'original_training_anchor_actual_codec_requests':249,'attack_actual_codec_requests_max':2564,
 'new_test_RGB_or_detector_reads':0,'development_selected_using_new_attack_outcomes':False,'source_bindings':{str(B/'data/source_review_and_split.json'):sha(B/'data/source_review_and_split.json'),str(B/'data/actual_QA_complete41.json'):sha(B/'data/actual_QA_complete41.json'),str(B/'new_test_ids_freeze.json'):sha(B/'new_test_ids_freeze.json')},'source_sha256':sha(__file__),
 'confirmation_rule':'unique frozen lexicographic development candidate; no alternate confirmation or new candidate after failure',
 'test_access_gate':'selected corrector, attack source, unique final PNG and method freeze, then gray correspondence; invalid view stops without replacement',
 'attack_training_ids_and_source_frozen':False,'execution_started':False}
 dest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['status','development_ids','new_native_budget','reused_native_count']}))
if __name__=='__main__':main()
