"""Independent payload checks for completed cache and actual-view receipt identity."""
from pathlib import Path
import collections,datetime,hashlib,json
import torch
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';O=B/'input_cache_20261102_023042_UTC'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 m=load(O/'manifest.json');q=load(B/'data/actual_QA_complete41.json');assert m['PRN_unchanged'] and q['all_actual_visual_review_complete']
 assert sha(O/'manifest.json')==q['cache_manifest_sha256'] and len(q['panels'])==len(m['cameras'])==41
 for row in q['panels']:assert row['actual_viewed'] and sha(row['server_panel'])==row['panel_sha256']
 for p,h in m['source_bindings'].items():assert sha(p)==h,p
 statics={}
 for sid,row in m['cameras'].items():
  assert sha(row['file'])==row['sha256'] and sha(row['geometry'])==row['geometry_sha256']
  s=torch.load(row['file'],map_location='cpu',weights_only=True)
  for k in ['gray','depth','reference']:assert s[k].shape==(1,3,640,640) and torch.isfinite(s[k]).all()
  mask=s['editable'];assert mask.shape==(1,1,640,640) and mask.sum()>0 and set(mask.unique().tolist())<={0.,1.}
  statics[sid]=s['editable'];assert row['geometry_iou']>=.9
 roles=collections.Counter();fit=[]
 for row in m['pairs']:
  assert sha(row['cache'])==row['cache_sha256'];s=torch.load(row['cache'],map_location='cpu',weights_only=True)
  for k in ['coded_render','prn']:assert s[k].shape==(1,3,640,640) and torch.isfinite(s[k]).all() and s[k].min()>=0 and s[k].max()<=1
  assert s['targets'].shape==(row['repeat_observations'],3,640,640) and len(s['native_pngs'])==row['repeat_observations']
  assert torch.isfinite(s['targets']).all() and 0<=s['resident_scale']<=1
  assert len(row['native_sha256'])==row['repeat_observations']
  for p,h in zip(s['native_pngs'],row['native_sha256']):assert sha(p)==h
  if row['sample_id'] in q['technical_quarantine_ids']:continue
  roles[row['corrector_role']]+=1
  if row['corrector_role']=='fit':
   assert m['cameras'][row['sample_id']]['original_PRN_role']=='train';fit.append(row)
 assert len(m['pairs'])==271 and len(fit)==95 and len({r['sample_id'] for r in fit})==26
 result={'status':'passed_actual271_tensor_and_native_hashes_41_actual_view_identity_and_fit_role_review',
  'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pairs_checked':271,'cameras_checked':41,
  'actual_QA_panels_identity_checked':41,'quality_admissible_pair_counts':dict(roles),'fit_pairs':95,'fit_cameras':26,
  'quarantined_ids':q['technical_quarantine_ids'],'original249_anchor_review_complete':False,
  'cache_manifest_sha256':sha(O/'manifest.json'),'actual_QA_receipt_sha256':sha(B/'data/actual_QA_complete41.json'),
  'source_sha256':sha(__file__),'new_model_detector_gradient_or_UE_calls':0}
 (B/'data/input_cache_independent_review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
