"""Actual legacy/new formal evaluator equality on two bound cached native PNGs."""
from pathlib import Path
import datetime,hashlib,json,sys
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 sys.path.insert(0,str(R/'experiments/ue_generalization_20261101/code'))
 from official_metrics import Evaluator as Legacy
 from shared_official_metrics import Evaluator,allow_view
 source=load(B/'data/source_review_and_split.json');flat=[r for rows in source['groups'].values() for r in rows]
 a,b=Legacy(),Evaluator();reviews=[]
 for sid in ['4836','3589']:
  row=next(r for r in flat if r['sample_id']==sid);p=row['native_png'];assert sha(p)==row['native_png_sha256']
  old=a.measure(p,sid);new=b.measure(p,sid);assert old==new,(sid,'formal metric contract changed')
  reviews.append({'sample_id':sid,'native_png':p,'native_png_sha256':sha(p),'all_returned_fields_exactly_equal':True,'loss':new['loss'],'max_vehicle_candidate':new['max_vehicle_candidate'],'max_all_candidate':new['max_all_candidate']})
 # A gate failure must occur before attempting to open any final16 PNG.
 sid=load(B/'new_test_ids_freeze.json')['ids'][0]
 try:allow_view(sid)
 except FileNotFoundError:gate_rejected=True
 else:raise AssertionError('New final-view formal evaluator opened before method/PNG freeze')
 report={'status':'passed_actual_two_cached_native_full_formal_contract_equivalence_and_unopened_test_gate','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'rows':reviews,'new_test_gate_rejected_without_final_PNG':gate_rejected,'new_final_test_images_read':0,
  'legacy_evaluator_sha256':sha(R/'experiments/ue_generalization_20261101/code/official_metrics.py'),'new_evaluator_sha256':sha(B/'code/shared_official_metrics.py'),
  'source_sha256':sha(__file__),'new_detector_evaluations':4,'new_UE_or_PRN_or_gradient_calls':0,'scope':'Two real cached examples and absence gate; not exhaustive test-stage validation'}
 (B/'data/shared_metric_equivalence_review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
