import ast,unittest
from pathlib import Path
from target_gates import evaluate
ROOT=Path(__file__).resolve().parents[3]
def fixture():
 return {sid:{g:[{'sample_id':sid,'max_vehicle_candidate':v,'max_all_candidate':v,'loss':50.,'matched':{'vehicle':v},'region':{'count':1}} for _ in range(3)] for g,v in {'I':.9,'J':.85,'S':.7}.items()} for sid in ['2128','1636']}
def proxy(d):return {sid:{g:dict(rows[0]) for g,rows in groups.items()} for sid,groups in d.items()}
class Tests(unittest.TestCase):
 def test_original_D_math_AST_unchanged(self):
  old=ast.parse((ROOT/'experiments/view_allocation_20261030/code/frozen_d_context.py').read_text());new=ast.parse((Path(__file__).parent/'pair_context.py').read_text());a=next(x for x in old.body if isinstance(x,ast.ClassDef));b=next(x for x in new.body if isinstance(x,ast.ClassDef))
  for name in ['full','image','objective','variable','verify']:
   x=next(x for x in a.body if getattr(x,'name','')==name);y=next(x for x in b.body if getattr(x,'name','')==name);self.assertEqual(ast.dump(x,include_attributes=False),ast.dump(y,include_attributes=False))
 def test_targets_independent_no_shared_claim(self):
  d=fixture();x=evaluate(d,proxy(d));self.assertEqual(x['supported_targets_for_separate_future_protocol'],['2128','1636']);self.assertFalse(x['shared_texture_success_claim_allowed']);self.assertFalse(x['near_preservation_claim_allowed']);self.assertFalse(x['automatic_expansion_allowed'])
 def test_average_cannot_hide_other_view_failure(self):
  d=fixture()
  for x in d['1636']['S']:x['max_vehicle_candidate']=x['max_all_candidate']=.95
  x=evaluate(d,proxy(d));self.assertTrue(x['targets']['2128']['real_single_view_benefit']);self.assertFalse(x['targets']['1636']['real_single_view_benefit'])
 def test_repeat_failure_means_insufficient(self):
  d=fixture();d['2128']['S'][0]['max_all_candidate']=.72;x=evaluate(d,proxy(d));self.assertEqual(x['targets']['2128']['branch'],'evidence_insufficient_end_without_more_repeats')
 def test_overlap_not_success(self):
  d=fixture()
  for rows in d['2128'].values():
   for x in rows:x['max_vehicle_candidate']=x['max_all_candidate']=.9
  x=evaluate(d,proxy(d));self.assertTrue(x['targets']['2128']['comparisons_covered_by_margin']);self.assertFalse(x['targets']['2128']['real_single_view_benefit'])
 def test_proxy_only_route(self):
  d=fixture();p=proxy(d)
  for sid in d:
   for x in d[sid]['S']:x['max_vehicle_candidate']=x['max_all_candidate']=.92
  x=evaluate(d,p);self.assertEqual(x['targets']['2128']['branch'],'proxy_primary_improvement_without_substantial_UE_gain_stop_allocation_route')
 def test_loss_not_primary(self):
  d=fixture();d['2128']['S'][0]['loss']=10000;x=evaluate(d,proxy(d));self.assertTrue(x['targets']['2128']['real_single_view_benefit'])
 def test_wrong_class_not_region_clearance(self):
  d=fixture()
  for sid in d:
   for x in d[sid]['S']:x['matched']['vehicle']=0
  x=evaluate(d,proxy(d));self.assertTrue(x['targets']['2128']['formal']['new_vehicle_suppression']);self.assertFalse(x['targets']['2128']['formal']['new_region_suppression'])
if __name__=='__main__':unittest.main()
