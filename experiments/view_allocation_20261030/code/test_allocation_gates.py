import copy,unittest
from allocation_gates import evaluate
def data():
 return {g:[{'sample_id':sid,'max_vehicle_candidate':v,'max_all_candidate':v,'loss':100.,'matched':{'vehicle':.9},'region':{'count':1}} for sid,v in zip(('3365','2128','1636'),scores) for _ in range(3)] for g,scores in {'I':[.9,.9,.9],'J':[.6,.85,.89],'N':[.6,.75,.88]}.items()}
class Tests(unittest.TestCase):
 def test_positive_not_attack_or_auto(self):
  x=evaluate(data());self.assertTrue(x['balance_supported']);self.assertEqual(x['qualifying_distant_views'],['2128']);self.assertEqual(x['new_region_clearance_count'],0);self.assertFalse(x['automatic_expansion_allowed'])
 def test_near_only_not_enough(self):
  d=data()
  for x in d['N']:x['max_vehicle_candidate']=x['max_all_candidate']={'3365':.2,'2128':.85,'1636':.89}[x['sample_id']]
  self.assertFalse(evaluate(d)['balance_supported'])
 def test_any_repeat_failure_stops(self):
  d=data();d['J'][-1]['max_all_candidate']+=.02;self.assertFalse(evaluate(d)['balance_supported'])
 def test_any_view_regression_not_hidden(self):
  d=data()
  for x in d['N']:
   if x['sample_id']=='3365':x['max_vehicle_candidate']=.7
  self.assertFalse(evaluate(d)['balance_supported'])
 def test_loss_auxiliary_does_not_retroactively_gate(self):
  d=data();d['N'][0]['loss']=10000;self.assertTrue(evaluate(d)['balance_supported']);self.assertTrue(evaluate(d)['loss_auxiliary_not_acceptance'])
 def test_vehicle_absence_not_region_clear(self):
  d=data()
  for x in d['N']:x['matched']['vehicle']=0
  x=evaluate(d);self.assertEqual(x['new_vehicle_suppression_count'],3);self.assertEqual(x['new_region_clearance_count'],0)
if __name__=='__main__':unittest.main()
