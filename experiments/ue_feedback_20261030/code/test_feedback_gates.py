import unittest
from feedback_gates import acceptance,final_gate
from feedback_common import CAMERAS
class Gates(unittest.TestCase):
 def setUp(self):self.cal=[{'sample_id':s,'B':10.,'e':.3,'initial_any_vehicle_detected':True,'initial_any_region_nonempty':True,'initial_both_vehicle_detected':True,'initial_both_region_nonempty':True} for s in CAMERAS]
 def rows(self,losses,detected=True):return [{'sample_id':s,'loss':v,'matched':{'vehicle':.8 if detected else 0},'region':{'count':1 if detected else 0}} for s,v in zip(CAMERAS,losses)]
 def test_mean_gain_cannot_hide_one_view_degradation(self):
  self.assertFalse(acceptance(self.cal,.3,dict.fromkeys(CAMERAS,10.),self.rows([3,9,10.31]))['accepted'])
 def test_exact_margin_is_not_sufficient(self):
  self.assertFalse(acceptance(self.cal,1.,dict.fromkeys(CAMERAS,10.),self.rows([9,9,9]))['accepted'])
 def test_loss_gain_is_not_attack_or_final_gate(self):
  x=final_gate(self.cal,.3,self.rows([8,8,8]),self.rows([8,8,8]),1)
  self.assertTrue(x['optimization_effective']);self.assertFalse(x['final6_gate_passed']);self.assertEqual(x['new_vehicle_suppression_count'],0)
 def test_initial_miss_is_not_new_suppression(self):
  for c in self.cal:c['initial_both_vehicle_detected']=False;c['initial_both_region_nonempty']=False
  x=final_gate(self.cal,.3,self.rows([8,8,8],False),self.rows([8,8,8],False),1)
  self.assertEqual(x['new_vehicle_suppression_count'],0);self.assertFalse(x['final6_gate_passed'])
 def test_repeat_and_actual_new_success_required(self):
  x=final_gate(self.cal,.3,self.rows([8,8,8],False),self.rows([8,8,8],False),1);self.assertTrue(x['final6_gate_passed'])
  x=final_gate(self.cal,.3,self.rows([8,8,8],False),self.rows([10,10,10],False),1);self.assertFalse(x['final6_gate_passed'])
if __name__=='__main__':unittest.main()
