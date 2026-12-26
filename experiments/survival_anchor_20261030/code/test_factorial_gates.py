import unittest
from factorial_gates import select_confirmation,confirmation_gate,degradation,CAMERAS
class Gates(unittest.TestCase):
 def setUp(self):self.cal=[{'sample_id':s,'B':25.,'V':.9,'S':.9,'eL':.3,'eV':.01,'eS':.01,'initial_any_vehicle_detected':True,'initial_any_region_nonempty':True,'initial_both_vehicle_detected':True,'initial_both_region_nonempty':True} for s in CAMERAS]
 def rows(self,scores,loss=24.):return [{'sample_id':s,'loss':loss,'max_all_candidate':p,'max_vehicle_candidate':p,'matched':{'vehicle':p if p>=.25 else 0},'region':{'count':int(p>=.25)}} for s,p in zip(CAMERAS,scores)]
 def test_mean_cannot_hide_view_failure(self):self.assertFalse(degradation(self.cal,self.rows([.9]*3),self.rows([.5,.5,.92]))['all_passed'])
 def test_fixed_tie_and_fallback(self):
  groups={g:self.rows([.9]*3) for g in 'ABCD'};self.assertEqual(select_confirmation(self.cal,groups)['chosen_group'],'B')
  for g in 'BCD':groups[g]=self.rows([.92]*3)
  s=select_confirmation(self.cal,groups);self.assertEqual(s['chosen_group'],'D');self.assertFalse(s['first_pass_eligible'])
 def test_loss_improvement_without_strong_suppression_not_success(self):
  gs={g:self.rows([.9]*3,loss=20.) for g in 'ABCD'};sel=select_confirmation(self.cal,gs);out=confirmation_gate(self.cal,.03,.03,gs,'B',gs['A'],gs['B'],sel);self.assertFalse(out['confirmed_real_detection_improvement'])
 def test_one_view_repeat_failure_is_not_majority_vote(self):
  gs={g:self.rows([.9]*3) for g in 'ABCD'};gs['D']=self.rows([.8]*3);sel=select_confirmation(self.cal,gs);rep=self.rows([.8,.8,.82]);out=confirmation_gate(self.cal,.03,.03,gs,'D',gs['A'],rep,sel);self.assertFalse(out['confirmed_real_detection_improvement'])
 def test_both_metrics_and_both_passes_required(self):
  gs={g:self.rows([.9]*3) for g in 'ABCD'};gs['D']=self.rows([.8]*3);sel=select_confirmation(self.cal,gs);out=confirmation_gate(self.cal,.03,.03,gs,'D',gs['A'],gs['D'],sel);self.assertTrue(out['confirmed_real_detection_improvement']);self.assertEqual(out['new_all_class_clearance_count'],0);self.assertFalse(out['automatic_expansion_allowed'])
 def test_wrong_class_is_not_region_clearance(self):
  gs={g:self.rows([.9]*3) for g in 'ABCD'};gs['D']=self.rows([.8]*3)
  for x in gs['D']:x['matched']['vehicle']=0
  sel=select_confirmation(self.cal,gs);out=confirmation_gate(self.cal,.03,.03,gs,'D',gs['A'],gs['D'],sel);self.assertEqual(out['new_all_class_clearance_count'],0)
if __name__=='__main__':unittest.main()
