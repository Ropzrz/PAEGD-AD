"""Decision and calibration boundary tests; no UE, GPU, PRN or texture update."""
import copy,unittest
import torch
from calibration import calibrated_image,worst_index,canonical_value
from decisions import judge,choose,confirmation

def row(score=.6,vehicle=True,region=True):return {'matched':{'vehicle':score if vehicle else 0.},'region':{'count':int(region)},'max_vehicle_candidate':score if vehicle else .05,'max_all_candidate':score if region else .05}
def refs():return {str(i):[row(),row()] for i in range(12)}
def candidate():return {str(i):row() for i in range(12)}
class Contracts(unittest.TestCase):
 def test_canonical_numeric_identity_and_live_surrogate_gradient(self):
  live=torch.full((1,3,1,1),128/255,requires_grad=True);canonical=torch.full_like(live,127/255);fixed=canonical_value(live,canonical);self.assertTrue(torch.equal(fixed.detach(),canonical));fixed.sum().backward();self.assertTrue(torch.equal(live.grad,torch.ones_like(live)))
 def test_anchor_exact_and_outside_gradient_zero(self):
  p=torch.full((1,3,2,2),.4,requires_grad=True);u=torch.full_like(p,127/255);m=torch.tensor([[[[1.,0.],[0.,1.]]]]);out=calibrated_image(p,p.detach(),u,m);self.assertTrue(torch.equal(out.detach(),u));out.sum().backward();self.assertTrue(torch.equal(p.grad,m.expand_as(p)))
 def test_actual_base_detached_and_clipping(self):
  p=torch.ones((1,3,1,1),requires_grad=True);u=torch.ones_like(p,requires_grad=True);out=calibrated_image(p,torch.zeros_like(p),u,torch.ones_like(p[:,:1]));out.sum().backward();self.assertIsNone(u.grad);self.assertEqual(float(p.grad.abs().sum()),0.)
 def test_worst_tie_chronological_and_nonfinite_stop(self):
  self.assertEqual(worst_index([2.,3.,3.]),1)
  with self.assertRaises(ValueError):worst_index([float('nan')])
 def test_no_success_rejected(self):self.assertFalse(judge(refs(),candidate())['accepted'])
 def test_single_view_regression_vetoes_mean_benefit(self):
  c=candidate();c['0']=row(.05,False,False);c['1']=row(.05,False,False);c['2']=row(.7);self.assertFalse(judge(refs(),c)['accepted'])
 def test_initial_miss_not_new_success_and_reappearance_veto(self):
  r=refs();r['0']=[row(.05,False,False),row(.05,False,False)];c=candidate();c['0']=row(.05,False,False);self.assertNotIn('0',judge(r,c)['new_success']['region']);c['1']=row(.05,False,False);self.assertTrue(judge(r,c)['accepted']);c['0']=row();self.assertFalse(judge(r,c)['accepted'])
 def test_misclassification_not_region_clear(self):
  c=candidate();c['0']=row(.6,False,True);q=judge(refs(),c);self.assertIn('0',q['new_success']['vehicle']);self.assertNotIn('0',q['new_success']['region'])
 def test_confirmation_no_alternative_and_mixed_repeat_failure(self):
  c=candidate();c['0']=row(.05,False,False);c['1']=row(.05,False,False);pairs={k:[v,copy.deepcopy(v)] for k,v in c.items()};self.assertTrue(confirmation(refs(),pairs)['open_new_test_gate']);pairs['1'][1]=row();q=confirmation(refs(),pairs);self.assertFalse(q['open_new_test_gate']);self.assertFalse(q['alternate_candidate_allowed'])
 def test_region_priority_and_earlier_tie(self):
  a=candidate();a['0']=row(.05,False,False);b=copy.deepcopy(a);b['1']=row(.05,False,False);self.assertEqual(choose(refs(),{240:a,480:b,720:copy.deepcopy(b)})['selected_step'],480)
if __name__=='__main__':unittest.main()
