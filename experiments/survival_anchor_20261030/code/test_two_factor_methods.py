import unittest
import torch
from two_factor_methods import survival_term,anchored_image
class Methods(unittest.TestCase):
 def prediction(self,n):
  p=torch.zeros((1,84,n));p[:,4:]=.001;return p
 def test_all_class_permutation_does_not_escape_penalty(self):
  x=self.prediction(2);x[0,4+7,0]=.95;y=self.prediction(2);y[0,4+0,0]=.95
  self.assertAlmostEqual(float(survival_term(x,torch.ones(2,dtype=torch.bool))),float(survival_term(y,torch.ones(2,dtype=torch.bool))),places=6)
 def test_many_weak_candidates_do_not_linearly_dominate(self):
  a=self.prediction(2);a[0,11,0]=.95;b=self.prediction(4000);b[0,11,0]=.95
  self.assertAlmostEqual(float(survival_term(a,torch.ones(2,dtype=torch.bool))),float(survival_term(b,torch.ones(4000,dtype=torch.bool))),places=5)
 def test_finite_gradient_targets_surviving_max(self):
  x=self.prediction(3);x[0,11,0]=.95;x.requires_grad_(True);v=survival_term(x,torch.ones(3,dtype=torch.bool));v.backward()
  self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(float(x.grad[0,11,0]),100*float(x.grad[0,11,1]))
 def test_candidate_set_fixed_and_empty_rejected(self):
  x=self.prediction(3);x[0,11,2]=.99
  a=survival_term(x,torch.tensor([1,1,0]));b=survival_term(self.prediction(3),torch.tensor([1,1,0]));self.assertEqual(float(a),float(b))
  with self.assertRaises(ValueError):survival_term(x,torch.zeros(3,dtype=torch.bool))
 def test_anchor_exact_identity_and_no_reference_gradients(self):
  p=torch.rand(1,3,3,4,requires_grad=True);p0=p.detach().clone().requires_grad_(True);u=torch.randint(0,256,(1,3,3,4)).float().div(255).requires_grad_(True);m=torch.zeros(1,1,3,4);m[:,:,1:,:]=1;m.requires_grad_(True)
  x=anchored_image(p,p0,u,m);self.assertTrue(torch.equal(x,u));x.sum().backward();self.assertIsNone(p0.grad);self.assertIsNone(u.grad);self.assertIsNone(m.grad);self.assertTrue(torch.equal(p.grad[:,:,:1],torch.zeros_like(p.grad[:,:,:1])))
 def test_outside_mask_fixed_and_clipping_explicit(self):
  p=torch.ones(1,3,2,2,requires_grad=True);p0=torch.zeros_like(p);u=torch.full_like(p,.5);m=torch.tensor([[[[1.,0.],[0.,1.]]]])
  x=anchored_image(p,p0,u,m);self.assertEqual(float(x[0,0,0,0]),1.);self.assertEqual(float(x[0,0,0,1]),.5);x.sum().backward();self.assertEqual(float(p.grad[0,0,0,0]),0.)
if __name__=='__main__':unittest.main()
