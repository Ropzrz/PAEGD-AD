"""Meaningful numerical checks of the predeclared continuous and PNG constraints."""
import unittest
import numpy as np
from feedback_common import projected_step,bounded_quantize,check_bounds,metrics
class Bounds(unittest.TestCase):
 def test_saturated_texture_and_four_steps(self):
  rng=np.random.default_rng(31030);a=rng.integers(0,256,(512,512,3)).astype(np.float64);base=a.copy();t=base.copy()
  g=rng.normal(size=t.shape);g[0,0,0]=1e8
  for _ in range(4):
   before=t.copy();t,record=projected_step(t,g,base,a)
   self.assertLessEqual(metrics(t,before)['rms_255'],.250001);self.assertLessEqual(metrics(t,before)['max_255'],1.000001)
  q,_=bounded_quantize(t,base,a);self.assertTrue(check_bounds(q,base,a));self.assertEqual(q.dtype,np.uint8)
 def test_accumulated_blocks_stay_within_original_radius(self):
  rng=np.random.default_rng(1701);a=np.full((512,512,3),127.);base=a.copy()
  for _ in range(4):
   t=base.copy();g=rng.normal(size=t.shape)
   for step in range(4):t,_=projected_step(t,g,base,a)
   q,_=bounded_quantize(t,base,a);self.assertTrue(check_bounds(q,base,a));base=q.astype(float)
 def test_zero_and_nonfinite_do_not_trigger_search(self):
  a=np.full((512,512,3),127.)
  with self.assertRaises(ValueError):projected_step(a,np.zeros_like(a),a,a)
  with self.assertRaises(AssertionError):projected_step(a,np.full_like(a,np.nan),a,a)
 def test_quantization_is_deterministic(self):
  a=np.full((512,512,3),127.);t=a+np.linspace(-1.8,1.8,a.size).reshape(a.shape)
  x,_=bounded_quantize(t,a,a);y,_=bounded_quantize(t,a,a);self.assertTrue(np.array_equal(x,y));self.assertTrue(check_bounds(x,a,a))
if __name__=='__main__':unittest.main()
