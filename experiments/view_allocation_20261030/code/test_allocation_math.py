import unittest
import numpy as np
from allocation_math import aggregate
class Tests(unittest.TestCase):
 def g(self,values):return {k:np.full((512,512,3),v) for k,v in zip(('3365','2128','1636'),values)}
 def test_original_sum(self):
  x,r=aggregate(self.g([100,1,.01]),False);self.assertTrue(np.allclose(x,(100+1+.01)/3));self.assertEqual(set(r['scales'].values()),{1.})
 def test_caps_and_floor(self):
  _,r=aggregate(self.g([100,1,1e-5]),True);self.assertEqual(r['scales']['3365'],1/64);self.assertEqual(r['scales']['1636'],8.)
  with self.assertRaises(ValueError):aggregate(self.g([1,1,1e-8]),True)
 def test_median_and_no_direction_change(self):
  x,r=aggregate(self.g([3,1,.25]),True);self.assertTrue(np.allclose(x,1));self.assertAlmostEqual(sum(r['aggregate_projection_shares'].values()),1)
 def test_invalid_or_cancellation(self):
  with self.assertRaises(ValueError):aggregate(self.g([np.nan,1,1]),True)
  with self.assertRaises(ValueError):aggregate(self.g([1,1,-2]),False)
if __name__=='__main__':unittest.main()
