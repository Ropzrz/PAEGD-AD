import unittest,copy
from common import OPT,CFG,metric_key,select,lr
from attack_stats import *
def row(p=.8,region=1,vehicle=.8,loss=10):return {'max_all_candidate':p,'loss':loss,'region':{'count':region},'matched':{'vehicle':vehicle}}
class Contracts(unittest.TestCase):
 def setUp(self):self.I={s:row() for s in OPT};self.C={str(k):{s:row() for s in OPT} for k in [240,480,960]}
 def test_region_disappearance_precedes_loss(self):
  self.C['240'][OPT[0]]=row(.8,0);self.C['960']={s:row(.01,1,loss=.001) for s in OPT};self.assertEqual(select(self.C,self.I)[0],'240')
 def test_initial_miss_not_new_success(self):
  self.I[OPT[0]]=row(region=0);self.C['240'][OPT[0]]=row(region=0);self.assertEqual(metric_key(self.C['240'],self.I,240)[0],0)
 def test_worst_view_before_mean_loss(self):
  self.C['240']={s:row(.2,loss=100) for s in OPT};self.C['480']={s:row(.01,loss=.001) for s in OPT};self.C['480'][OPT[0]]=row(.21,loss=.001);self.assertEqual(select(self.C,self.I)[0],'240')
 def test_fixed_tie_earlier_checkpoint(self):self.assertEqual(select(self.C,self.I)[0],'240')
 def test_vehicle_misclassification_not_region_clear(self):
  self.assertTrue(proxy_success(row(),row(region=1,vehicle=0),'vehicle'));self.assertFalse(proxy_success(row(),row(region=1,vehicle=0),'region'))
 def test_one_lucky_repeat_not_confirmed(self):self.assertFalse(confirmed([row(),row()],[row(region=0),row(region=1)],'region'))
 def test_initial_repeat_miss_excluded(self):self.assertFalse(confirmed([row(region=0),row()],[row(region=0),row(region=0)],'region'))
 def test_empty_proxy_success_denominator(self):
  s=OPT[0];v=summarize([s],{s:{'I':row(),'F':row()}},{s:{'I':[row(),row()],'F':[row(),row()]}});self.assertIsNone(v['region']['proxy_to_UE_retention'])
 def test_proxy_success_UE_initial_miss_not_called_migration_gap(self):
  s=OPT[0];v=summarize([s],{s:{'I':row(),'F':row(region=0)}},{s:{'I':[row(region=0),row(region=0)],'F':[row(region=0),row(region=0)]}})['region'];self.assertEqual(v['proxy_success_UE_initial_ineligible'],[s]);self.assertEqual(v['proxy_success_UE_eligible_but_not_confirmed'],[]);self.assertIsNone(v['retention_conditioned_on_UE_initial_eligible'])
 def test_forward_exact_and_backward_only_approximation(self):
  import torch
  import torch.nn.functional as F
  t=torch.rand(1,3,8,8,requires_grad=True);p=F.avg_pool2d(t,4);coded=torch.rand_like(p);x=coded+(p-p.detach());self.assertTrue(torch.equal(x.detach(),coded));x.sum().backward();self.assertTrue(torch.equal(t.grad,torch.full_like(t,1/16)))
 def test_unique_schedule_and_budget(self):
  self.assertEqual(lr(1),.006);self.assertAlmostEqual(lr(960),.0006);self.assertTrue(all(lr(k)>=lr(k+1) for k in range(1,960)));self.assertEqual(CFG['codec_requests'],963);self.assertEqual(sum(v for k,v in CFG['UE_budget'].items() if k!='total'),78)
if __name__=='__main__':unittest.main()
