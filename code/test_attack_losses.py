import unittest
import torch

from attack_losses import (all_class_iop_loss, box_overlap, convolutional_smooth_loss,
                           letterbox_target, mask_target_box, region_detections)
from attack_texture_smoke import letterbox_tensor, vehicle_score


class AttackLossTests(unittest.TestCase):
    def test_inner_box_has_high_iop_low_iou_and_all_classes_receive_gradients(self):
        p = torch.zeros(1, 84, 3, dtype=torch.double)
        p[0, :4] = torch.tensor([[5., 5., 20.], [5., 5., 20.], [2., 10., 2.], [2., 10., 2.]])
        p[0, 4+57, 0] = .9  # couch inside the truck: vehicle-only loss ignores it
        p[0, 4+7, 1] = .2
        p[0, 4+57, 2] = .99  # background box must not be suppressed
        p.requires_grad_()
        cls, iou, maximum, niop, niou = all_class_iop_loss(p, torch.tensor([0.,0.,10.,10.]))
        self.assertEqual((niop, niou), (2, 1))
        self.assertAlmostEqual(float(cls.detach()), -__import__('math').log(.1)-__import__('math').log(.8))
        self.assertAlmostEqual(float(iou.detach()), 1.)
        self.assertAlmostEqual(float(maximum.detach()), .9)
        cls.backward()
        self.assertGreater(float(p.grad[0, 61, 0]), 0.)
        self.assertEqual(float(p.grad[0, 61, 2]), 0.)
        self.assertAlmostEqual(float(vehicle_score(p, 80, [2,5,7]).detach()), .2)

    def test_overlap_and_zero_area_are_finite(self):
        boxes = torch.tensor([[4.,4.,6.,6.], [1.,1.,1.,1.]])
        iop, iou = box_overlap(boxes, torch.tensor([0.,0.,10.,10.]))
        self.assertTrue(torch.allclose(iop, torch.tensor([1.,0.])))
        self.assertTrue(torch.allclose(iou, torch.tensor([.04,0.])))

    def test_no_selected_boxes_keep_zero_differentiable_class_loss(self):
        p = torch.zeros(1,84,1,requires_grad=True)
        cls, iou, maximum, niop, niou = all_class_iop_loss(p, torch.tensor([1.,1.,3.,3.]))
        self.assertEqual((niop, niou), (0,0))
        (cls+iou+maximum).backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_smoothness_matches_explicit_periodic_neighbors(self):
        torch.manual_seed(2)
        x = torch.rand(1,3,4,5,dtype=torch.double,requires_grad=True)
        squared = sum((x-torch.roll(x,(dy,dx),(-2,-1))).square().sum(1,keepdim=True)
                      for dy in (-1,0,1) for dx in (-1,0,1))
        expected = (torch.sqrt(squared+1e-12)-1e-6).mean()
        self.assertTrue(torch.allclose(convolutional_smooth_loss(x), expected))
        self.assertTrue(torch.autograd.gradcheck(convolutional_smooth_loss, (x,), eps=1e-6, atol=1e-5))
        uniform = torch.full((1,3,4,5),.5,requires_grad=True)
        loss = convolutional_smooth_loss(uniform)
        self.assertEqual(float(loss.detach()), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(uniform.grad).all())

    def test_mask_box_and_letterbox_are_in_same_coordinates(self):
        mask = torch.zeros(1,108,192)
        mask[:,30:60,50:100] = 1
        box = mask_target_box(mask)
        target = letterbox_target(box, (108,192), 64)
        self.assertTrue(torch.allclose(target, torch.tensor([50/3,24.,100/3,34.])))
        self.assertEqual(letterbox_tensor(mask[None].expand(-1,3,-1,-1),64).shape, (1,3,64,64))

    def test_metrics_include_inner_false_objects_exclude_traffic_light(self):
        detections = [dict(xyxy=[0,0,10,10],class_name='couch',confidence=.92),
                      dict(xyxy=[4,4,6,6],class_name='teddy bear',confidence=.63),
                      dict(xyxy=[20,20,22,22],class_name='traffic light',confidence=.5)]
        result = region_detections(detections,[0,0,10,10])
        self.assertEqual(result['count'],2)
        self.assertEqual(result['max_confidence'],.92)
        self.assertFalse(result['no_region_detections'])


if __name__ == '__main__':
    unittest.main()
