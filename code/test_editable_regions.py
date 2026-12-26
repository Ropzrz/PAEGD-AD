"""Material proof, occlusion, fixed-output and gradient invariants.

CPU tensor tests exercise the region contract, not real UE rendering.
The optional PyTorch3D test runs the actual mesh rasterizer when available.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from editable_regions import (compose_editable, editable_mask, masked_mae,
                              restricted_input, verified_face_slots, visible_regions)
from adapt_prn_regions import edge_mae
from adapt_prn_regions import train_small
from adapt_prn_regions import apply_geometry_screen
from test_audit_prn import TinyDataset, TinyPRN, TinyRenderer


ROOT = Path(__file__).resolve().parent
if ROOT.name == 'code' and (ROOT.parent/'project.py').is_file():
    ROOT = ROOT.parent


class TinyMaterialRenderer(TinyRenderer):
    def forward(self, texture, eye, at, return_alpha=False, return_regions=False):
        raw, alpha = super().forward(texture, eye, at, return_alpha=True)
        if not return_regions:
            return (raw, alpha) if return_alpha else raw
        editable = alpha.clone(); editable[..., 2:5, 3:6] = 0
        return raw, {'alpha': alpha, 'editable_mask': editable}


class RegionTests(unittest.TestCase):
    def test_geometry_screen_uses_whole_frozen_subset_without_replacement(self):
        ids = {'train':[0,1], 'validation':[2,3], 'monitored':[4]}
        plan = {'indices':ids,'sample_ids':{k:[str(i) for i in v] for k,v in ids.items()},
                'checkpoint_sha256':'c','obj_sha256':'o','mapping_sha256':'m','split_sha256':'s',
                'dataset_metadata_sha256':{str(i):str(i) for i in range(5)}}
        rows = [{'index':i,'sample_id':str(i),'silhouette_iou':.4 if i==1 else .99,
                 'editable_pixels':10,'accepted':i!=1} for i in range(5)]
        report = {'status':'completed','errors':[],'source_plan_identity':plan,
                  'min_iou':.9,'samples':rows,'excluded_sample_ids':['1']}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'geometry.json';path.write_text(json.dumps(report))
            filtered=apply_geometry_screen(plan,path)
            self.assertEqual(filtered['indices']['train'],[0])
            self.assertEqual(filtered['planned_indices']['train'],[0,1])
            self.assertEqual(plan['indices']['train'],[0,1])
            self.assertTrue(filtered['geometry_screen']['no_replacement'])
            report['samples'][1]['accepted']=True;path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'contradicts'):
                apply_geometry_screen(plan,path)
            report['samples'][1]['accepted']=False
            report['status']='running';path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'finish'):
                apply_geometry_screen(plan,path)
            report['status']='completed';report['min_iou']=.5;path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'at least'):
                apply_geometry_screen(plan,path)

    def test_packed_batch_ids_and_occluding_fixed_material(self):
        slots = torch.tensor([0, 2, 3, 4])
        ids = torch.tensor([[[[0], [1], [-1]], [[2], [3], [1]]],
                            [[[4], [5], [-1]], [[6], [7], [5]]]])
        regions = visible_regions(ids, slots, [0, 3])
        expected = torch.tensor([[[[1., 0., 0.], [1., 0., 0.]]]]).expand(2, -1, -1, -1)
        self.assertTrue(torch.equal(regions['editable_mask'], expected))
        self.assertEqual(regions['slot_map'][0, 0, 1, 1], 4)
        self.assertEqual(regions['slot_map'][0, 0, 0, 2], -1)

    def test_occluded_or_background_ue_pixels_not_editable(self):
        render = torch.ones(1, 1, 2, 3)
        ue = torch.tensor([[[[1., 0., 1.], [1., 0., 1.]]]])
        result = editable_mask(render, ue)
        self.assertTrue(torch.equal(result, ue.bool()))
        with self.assertRaises(ValueError):
            editable_mask(render, ue[:, :, :1])

    def test_global_network_cannot_change_fixed_output_or_backprop_through_fixed_input(self):
        raw = torch.rand(1, 3, 4, 5, requires_grad=True)
        ref = torch.rand_like(raw, requires_grad=True)
        mask = torch.zeros(1, 1, 4, 5, dtype=torch.bool); mask[:, :, 1:3, 1:4] = True
        alpha = torch.ones_like(mask); alpha[:, :, 0] = False
        inp = restricted_input(raw, ref, mask, alpha)
        # Nonlocal prediction deliberately allows every output to depend on every input.
        pred = inp + inp.mean()
        output = compose_editable(pred, ref, mask)
        replacement = compose_editable(pred+5, ref, mask)
        fixed = (~mask).expand_as(output)
        self.assertTrue(torch.equal(output[fixed], ref[fixed]))
        self.assertTrue(torch.equal(output[fixed], replacement[fixed]))
        output.sum().backward()
        self.assertIsNone(ref.grad)
        self.assertEqual(float(raw.grad[fixed].abs().max()), 0.)
        self.assertGreater(float(raw.grad[mask.expand_as(raw)].abs().max()), 0.)
        self.assertEqual(float(inp[:, :, 0].abs().max()), 0.)

    def test_foreground_error_does_not_dilute_with_background(self):
        target = torch.zeros(1, 3, 4, 5)
        pred = torch.ones_like(target)
        mask = torch.zeros(1, 1, 4, 5, dtype=torch.bool); mask[:, :, 1, 2] = True
        self.assertEqual(float(masked_mae(pred, target, mask)), 1.)
        with self.assertRaisesRegex(ValueError, 'Empty'):
            masked_mae(pred, target, mask & False)

    def test_edge_metric_excludes_region_boundary(self):
        mask = torch.zeros(1, 1, 4, 5, dtype=torch.bool); mask[:, :, 1:3, 1:4] = True
        pred = mask.float().expand(1, 3, 4, 5)
        self.assertEqual(float(edge_mae(pred, torch.zeros_like(pred), mask)), 0.)
        pred = pred.clone(); pred[:, :, 2, 2] = 2
        self.assertGreater(float(edge_mae(pred, torch.zeros_like(pred), mask)), 0.)

    def test_actual_obj_face_mapping_and_tamper_rejection(self):
        obj = ROOT/'Truck/Truck.obj'; path = ROOT/'material_alignment/verified_mapping.json'
        slots, mapping = verified_face_slots(obj, path)
        self.assertEqual(slots.numel(), 49691)
        self.assertEqual(int(((slots == 0) | (slots == 3)).sum()), 15514)
        with self.assertRaisesRegex(ValueError, 'face order'):
            verified_face_slots(obj, path, torch.zeros(49691, 3, dtype=torch.long))
        with tempfile.TemporaryDirectory() as temp:
            changed = Path(temp)/'wrong.obj'; changed.write_bytes(obj.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError, 'hash'):
                verified_face_slots(changed, path)
            wrong = Path(temp)/'wrong.json'
            mapping['materials'][0]['editable'] = False
            wrong.write_text(json.dumps(mapping))
            with self.assertRaisesRegex(ValueError, 'Inconsistent'):
                verified_face_slots(obj, wrong)

    def test_two_epoch_adaptation_writes_baseline_best_and_frozen_parts(self):
        # End-to-end control-flow test with explicit synthetic renderer/data.
        # It checks optimization/checkpoint selection, not real trained quality.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = TinyPRN().eval(); model.mix.data.fill_(.3)
            source = root/'source.pt'
            torch.save({'model_state_dict': model.state_dict()}, source)
            (root/'plan.json').write_text('{}')
            plan = {'indices': {'train': [0, 1], 'validation': [2, 3], 'monitored': [0]},
                    'mapping_sha256': 'test', 'obj_sha256': 'test', 'checkpoint_sha256': 'test'}
            args = SimpleNamespace(output_dir=root, epochs=2, lr=.05, edge_weight=.1,
                                   accumulation_steps=2, seed=2026, gradient_offload=False, checkpoint=source)
            with patch('adapt_prn_regions.PRN', TinyPRN):
                train_small(args, model, TinyMaterialRenderer(), TinyDataset(), plan, torch.device('cpu'))
            report = json.loads((root/'summary.json').read_text())
            self.assertEqual(report['status'], 'completed')
            self.assertEqual(report['best_epoch'], 2)
            self.assertLess(report['best_validation_editable_mae'], report['baseline_validation']['mean_editable_mae'])
            self.assertEqual(report['best_validation']['max_fixed_output_error'], 0.)
            self.assertEqual(report['post_adaptation_response']['gradient']['status'], 'passed')
            self.assertTrue((root/'best_monitored/contact_sheet.png').is_file())
            self.assertAlmostEqual(float(torch.load(source, weights_only=True)['model_state_dict']['mix']), .3)


@unittest.skipUnless(importlib.util.find_spec('pytorch3d'), 'PyTorch3D not installed locally; server preflight required')
class RealRasterizerTests(unittest.TestCase):
    def test_actual_mesh_masks_match_raw_silhouette_and_fixed_pixels(self):
        from dataset import TACODataset
        from renderer import DifferentiableRenderer
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        sample = TACODataset(ROOT/'MovieRenders', ROOT/'images', ue_units_per_obj_unit=100.)[4386]
        renderer = DifferentiableRenderer(str(ROOT/'Truck/Truck.obj'), device=device, image_size=(180, 320),
            ue_units_per_obj_unit=100., uv_mode='repeat', material_mapping=ROOT/'material_alignment/verified_mapping.json')
        tex = sample['texture'][None].to(device).requires_grad_(True)
        eye, at = [sample['camera_params'][k][None].to(device) for k in ('eye', 'at')]
        raw, regions = renderer(tex, eye, at, return_regions=True)
        legacy_raw, alpha = renderer(tex, eye, at, return_alpha=True)
        torch.testing.assert_close(raw, legacy_raw, rtol=0, atol=1e-6)
        # SoftPhong blending gives alpha==.5 to exact silhouette-edge samples.
        # A valid nearest face still exists there; the material mask must keep it.
        # Permit ONLY these exact half-coverage ties, not arbitrary mask drift.
        mismatch = (alpha > .5) != (regions['alpha'] > .5)
        self.assertTrue(torch.all((~mismatch) | ((alpha == .5) & (regions['alpha'] == 1))))
        self.assertTrue(torch.all(regions['editable_mask'] <= regions['alpha']))
        ref = torch.ones_like(raw)*.3
        inp = restricted_input(raw, ref, regions['editable_mask'].bool(), regions['alpha'])
        scene = compose_editable(inp+inp.mean(), ref, regions['editable_mask'].bool())
        fixed = ~regions['editable_mask'].bool().expand_as(scene)
        self.assertEqual(float((scene[fixed]-ref[fixed]).abs().max()), 0.)
        scene.mean().backward()
        self.assertTrue(torch.isfinite(tex.grad).all())
        self.assertGreater(float(tex.grad.norm()), 0.)


if __name__ == '__main__':
    unittest.main()
