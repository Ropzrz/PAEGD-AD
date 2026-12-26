"""CPU tests for audit metrics, split isolation, numerical gradients and reports.

The synthetic renderer is explicitly a test double; these tests do not certify
the real PyTorch3D CUDA extension or a trained checkpoint.
"""

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from audit_prn import (directional_gradient_check, reconstruction_metrics,
                       run_checks, select_views, split_indices)


class TinyRenderer(nn.Module):
    def __init__(self):
        super().__init__()
        mask = torch.zeros(1, 12, 16)
        mask[:, 2:10, 3:13] = 1
        self.register_buffer('mask', mask)

    def forward(self, texture, eye, at, return_alpha=False):
        raw = F.interpolate(texture, size=(12, 16), mode='bilinear', align_corners=False) * self.mask
        alpha = self.mask.unsqueeze(0).expand(texture.shape[0], -1, -1, -1)
        return (raw, alpha) if return_alpha else raw


class TinyPRN(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.tensor(0.8))
        self.dropout = nn.Dropout(0.9)

    def forward(self, raw, gray, depth):
        return self.dropout(raw * self.mix + gray * (1 - self.mix))


class TinyDataset:
    def __init__(self):
        ids = ['0000', '0001', '0002', '0003', '3500', '3975']
        self.samples = [
            {'sample_id': sample_id, 'info': {'texture_id': f't{i}', 'position_index': 0,
                                            'camera_distance': 500 + i * 200,
                                            'camera_azimuth': i * 65., 'camera_elevation': i * 7.}}
            for i, sample_id in enumerate(ids)
        ]

    def __getitem__(self, index):
        texture = torch.rand(3, 8, 8, generator=torch.Generator().manual_seed(index))
        renderer = TinyRenderer()
        camera = {'eye': torch.tensor([0., 0., 4.]), 'at': torch.zeros(3)}
        raw = renderer(texture.unsqueeze(0), None, None)[0]
        gray = torch.full_like(raw, 0.2)
        return {'sample_id': self.samples[index]['sample_id'], 'texture_id': f't{index}',
                'position_index': 0, 'camera_params': camera, 'texture': texture,
                'x_ref': raw * 0.8 + gray * 0.2, 'x_gray': gray,
                'x_d': torch.ones(1, 12, 16) * 0.5, 'mask': renderer.mask.clone()}


class WrongDerivative(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.square()

    @staticmethod
    def backward(ctx, grad):
        return 3 * grad  # deliberately wrong at the tested input 0.5


class AuditTests(unittest.TestCase):
    def test_foreground_normalization_and_iou(self):
        target = torch.ones(3, 2, 2)
        mask = torch.tensor([[[1., 0.], [0., 0.]]])
        result = reconstruction_metrics(torch.zeros_like(target), target * 0.5, target, mask, mask)
        self.assertEqual(result['foreground_pixels'], 1)
        self.assertEqual(result['foreground_fraction'], 0.25)
        self.assertEqual(result['raw_foreground_mae'], 1.)
        self.assertEqual(result['prn_foreground_mae'], 0.5)
        self.assertEqual(result['prn_composited_l1'], 0.125)
        self.assertEqual(result['foreground_improvement_fraction'], 0.5)
        self.assertEqual(result['silhouette_iou'], 1.)
        self.assertEqual(result['prn_bias_r'], -0.5)

    def test_empty_and_nonfinite_metrics_rejected(self):
        image = torch.zeros(3, 2, 2)
        mask = torch.zeros(1, 2, 2)
        with self.assertRaisesRegex(ValueError, 'Empty UE'):
            reconstruction_metrics(image, image, image, mask, mask)
        image[0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            reconstruction_metrics(image, image, image, mask + 1, mask + 1)

    def test_split_and_deterministic_diverse_selection(self):
        data = TinyDataset()
        manifest = {'train_texture_ids': ['t0', 't1', 't4'], 'validation_texture_ids': ['t2', 't3', 't5']}
        pools = split_indices(data.samples, manifest)
        self.assertEqual(pools['validation'], [2, 3, 5])
        a = select_views(data.samples, list(range(6)), 4, 2026)
        self.assertEqual(a, select_views(data.samples, list(range(6)), 4, 2026))
        self.assertEqual(len(set(a)), 4)
        self.assertTrue(max(data.samples[i]['info']['camera_distance'] for i in a)
                        - min(data.samples[i]['info']['camera_distance'] for i in a) >= 600)
        with self.assertRaisesRegex(ValueError, 'Requested'):
            select_views(data.samples, [0], 2, 2026)

    def test_leakage_and_split_mismatch_rejected(self):
        data = TinyDataset()
        with self.assertRaisesRegex(ValueError, 'leakage'):
            split_indices(data.samples, {'train_texture_ids': ['t0'], 'validation_texture_ids': ['t0']})
        with self.assertRaisesRegex(ValueError, 'differ'):
            split_indices(data.samples, {'train_texture_ids': ['t0'], 'validation_texture_ids': ['t1']})

    def test_numeric_gradient_detects_correct_wrong_and_zero_derivatives(self):
        base = torch.full((1, 3, 8, 8), 0.5)
        mask = torch.ones(1, 8, 8)
        correct = directional_gradient_check(lambda t: t.square(), base, mask, False)
        self.assertEqual(correct['status'], 'passed')
        self.assertTrue(correct['gradient_nonzero'])
        wrong = directional_gradient_check(WrongDerivative.apply, base, mask, False)
        self.assertEqual(wrong['status'], 'failed')
        zero = directional_gradient_check(lambda t: t * 0, base, mask, False)
        self.assertEqual(zero['status'], 'failed')
        self.assertFalse(zero['gradient_nonzero'])
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            directional_gradient_check(lambda t: t * float('nan'), base, mask, False)

    def test_complete_report_eval_mode_and_frozen_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'split.json'
            manifest.write_text(json.dumps({'train_texture_ids': ['t0', 't1', 't4'],
                                             'validation_texture_ids': ['t2', 't3', 't5']}))
            output = root / 'report'
            output.mkdir()
            args = argparse.Namespace(device='cpu', split_file=manifest, training_samples=1,
                                      validation_samples=2, response_views=1, texture_size=8,
                                      seed=1, known_outliers='3500,3975', gradient_offload=True)
            model, renderer = TinyPRN(), TinyRenderer()
            old = model.mix.detach().clone()
            summary = run_checks(args, TinyDataset(), renderer, model,
                                 {'epoch': 37, 'best_val_loss': 0.01248}, output, {'test_double': True})
            self.assertEqual(summary['status'], 'completed')
            self.assertTrue(summary['technical_checks_passed'])
            self.assertEqual(summary['recommendation'], 'review_images_then_small_attack')
            self.assertFalse(model.training)
            self.assertFalse(model.mix.requires_grad)
            torch.testing.assert_close(model.mix.detach(), old)
            self.assertIsNone(model.mix.grad)
            self.assertEqual(summary['reconstruction']['train']['count'], 1)
            self.assertEqual(summary['reconstruction']['validation']['count'], 2)
            self.assertEqual(len(summary['known_alignment_outliers']), 2)
            self.assertTrue(summary['diagnostic_extra_ids'])
            for name in ('summary.json', 'metrics.csv', 'train_contact_sheet.png', 'validation_contact_sheet.png'):
                self.assertTrue((output / name).is_file(), name)
            saved = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['checkpoint']['epoch'], 37)
            self.assertTrue(saved['visual_review_required'])
            self.assertTrue(list((output / 'responses').glob('*.png')))

    def test_partial_failure_retains_report_and_blocks_recommendation(self):
        class Broken(TinyDataset):
            def __getitem__(self, index):
                sample = super().__getitem__(index)
                sample['mask'].zero_()
                return sample

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'split.json'
            manifest.write_text(json.dumps({'train_texture_ids': ['t0', 't1', 't4'],
                                             'validation_texture_ids': ['t2', 't3', 't5']}))
            output = root / 'report'
            output.mkdir()
            args = argparse.Namespace(device='cpu', split_file=manifest, training_samples=1,
                                      validation_samples=2, response_views=1, texture_size=8,
                                      seed=2026, known_outliers='', gradient_offload=False)
            summary = run_checks(args, Broken(), TinyRenderer(), TinyPRN(), {'epoch': 37}, output, {})
            self.assertEqual(summary['status'], 'completed_with_errors')
            self.assertFalse(summary['technical_checks_passed'])
            self.assertEqual(summary['recommendation'], 'resolve_technical_checks')
            self.assertTrue(summary['errors'])
            self.assertTrue((output / 'summary.json').is_file())


if __name__ == '__main__':
    unittest.main()
