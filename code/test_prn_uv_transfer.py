"""CPU regression checks for frozen-checkpoint UV input comparison."""

import unittest

import torch

from compare_prn_uv import compare_sample
from test_audit_prn import TinyDataset, TinyPRN, TinyRenderer


class ShiftedTextureRenderer(TinyRenderer):
    def forward(self, texture, eye, at, return_alpha=False):
        return super().forward(texture.roll(1, dims=-1), eye, at, return_alpha)


class ChangedSilhouetteRenderer(TinyRenderer):
    def forward(self, texture, eye, at, return_alpha=False):
        raw, alpha = super().forward(texture, eye, at, True)
        return (raw, alpha * 0) if return_alpha else raw


class TransferTests(unittest.TestCase):
    def test_identical_inputs_match_and_freeze_model(self):
        model = TinyPRN()
        before = model.mix.detach().clone()
        metrics, images, alpha = compare_sample(TinyDataset()[0],
            {'legacy_clamp': TinyRenderer(), 'repeat': TinyRenderer()}, model, torch.device('cpu'))
        self.assertEqual(metrics['repeat'], metrics['legacy_clamp'])
        self.assertEqual(tuple(images['repeat'][0].shape), (3, 12, 16))
        self.assertEqual(tuple(alpha.shape), (1, 12, 16))
        self.assertFalse(model.training)
        self.assertFalse(model.mix.requires_grad)
        self.assertIsNone(model.mix.grad)
        torch.testing.assert_close(before, model.mix.detach())

    def test_mapping_change_is_measured_not_assumed_to_improve_prn(self):
        metrics, images, alpha = compare_sample(TinyDataset()[0],
            {'legacy_clamp': TinyRenderer(), 'repeat': ShiftedTextureRenderer()}, TinyPRN(), torch.device('cpu'))
        self.assertLess(metrics['legacy_clamp']['prn_foreground_mae'], 1e-6)
        self.assertGreater(metrics['repeat']['prn_foreground_mae'], .01)
        self.assertEqual(metrics['repeat']['silhouette_iou'], metrics['legacy_clamp']['silhouette_iou'])

    def test_uv_comparison_rejects_changed_geometry(self):
        with self.assertRaisesRegex(ValueError, 'changes silhouette'):
            compare_sample(TinyDataset()[0], {'legacy_clamp': TinyRenderer(), 'repeat': ChangedSilhouetteRenderer()},
                           TinyPRN(), torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
