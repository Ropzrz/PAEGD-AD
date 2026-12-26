"""UV regression tests; real PyTorch3D fragment integration runs when installed."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from check_uv_mapping import inspect_obj_uv
from uv_sampling import sample_repeat_uv


class RepeatSamplerTests(unittest.TestCase):
    def test_texel_centers_and_vertical_orientation(self):
        maps = torch.tensor([[[[1., 3.], [7., 9.]]]])
        uv = torch.tensor([[[[[0.25, 0.75]], [[0.75, 0.75]]],
                            [[[0.25, 0.25]], [[0.75, 0.25]]]]])
        sampled = sample_repeat_uv(maps, uv).squeeze(3).permute(0, 3, 1, 2)
        torch.testing.assert_close(sampled, maps)

    def test_positive_negative_tiles_and_bilinear_seams(self):
        maps = torch.tensor([[[[1., 3.], [7., 9.]]]])
        points = [[0., .75], [1., .75], [2., .75], [-1., .75],
                  [-.25, .75], [.75, .75], [1.25, -.25], [.25, .75]]
        uv = torch.tensor(points).view(1, 1, len(points), 1, 2)
        actual = sample_repeat_uv(maps, uv).flatten()
        torch.testing.assert_close(actual, torch.tensor([2., 2., 2., 2., 3., 3., 1., 1.]))

    def test_batch_and_multiple_fragment_layers(self):
        maps = torch.tensor([[[[1., 3.], [7., 9.]]], [[[10., 30.], [70., 90.]]]])
        uv = torch.tensor([.25, .75, .75, .25]).view(1, 1, 1, 2, 2).expand(2, -1, -1, -1, -1)
        result = sample_repeat_uv(maps, uv)
        self.assertEqual(tuple(result.shape), (2, 1, 1, 2, 1))
        torch.testing.assert_close(result.flatten(), torch.tensor([1., 9., 10., 90.]))

    def test_wrapping_after_uv_interpolation_preserves_tile_crossings(self):
        maps = torch.linspace(0, 1, 4).view(1, 1, 1, 4).expand(1, 1, 4, 4).clone()
        vertices = torch.tensor([[.9, .625], [1.3, .625], [1.3, .625]])
        bary = torch.tensor([.5, .5, 0.])
        correct_uv = (vertices * bary[:, None]).sum(0).view(1, 1, 1, 1, 2)
        incorrect_uv = (vertices.remainder(1) * bary[:, None]).sum(0).view(1, 1, 1, 1, 2)
        correct = sample_repeat_uv(maps, correct_uv).item()
        incorrect = sample_repeat_uv(maps, incorrect_uv).item()
        self.assertAlmostEqual(correct, .1, places=5)
        self.assertGreater(abs(correct - incorrect), .3)

    def test_texture_and_uv_gradients_against_finite_difference(self):
        maps = torch.rand(1, 3, 3, 4, dtype=torch.double, requires_grad=True)
        uv = torch.tensor([1.17, -.27, 2.39, .36], dtype=torch.double).view(1, 1, 2, 1, 2).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(sample_repeat_uv, (maps, uv), eps=1e-6, atol=1e-5, rtol=1e-3))

    def test_obj_statistics_identify_collapsed_material(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.obj'
            path.write_text('vt 1.1 0.2\nvt 1.5 0.4\nvt 1.9 0.8\nusemtl roof\nf 1/1 2/2 3/3\n')
            result = inspect_obj_uv(path)
            self.assertEqual(result['outside_unit_square_fraction'], 1.)
            self.assertEqual(result['materials']['roof']['u_collapsed_by_clamping_face_fraction'], 1.)


@unittest.skipUnless(importlib.util.find_spec('pytorch3d') is not None, 'PyTorch3D is not installed locally')
class PyTorch3DIntegrationTests(unittest.TestCase):
    def test_fragment_sampling_clone_extend_and_texture_gradient(self):
        from renderer import RepeatingTexturesUV
        maps = torch.rand(1, 4, 4, 3, requires_grad=True)
        faces = torch.tensor([[[0, 1, 2]]])
        vertices = torch.tensor([[[.9, .625], [1.3, .625], [1.3, .8]]])
        texture = RepeatingTexturesUV(maps=maps, faces_uvs=faces, verts_uvs=vertices, align_corners=False)
        fragments = SimpleNamespace(pix_to_face=torch.tensor([[[[0], [-1]]]]),
                                    bary_coords=torch.tensor([[[[[.5, .5, 0.]], [[0., 0., 0.]]]]]))
        texels = texture.sample_textures(fragments)
        expected_uv = torch.tensor([1.1, .625]).view(1, 1, 1, 1, 2)
        expected = sample_repeat_uv(maps.permute(0, 3, 1, 2), expected_uv)
        torch.testing.assert_close(texels[:, :, :1], expected)
        self.assertEqual(float(texels[:, :, 1:].abs().sum()), 0.)
        texels.sum().backward()
        self.assertTrue(torch.isfinite(maps.grad).all())
        self.assertGreater(float(maps.grad.abs().sum()), 0.)
        self.assertIsInstance(texture.clone(), RepeatingTexturesUV)
        self.assertIsInstance(texture.extend(2), RepeatingTexturesUV)


if __name__ == '__main__':
    unittest.main()
