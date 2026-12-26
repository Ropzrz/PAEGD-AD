"""Local response model at a real UE RGB anchor with frozen visible UVs."""

import torch
import torch.nn.functional as F

from uv_sampling import sample_repeat_uv


def ste_rgb8(value):
    clipped = value.clamp(0, 1)
    quantized = clipped.mul(255).round().div(255)
    return quantized.detach() + (clipped - clipped.detach())


def coded_with_mip_ste(texture, actual_mip, level):
    """Actual decoded Oodle values forward, area reduction in the backward pass."""
    approximation = F.avg_pool2d(texture, 2**level) if level else texture
    if approximation.shape != actual_mip.shape:
        raise ValueError('Actual Oodle mip and STE approximation disagree in shape')
    return actual_mip.detach() + (approximation - approximation.detach())


def sample_visible(texture, uv):
    """Gather editable pixels only. UE V is top-down, repo sampler V is bottom-up."""
    coordinates = torch.stack((uv[:, 0], 1 - uv[:, 1]), dim=-1)
    return sample_repeat_uv(texture, coordinates[None, :, None, None])[0, :, 0, 0]


def anchored_rgb(anchor_rgb, editable_indices, ue_uv, actual_texture, anchor_texture, gain):
    """Compose local color changes at visible editable pixels in detector RGB space.

    All color response parameters, anchors, UVs and indices are fixed. The input
    textures are decoded mip tensors in RGB [0,1], with STE only on the current
    mip. The response is a diagonal local estimate in encoded sRGB coordinates.
    """
    if anchor_rgb.shape[:2] != (1, 3):
        raise ValueError('Expected one BCHW RGB anchor')
    base = anchor_rgb.detach().flatten(2)[0]
    before = sample_visible(anchor_texture.detach(), ue_uv.detach())
    after = sample_visible(actual_texture, ue_uv.detach())
    base_pixels = base[:, editable_indices].T
    updated = base_pixels + (
        ste_rgb8(base_pixels + (after - before) * gain.detach()) - ste_rgb8(base_pixels)
    )
    result = base.index_copy(1, editable_indices, updated.T)
    return result.reshape_as(anchor_rgb)


def fit_diagonal_gain(sample_delta, rendered_delta, *, ridge, valid):
    """Fit a per-channel response across fixed probe pixels, excluding bad support."""
    x = sample_delta[valid].double()
    y = rendered_delta[valid].double()
    if x.ndim != 2 or x.shape[1] != 3 or x.shape != y.shape or len(x) == 0:
        raise ValueError('Missing paired response samples')
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('Nonfinite response sample')
    energy = x.square().sum(dim=0)
    raw = (x * y).sum(dim=0) / (energy + ridge * len(x))
    gain = raw.clamp(0, 2).float()
    return gain, {'sample_count': len(x), 'energy': energy.tolist(), 'unclipped_gain': raw.tolist()}
