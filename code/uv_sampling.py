"""Differentiable periodic UV sampling independent of PyTorch3D imports."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_repeat_uv(maps: torch.Tensor, pixel_uvs: torch.Tensor) -> torch.Tensor:
    """Sample BCHW maps at NHWK2 interpolated UVs; return NHWKC.

    UV origin is bottom-left. UVs must be interpolated in their original,
    unwrapped space BEFORE calling this function. Circular one-pixel padding
    gives periodic bilinear filtering at tile boundaries without allocating
    a large tiled atlas. align_corners=False follows texel-center sampling.
    """
    if maps.ndim != 4 or pixel_uvs.ndim != 5 or pixel_uvs.shape[-1] != 2:
        raise ValueError('Expected maps BCHW and pixel_uvs NHWK2')
    if maps.shape[0] != pixel_uvs.shape[0] or min(maps.shape) < 1:
        raise ValueError('Empty maps or incompatible batch sizes')
    if maps.device != pixel_uvs.device or maps.dtype != pixel_uvs.dtype:
        raise ValueError('Maps and UVs must share device and floating dtype')
    if not maps.is_floating_point():
        raise ValueError('Maps and UVs must be floating point')
    n, channels, h, w = maps.shape
    _, ho, wo, layers, _ = pixel_uvs.shape
    wrapped = torch.remainder(pixel_uvs, 1.0)
    x = 2 * (wrapped[..., 0] * w + 1) / (w + 2) - 1
    y = 2 * ((1 - wrapped[..., 1]) * h + 1) / (h + 2) - 1
    grid = torch.stack((x, y), dim=-1).reshape(n, ho, wo * layers, 2)
    padded = F.pad(maps, (1, 1, 1, 1), mode='circular')
    values = F.grid_sample(padded, grid, mode='bilinear', padding_mode='border', align_corners=False)
    return values.reshape(n, channels, ho, wo, layers).permute(0, 2, 3, 4, 1)
