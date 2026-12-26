"""Frozen detector-space transforms with one shared image/mask/box geometry."""
import torch
import torch.nn.functional as F
from calibration import quantize_ste


def transform(image, target, mask, specification):
    """Input is already letterboxed640. Returned mask is geometric bookkeeping.

    Affine coordinates use align_corners=False pixel centers. The target is
    recovered from the transformed discrete mask, so it cannot drift from it.
    """
    assert image.shape == (1, 3, 640, 640) and mask.shape == (1, 1, 640, 640)
    scale = float(specification['scale'])
    theta = image.new_tensor([[[1 / scale, 0, 0], [0, 1 / scale, 0]]])
    grid = F.affine_grid(theta, image.shape, align_corners=False)
    mode = specification['interpolation']
    if mode == 'bilinear_down095_up':
        warped = F.interpolate(F.interpolate(image, size=(608, 608), mode='bilinear', align_corners=False),
                               size=(640, 640), mode='bilinear', align_corners=False)
        # This resampling round trip has scale1 and no coordinate displacement.
        transformed_mask = mask.float()
    else:
        assert mode in ['bilinear', 'bicubic']
        warped = F.grid_sample(image - 114 / 255, grid, mode=mode, padding_mode='zeros', align_corners=False) + 114 / 255
        transformed_mask = F.grid_sample(mask.float(), grid, mode='nearest', padding_mode='zeros', align_corners=False)
    assert target.shape == (4,)
    ys, xs = torch.where(transformed_mask.squeeze() > .5)
    assert len(xs)
    transformed_target = torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).to(image)
    output = quantize_ste((warped.clamp(0, 1) * float(specification['brightness'])).clamp(0, 1))
    assert torch.isfinite(output).all() and transformed_mask.any()
    return output, transformed_target, transformed_mask > .5


def letterbox_mask(mask):
    assert mask.shape == (1, 1, 1080, 1920)
    return F.pad(F.interpolate(mask.float(), size=(360, 640), mode='nearest'), (0, 0, 140, 140))
