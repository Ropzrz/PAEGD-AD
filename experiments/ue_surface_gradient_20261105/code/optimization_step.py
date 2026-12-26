"""The fixed 960-step shared-texture update used by the stage coordinator."""

import math

import torch
import torch.nn.functional as F

from attack_lit_gray_texture import letterbox_tensor
from objectives import strongest_scores, suppression_loss
from surface_math import anchored_rgb, coded_with_mip_ste, ste_rgb8


TOTAL_STEPS = 960
CHECKPOINTS = (320, 640, 960)
COEFFICIENT_LIMIT = 32 / 255


def scheduled_views(step, ids):
    if len(ids) != 16 or len(set(ids)) != 16 or not 1 <= step <= TOTAL_STEPS:
        raise ValueError('Expected the frozen sixteen-view 960-step schedule')
    offset = (step - 1) % 16
    return ids[offset], ids[(offset + 8) % 16]


def learning_rate(step):
    progress = (step - 1) / (TOTAL_STEPS - 1)
    return (0.25 + 0.75 * (1 + math.cos(math.pi * progress)) / 2) / 255


def rgb_texture(initial, coefficients):
    delta = F.interpolate(coefficients.clamp(-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT),
                          size=(512, 512), mode='bilinear', align_corners=False)
    return ste_rgb8(initial + delta)


def step_update(step, ids, initial, coefficients, optimizer, detector, prior, coded_mips, surfaces, i_state):
    """Run two branch backward passes per view from the same quantized PNG.

    coded_mips must be the actual Oodle decode of rgb_texture at the current
    coefficients. surfaces use their fixed segment anchor and anchor mip.
    i_state is computed once from initial formal detections and raw scores.
    The caller binds every input identity and performs codec/checkpoint IO.
    """
    views = scheduled_views(step, ids)
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = learning_rate(step)
    rows = []
    for sid in views:
        surface = surfaces[sid]
        for domain in ('PRN', 'UE'):
            level = prior.levels[sid] if domain == 'PRN' else surface['resident_level']
            texture = rgb_texture(initial, coefficients)
            coded = coded_with_mip_ste(texture, coded_mips[level], level)
            if domain == 'PRN':
                image = prior.scene(sid, coded)
            else:
                image = anchored_rgb(surface['rgb'], surface['indices'], surface['uv'], coded,
                                     surface['anchor_mip'], surface['gain'])
            scores = strongest_scores(detector(letterbox_tensor(image, 640)), prior.targets[sid])
            baseline = i_state[sid][domain]
            loss = suppression_loss(scores, baseline['scores'], baseline['cleared'])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite objective at {step}/{sid}/{domain}')
            (loss * 0.25).backward()
            rows.append({'sample_id': sid, 'domain': domain, 'resident_level': level,
                         'loss': float(loss.detach()), 'scores_region_vehicle': scores.detach().cpu().tolist()})
            del texture, coded, image, scores, loss
    gradient = coefficients.grad
    if gradient is None or not torch.isfinite(gradient).all():
        raise RuntimeError(f'Invalid coefficient gradient at step {step}')
    norm = float(gradient.norm().detach())
    optimizer.step()
    with torch.no_grad():
        coefficients.clamp_(-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT)
    return {'step': step, 'views': list(views), 'learning_rate': learning_rate(step),
            'gradient_l2': norm, 'rows': rows}
