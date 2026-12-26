"""One full-RGB update with a shared objective and optional UE surface branch."""
import math

import torch

from attack_lit_gray_texture import letterbox_tensor
from objectives import strongest_scores, suppression_loss
from surface_math import anchored_rgb, coded_with_mip_ste, ste_rgb8


TOTAL_STEPS = 4000
CHECKPOINTS = (1000, 2000, 3000, 4000)


def texture_png_tensor(rgb):
    """The source PNG contains a directly optimized RGB texture."""
    return ste_rgb8(rgb)


def update(step, views, rgb, optimizer, detector, prior, coded_mips, initial_scores,
           *, route, surfaces=None):
    """Use the same views on both routes. Only B adds gradients on anchored views."""
    if route not in ('A', 'B') or not 1 <= step <= TOTAL_STEPS or not views:
        raise ValueError('Invalid route, step or empty view batch')
    if route == 'B' and surfaces is None:
        raise ValueError('Route B requires its frozen anchor bank')
    progress = (step - 1) / (TOTAL_STEPS - 1)
    rate = (0.25 + 0.75 * (1 + math.cos(math.pi * progress)) / 2) * 2 / 255
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = rate
    rows = []
    for sid in views:
        surface = surfaces.get(sid) if route == 'B' else None
        domains = ('PRN', 'UE') if surface is not None else ('PRN',)
        for domain in domains:
            level = prior.levels[sid] if domain == 'PRN' else surface['resident_level']
            coded = coded_with_mip_ste(texture_png_tensor(rgb), coded_mips[level], level)
            if domain == 'PRN':
                image = prior.scene(sid, coded)
            else:
                image = anchored_rgb(surface['rgb'], surface['indices'], surface['uv'],
                                     coded, surface['anchor_mip'], surface['gain'])
            scores = strongest_scores(detector(letterbox_tensor(image, 640)), prior.targets[sid])
            baseline = initial_scores[sid][domain]
            loss = suppression_loss(scores, baseline['scores'], baseline['cleared'])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss: {step}/{sid}/{domain}')
            (loss / (len(views) * len(domains))).backward()
            rows.append({'view': sid, 'domain': domain, 'mip': level,
                         'loss': float(loss.detach()), 'scores': scores.detach().tolist()})
            del coded, image, scores, loss
    if rgb.grad is None or not torch.isfinite(rgb.grad).all():
        raise RuntimeError(f'Invalid full texture gradient: {step}')
    norm = float(rgb.grad.norm())
    optimizer.step()
    with torch.no_grad():
        rgb.clamp_(0, 1)
    return {'step': step, 'route': route, 'learning_rate': rate,
            'gradient_l2': norm, 'evaluations': rows}
