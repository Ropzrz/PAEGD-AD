"""Shared surface-gradient objective and deterministic checkpoint ranking."""

import torch

from attack_losses import box_overlap


def strongest_scores(raw, target):
    """Differentiable scores on the selected raw candidates, with fixed geometry gates."""
    prediction = raw[0] if isinstance(raw, (list, tuple)) else raw
    rows = prediction[0].T
    xy = rows[:, :2]
    half = rows[:, 2:4] / 2
    boxes = torch.cat((xy - half, xy + half), dim=-1)
    iop, iou = box_overlap(boxes.detach(), target)
    zero = rows[:, 4:].sum() * 0
    region = rows[iop > 0.6, 4:]
    vehicle = rows[iou >= 0.5][:, [4 + 2, 4 + 5, 4 + 7]]
    return torch.stack((region.max() if region.numel() else zero,
                        vehicle.max() if vehicle.numel() else zero))


def suppression_loss(scores, i_scores, i_cleared):
    """Region first, plus vehicle suppression and retention of observed I clears."""
    weights = scores.new_tensor([1.0, 0.5])
    ordinary = torch.relu(scores - 0.20)
    retention_limit = torch.minimum(i_scores.detach() + 0.02, scores.new_full((2,), 0.23))
    keep = torch.relu(scores - retention_limit) * i_cleared.detach()
    return ((ordinary + keep) * weights).sum()


def present(row, kind):
    if row is None:
        raise ValueError('Checkpoint ranking requires the fixed complete development rows')
    if kind == 'vehicle':
        return row['matched']['vehicle'] >= 0.25
    if kind == 'region':
        return bool(row['region']['detections'])
    raise ValueError(f'Unknown endpoint {kind}')


def rank_checkpoint(ids, baselines, proxy, native, step):
    """Rank three fixed checkpoints using one fresh UE draw per development view.

    BF and I baselines have two historical native repeats. The I-clear cohort
    is a subset of the BF-detected cohort for the corresponding endpoint.
    """
    if step not in (320, 640, 960):
        raise ValueError('Checkpoint step outside fixed schedule')
    if set(proxy) != set(ids) or set(native) != set(ids):
        raise ValueError('Missing or unexpected development view')
    endpoints = {}
    for kind in ('region', 'vehicle'):
        eligible = []
        old = []
        current = []
        for sid in ids:
            source = baselines[sid]
            if all(present(row, kind) for row in source['BF']):
                eligible.append(sid)
                if all(not present(row, kind) for row in source['I']):
                    old.append(sid)
                if not present(proxy[sid], kind) and not present(native[sid], kind):
                    current.append(sid)
        retained = [sid for sid in old if sid in current]
        endpoints[kind] = {'eligible': eligible, 'I_clear': old, 'candidate_clear': current,
                           'retained': retained, 'added': [sid for sid in current if sid not in old],
                           'lost': [sid for sid in old if sid not in current]}
    rank = tuple(-len(endpoints[kind][field]) for field in ('candidate_clear', 'retained')
                 for kind in ('region', 'vehicle')) + (step,)
    return rank, endpoints
