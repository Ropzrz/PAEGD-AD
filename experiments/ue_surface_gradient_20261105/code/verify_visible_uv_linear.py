"""Decode a UE UV receipt and compare it to an independent camera raster."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import cv2
import numpy as np
from PIL import Image
import torch

from freeze_inputs import checked, sha


def circular_error(a, b):
    return np.abs(np.remainder(a - b + 0.5, 1.0) - 0.5)


LINEAR_TRANSPORT_SCALE = 0.18 ** (-1.0 / 2.2)


def decode_aux(path):
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.shape[:2] != (1080, 1920) or pixels.shape[2] not in (3, 4):
        raise ValueError('Expected one full-resolution RGB(A) linear EXR')
    blue, green, red = (pixels[:, :, i] / LINEAR_TRANSPORT_SCALE for i in range(3))
    code = np.stack((red, green), axis=-1)
    slot0 = np.abs(blue - 3.125) <= 0.004
    slot3 = np.abs(blue - 6.25) <= 0.008
    visible = (slot0 | slot3) & np.isfinite(code).all(axis=-1)
    visible &= ((code >= 0.124) & (code <= 0.876)).all(axis=-1)
    uv = np.remainder((code - 0.125) / 0.75, 1.0).astype(np.float32)
    slot = np.where(slot0, 0, 3).astype(np.int8)
    return visible, uv, slot


def verify(receipt_path, geometry_path, reference_path, rgb_path, output):
    receipt = json.loads(receipt_path.read_text())
    assert receipt['status'] == 'captured_aux_pending_alignment_QA'
    frame, = receipt['outputs']
    checked(frame['file'], frame['sha256'])
    visible, uv, slot = decode_aux(frame['file'])
    geometry = torch.load(geometry_path, map_location='cpu', weights_only=True)
    projected = geometry['region'].squeeze().numpy() > 0.5
    reference_uv = geometry['uv'].numpy()[0, :, :, 0, :].copy()
    reference_uv[..., 1] = 1 - reference_uv[..., 1]
    with Image.open(reference_path) as im:
        mask = np.asarray(im.convert('L')) >= 128
    with Image.open(rgb_path) as im:
        assert im.size == (1920, 1080)
    kernel = np.ones((5, 5), dtype=np.uint8)
    margin = cv2.dilate(projected.astype(np.uint8), kernel).astype(bool)
    interior = cv2.erode(projected.astype(np.uint8), kernel).astype(bool)
    overlap = visible & projected
    fit = cv2.erode(overlap.astype(np.uint8), kernel).astype(bool)
    if not fit.any() or not interior.any():
        raise ValueError('No surface interior was observed')
    precision = float((visible & margin).sum() / visible.sum())
    coverage = float((visible & interior).sum() / interior.sum())
    outside_target = int((visible & ~cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)).sum())
    errors = circular_error(uv[fit], reference_uv[fit])
    median = np.median(errors, axis=0).tolist()
    p95 = np.percentile(errors, 95, axis=0).tolist()
    # Exclude uncertain boundaries from gradients, including foreground edges.
    safe = fit & mask
    slots = {str(i): int((safe & (slot == i)).sum()) for i in (0, 3)}
    adjacent = safe[:, 1:] & safe[:, :-1] & (slot[:, 1:] == slot[:, :-1])
    raw_gap = np.abs(uv[:, 1:] - uv[:, :-1])
    wrap = adjacent & (raw_gap > 0.5).any(axis=-1)
    seam = circular_error(uv[:, 1:][wrap], uv[:, :-1][wrap])
    passed = (precision >= 0.99 and coverage >= 0.8 and outside_target <= 0.005 * visible.sum()
              and max(median) <= 0.01 and max(p95) <= 0.05 and safe.sum() > 0)
    output.mkdir(exist_ok=False)
    data = output / 'visible_surface.npz'
    np.savez_compressed(data, indices=np.flatnonzero(safe).astype(np.int32), uv=uv[safe], slot=slot[safe])
    report = {'status': 'numeric_UV_QA_passed_pending_actual_visual_and_probe_QA' if passed else 'numeric_UV_QA_failed',
              'passed': bool(passed), 'visible_pixels': int(visible.sum()), 'gradient_pixels': int(safe.sum()),
              'slot_counts': slots, 'visible_precision_with_2px_margin': precision,
              'projected_interior_coverage': coverage, 'outside_original_target_2px_margin': outside_target,
              'circular_median_UV_error': median, 'circular_p95_UV_error': p95,
              'repeat_boundary_pairs': int(wrap.sum()),
              'median_wrapped_seam_error': np.median(seam, axis=0).tolist() if len(seam) else None,
              'exr_sha256': frame['sha256'], 'visible_surface_sha256': sha(data),
              'transport_scale_removed': LINEAR_TRANSPORT_SCALE,
              'inputs': {str(p): sha(p) for p in (receipt_path, geometry_path, reference_path, rgb_path)},
              'visual_review_complete': False, 'production_response_verified': False}
    (output / 'numeric_QA.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('receipt', 'geometry', 'mask', 'rgb', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.receipt, args.geometry, args.mask, args.rgb, args.output)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
