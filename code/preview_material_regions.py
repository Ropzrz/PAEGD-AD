"""CPU z-buffer material preview, independent of PyTorch3D (diagnostic only).

Uses the verified triangles and the same calibrated camera convention. Training
and attacks must use PyTorch3D's own nearest-face mask, not these PNGs.
"""
import argparse
import json
from pathlib import Path
import time

import torch
import numpy as np
from PIL import Image

from audit_prn import crop_box, panel_image, tensor_image, write_json
from dataset import TACODataset
from editable_regions import verified_face_slots
from material_alignment import read_obj


def raster_slots(vertices, polygons, slots, eye, at, size):
    height, width = size
    # OBJ -> PyTorch3D world, and PyTorch3D +X-left camera -> screen.
    world = vertices[:, [2, 1, 0]] * [-1., 1., 1.]
    forward = at - eye; forward /= np.linalg.norm(forward)
    left = np.cross(np.array([0., 1., 0.]), forward); left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    view = (world - eye) @ np.stack([left, up, forward], axis=1)
    focal = width / 2  # calibrated horizontal FOV = 90 degrees
    safe_z = np.maximum(view[:, 2], 1e-8)
    xy = np.column_stack((width / 2 - focal * view[:, 0] / safe_z,
                          height / 2 - focal * view[:, 1] / safe_z))
    depth = np.full((height, width), np.inf)
    output = np.full((height, width), -1, dtype=np.int16)
    clipped = 0
    for ids, slot in zip(polygons, slots):
        if np.any(view[ids, 2] <= .01):
            clipped += 1
            continue
        a, b, c = xy[ids]
        x0, y0 = np.maximum(np.floor(np.min([a, b, c], axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(np.max([a, b, c], axis=0)).astype(int), [width - 1, height - 1])
        if x1 < x0 or y1 < y0:
            continue
        denom = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(denom) < 1e-12:
            continue
        yy, xx = np.mgrid[y0:y1+1, x0:x1+1]; xx = xx + .5; yy = yy + .5
        w0 = ((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/denom
        w1 = ((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/denom
        w2 = 1-w0-w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        z = 1 / np.maximum(w0/view[ids[0], 2]+w1/view[ids[1], 2]+w2/view[ids[2], 2], 1e-12)
        old = depth[y0:y1+1, x0:x1+1]
        update = inside & (z < old)
        old[update] = z[update]
        output[y0:y1+1, x0:x1+1][update] = slot
    if clipped:
        raise ValueError(f'{clipped} near-plane clipped triangles; diagnostic requires another view')
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--movie-dir', default='MovieRenders')
    p.add_argument('--texture-dir', default='images')
    p.add_argument('--obj', default='Truck/Truck.obj')
    p.add_argument('--mapping', default='material_alignment/verified_mapping.json')
    p.add_argument('--indices', default='4386,3941,4455')
    p.add_argument('--output-dir', default='material_alignment/cpu_preview')
    args = p.parse_args()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=False)
    slots, mapping = verified_face_slots(args.obj, args.mapping)
    vertices, polygons, _ = read_obj(args.obj)
    dataset = TACODataset(args.movie_dir, args.texture_dir, ue_units_per_obj_unit=100)
    palette = np.array([[255, 80, 80], [90, 120, 255], [150, 150, 150], [255, 180, 30], [50, 210, 230]], np.uint8)
    rows = []
    for index in map(int, args.indices.split(',')):
        started = time.time(); sample = dataset[index]
        slot_map = raster_slots(vertices, polygons, slots.numpy(), sample['camera_params']['eye'].numpy(),
                                sample['camera_params']['at'].numpy(), sample['x_ref'].shape[-2:])
        visible = slot_map >= 0
        gt = sample['mask'][0].numpy() > .5
        editable = np.isin(slot_map, mapping['editable_ue_slots']) & gt
        rgb = np.asarray(tensor_image(sample['x_ref']))
        colors = np.zeros_like(rgb); colors[visible] = palette[slot_map[visible]]
        overlay = rgb.copy(); overlay[editable] = (.55*rgb[editable]+.45*np.array([255, 90, 30])).astype(np.uint8)
        fixed = rgb.copy(); fixed[editable] = 0
        box = crop_box(sample['mask'], sample['mask'])
        panels = [Image.fromarray(v).crop(box) for v in (rgb, colors, overlay, fixed)]
        panel_image(panels, ['UE reference', 'Visible material IDs', 'Orange = editable body/box', 'Fixed pixels retained'],
                    (420, 360)).save(output / f"{sample['sample_id']}_regions.png")
        Image.fromarray((editable*255).astype(np.uint8)).save(output / f"{sample['sample_id']}_editable.png")
        np.savez_compressed(output / f"{sample['sample_id']}_slots.npz", slot_map=slot_map)
        row = {'sample_id': sample['sample_id'], 'silhouette_iou': float((visible & gt).sum()/(visible | gt).sum()),
               'editable_pixels': int(editable.sum()), 'visible_pixels': int(visible.sum()),
               'slot_pixels': {str(i): int((slot_map == i).sum()) for i in range(5)}, 'seconds': time.time()-started}
        rows.append(row); print(json.dumps(row), flush=True)
    write_json(output / 'summary.json', {'status': 'completed', 'method': 'Independent CPU perspective z-buffer; not a PyTorch3D CUDA test',
               'mapping_obj_sha256': mapping['obj_sha256'], 'samples': rows,
               'limitations': 'Opaque closest-face visibility; reference RGB preserves glass rather than modelling refraction or changed reflections.'})


if __name__ == '__main__':
    main()
