"""Show actual neutral RGB, vehicle stencil, depth and proxy silhouette for review."""
import argparse
import json
from pathlib import Path


def render(context_path, output, uv_surface=None):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    from bind_original_training import checked

    row = json.loads(context_path.read_bytes())
    paths = {}
    for key, source in row['inputs'].items():
        checked(source['path'], source['sha256'])
        paths[key] = source['path']
    checked(row['geometry'], row['geometry_sha256'])
    geo = torch.load(row['geometry'], map_location='cpu', weights_only=True)
    with Image.open(paths['gray']) as source:
        rgb = source.convert('RGB')
    with Image.open(paths['target_mask']) as source:
        stencil = np.asarray(source.convert('L')) >= 128
    with Image.open(paths['depth']) as source:
        depth = source.convert('L')
    alpha = geo['alpha'].squeeze().numpy() > .5
    edit = geo['region'].squeeze().numpy() > .5
    assert stencil.shape == alpha.shape == edit.shape == (1080, 1920)
    overlay = np.asarray(rgb).copy()
    for mask, color in ((stencil & ~alpha, [255, 60, 50]), (alpha & ~stencil, [255, 210, 45]),
                        (edit, [40, 220, 255])):
        overlay[mask] = np.round(.52 * overlay[mask] + .48 * np.asarray(color)).astype('uint8')
    tiles = [
        ('Production neutral RGB', rgb),
        ('Geometry overlay: red = stencil only, yellow = proxy only, cyan = editable', Image.fromarray(overlay)),
        ('Actual vehicle stencil', Image.fromarray(stencil.astype('uint8') * 255)),
        ('Actual scene depth, original JPEG encoding', depth),
    ]
    if uv_surface is not None:
        with np.load(uv_surface, allow_pickle=False) as data:
            indices, uv, slot = data['indices'], data['uv'], data['slot']
        raster = np.zeros((1080 * 1920, 3), dtype=np.uint8)
        raster[indices, :2] = np.round(uv * 255).astype('uint8')
        raster[indices, 2] = np.where(slot == 0, 64, 191).astype('uint8')
        ys, xs = np.where(stencil)
        bounds = (max(0, int(xs.min()) - 20), max(0, int(ys.min()) - 20),
                  min(1920, int(xs.max()) + 21), min(1080, int(ys.max()) + 21))
        tiles.extend((('Vehicle RGB crop', rgb.crop(bounds)),
                      ('UE safe UV: U/V in R/G, slots 0/3 in B',
                       Image.fromarray(raster.reshape(1080, 1920, 3)).crop(bounds))))
    canvas = Image.new('RGB', (1600, 32 + 472 * (len(tiles) // 2)), '#171f2a')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    draw.text((10, 9), f"{row['sample_id']} / {row['role']}   silhouette IoU {row['geometry_iou']:.4f}",
              font=font, fill='white')
    for index, (label, image) in enumerate(tiles):
        x = (index % 2) * 800
        y = 32 + (index // 2) * 472
        draw.text((x + 10, y + 4), label, font=font, fill='white')
        image = image.copy()
        image.thumbnail((800, 450), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y + 20))
    with output.open('xb') as file:
        canvas.save(file, format='PNG')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('context', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--uv-surface', type=Path)
    args = parser.parse_args()
    render(args.context, args.output, args.uv_surface)
