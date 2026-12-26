"""Make a view-specific UV/RGB review panel, then bind actual human/agent reviews."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from freeze_inputs import SHARED, STAGE, checked, load, sha
from verify_visible_uv_linear import decode_aux, verify


def inputs(sid):
    frozen = load(STAGE / 'input_freeze.json')
    assert sid in frozen['optimization_ids']
    camera = load(SHARED / 'input_cache_20261102_023042_UTC/manifest.json')['cameras'][sid]
    geometry = Path(camera['geometry'])
    checked(geometry, camera['geometry_sha256'])
    source = load(SHARED / 'data/source_review_and_split.json')['groups']
    row = next(row for rows in source.values() for row in rows if row['sample_id'] == sid)
    mask = Path(row['inputs']['target_mask']['path'])
    checked(mask, row['inputs']['target_mask']['sha256'])
    anchor = frozen['reused_opt_I_anchors'].get(sid)
    if anchor is not None:
        rgb = Path(anchor['native_png'])
        checked(rgb, anchor['native_png_sha256'])
    else:
        production = load(STAGE / 'initial_I_1636_production/production_receipt.json')
        assert production['sample_id'] == sid and production['texture_sha256'] == frozen['initial_texture']['png_sha256']
        rgb = Path(production['png'])
        checked(rgb, production['png_sha256'])
    return geometry, mask, rgb


def panel(sid, receipt, output):
    geometry, mask, rgb = inputs(sid)
    result = verify(receipt, geometry, mask, rgb, output)
    frame, = load(receipt)['outputs']
    visible, uv, slot = decode_aux(frame['file'])
    with Image.open(rgb) as im:
        image = im.convert('RGB')
    with Image.open(mask) as im:
        target = np.asarray(im.convert('L')) >= 128
    ys, xs = np.where(target)
    box = (max(0, int(xs.min()) - 20), max(0, int(ys.min()) - 20),
           min(1920, int(xs.max()) + 21), min(1080, int(ys.max()) + 21))
    overlay = np.asarray(image).copy()
    overlay[visible] = np.rint(overlay[visible] * .58 + np.array([25, 215, 115]) * .42).astype(np.uint8)
    raster = np.zeros_like(overlay)
    raster[visible, :2] = np.rint(uv[visible] * 255).astype(np.uint8)
    raster[visible, 2] = np.where(slot[visible] == 0, 64, 191).astype(np.uint8)
    panel = Image.new('RGB', (1280, 790), 'white')
    draw = ImageDraw.Draw(panel)
    draw.text((5, 5), f'{sid} production I full frame', fill='black')
    draw.text((645, 5), 'Visible edit support overlay', fill='black')
    draw.text((5, 400), 'Production I vehicle region', fill='black')
    draw.text((645, 400), 'UE UV in R/G and slot 0/3 in B', fill='black')
    panel.paste(image.resize((640, 360)), (0, 30))
    panel.paste(Image.fromarray(overlay).resize((640, 360)), (640, 30))
    for data, x in ((image, 0), (Image.fromarray(raster), 640)):
        crop = data.crop(box)
        crop.thumbnail((640, 360), resample=Image.Resampling.NEAREST)
        panel.paste(crop, (x, 430))
    path = output / 'review_panel.png'
    panel.save(path)
    (output / 'panel_source.json').write_text(json.dumps({'sample_id': sid, 'panel': str(path),
        'panel_sha256': sha(path), 'numeric_QA_sha256': sha(output / 'numeric_QA.json'),
        'exr_sha256': frame['sha256'], 'production_rgb_sha256': sha(rgb), 'numeric_passed': result['passed']}, indent=2))
    return result['passed']


def record(folder, note):
    manifest = load(folder / 'panel_source.json')
    assert manifest['numeric_passed'] and note.strip()
    checked(manifest['panel'], manifest['panel_sha256'])
    checked(folder / 'numeric_QA.json', manifest['numeric_QA_sha256'])
    result = {**manifest, 'actual_full_frame_and_ROI_review_passed': True, 'note': note}
    with (folder / 'actual_visual_review.json').open('x') as out:
        json.dump(result, out, indent=2)


def freeze(folders):
    frozen = load(STAGE / 'input_freeze.json')
    result = {}
    for folder in folders:
        review = folder / 'actual_visual_review.json'
        row = load(review)
        checked(row['panel'], row['panel_sha256'])
        checked(folder / 'numeric_QA.json', row['numeric_QA_sha256'])
        numeric = load(folder / 'numeric_QA.json')
        assert row['actual_full_frame_and_ROI_review_passed'] and numeric['passed']
        sid = row['sample_id']
        assert sid not in result
        surface = folder / 'visible_surface.npz'
        checked(surface, numeric['visible_surface_sha256'])
        result[sid] = {'path': str(surface), 'sha256': sha(surface),
                       'numeric_QA_sha256': row['numeric_QA_sha256'], 'actual_review_sha256': sha(review),
                       'production_rgb_sha256': row['production_rgb_sha256']}
    assert set(result) == set(frozen['optimization_ids'])
    with (STAGE / 'visible_uv_freeze.json').open('x') as out:
        json.dump({'ids': frozen['optimization_ids'], 'surfaces': result,
                   'all16_numeric_and_visual_QA_passed': True, 'input_freeze_sha256': sha(STAGE / 'input_freeze.json'),
                   'source_sha256': sha(__file__)}, out, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('panel')
    create.add_argument('--sid', required=True)
    create.add_argument('--receipt', type=Path, required=True)
    create.add_argument('--output', type=Path, required=True)
    view = commands.add_parser('record-actual-review')
    view.add_argument('--folder', type=Path, required=True)
    view.add_argument('--note', required=True)
    bind = commands.add_parser('freeze')
    bind.add_argument('--folders', type=Path, nargs=16, required=True)
    args = parser.parse_args()
    if args.command == 'panel':
        raise SystemExit(0 if panel(args.sid, args.receipt, args.output) else 1)
    if args.command == 'record-actual-review':
        record(args.folder, args.note)
    else:
        freeze(args.folders)
