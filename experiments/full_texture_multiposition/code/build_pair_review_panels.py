"""Create per-view native frames and vehicle crops for manual visual inspection."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument('capture', type=Path)
ap.add_argument('output', type=Path)
args = ap.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
for view in ('0486', '2499', '2643', '3216', '3410'):
    frames = sorted(args.capture.glob(f'train_new_{view}_*/images/*/gray.0000.png'))
    assert len(frames) == 7, (view, len(frames))
    canvas = Image.new('RGB', (1280, 7 * 380), 'white')
    draw = ImageDraw.Draw(canvas)
    for n, path in enumerate(frames):
        image = Image.open(path).convert('RGB')
        assert image.size == (1920, 1080)
        image.thumbnail((640, 360))
        y = n * 380
        canvas.paste(image, (0, y + 20))
        # Full-size center crop retains fine structure for the truck in these planned views.
        original = Image.open(path).convert('RGB')
        crop = original.crop((400, 200, 1520, 850))
        crop.thumbnail((640, 360))
        canvas.paste(crop, (640, y + 20))
        draw.text((5, y + 2), path.parents[2].name, fill='black')
    canvas.save(args.output / f'{view}.png')
