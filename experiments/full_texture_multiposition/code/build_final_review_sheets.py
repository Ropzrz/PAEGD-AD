"""Build pre-detection BF/I/F technical review panels from render receipts."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from plan_final_production import read, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    parser.add_argument('proxy_frames', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--view', action='append', help='Render panels only for these view IDs')
    args = parser.parse_args()
    queue = read(args.queue)
    queue_sha = sha(args.queue)
    textures = queue['selected_textures']
    view_ids = dict.fromkeys(job['view_id'] for job in queue['queue'])
    if args.view and not set(args.view) <= set(view_ids):
        parser.error('Unknown view ID')
    selected = set(args.view or view_ids)
    frames = {}
    for frame in read(args.proxy_frames)['frames']:
        sid, condition = frame['view_id'], frame['condition']
        assert sid in view_ids and frame['domain'] == 'PRN'
        assert frame['texture_sha256'] == textures[condition]['png_sha256']
        key = (sid, condition, 'PRN')
        assert key not in frames
        frames[key] = frame['image']
    for job in queue['queue']:
        sid, condition, repeat = job['view_id'], job['condition'], job['repeat']
        if sid not in selected:
            continue
        path = Path(job['plan']).parent / 'production_receipt.json'
        if not path.is_file():
            continue
        frame = read(path)
        domain = f'UE{repeat}'
        assert (frame['view_id'], frame['condition'], frame['domain']) == (sid, condition, domain)
        assert frame['queue_sha256'] == queue_sha and frame['plan_sha256'] == job['plan_sha256']
        assert frame['texture_sha256'] == textures[condition]['png_sha256']
        frames[sid, condition, domain] = {'path': frame['png'], 'sha256': frame['sha256']}

    args.output.mkdir()
    for sid in view_ids:
        if sid not in selected:
            continue
        sheet = Image.new('RGB', (1920, 1155), 'white')
        draw = ImageDraw.Draw(sheet)
        for row, domain in enumerate(('PRN', 'UE1', 'UE2')):
            for col, condition in enumerate(('BF', 'I', 'F')):
                x, y = col * 640, row * 385
                image = frames.get((sid, condition, domain))
                label = f'{sid}  {domain}  {condition}'
                if image is None:
                    draw.text((x + 5, y + 6), f'{label}  pending', fill='black')
                    continue
                assert sha(image['path']) == image['sha256']
                with Image.open(image['path']) as rgb:
                    assert rgb.size == (1920, 1080)
                    sheet.paste(rgb.resize((640, 360), Image.Resampling.LANCZOS), (x, y + 25))
                draw.text((x + 5, y + 6), f"{label}  {image['sha256'][:12]}", fill='black')
        sheet.save(args.output / f'{sid}.jpg', quality=94)
    print(f'{len(selected)} technical review panels generated')


if __name__ == '__main__':
    main()
