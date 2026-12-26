"""Create review sheets from hash-verified production anchor frames."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    parser.add_argument('output', type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--neutral-plans', type=Path,
                        help='Pair each step-zero anchor with its neutral witness')
    source.add_argument('--initial-anchors', type=Path,
                        help='Pair each refreshed anchor with its sealed initial I image')
    args = parser.parse_args()
    queue = json.loads(args.queue.read_bytes())
    assert queue['kind'] == 'training_anchors'
    if args.neutral_plans and queue['step'] != 0:
        parser.error('--neutral-plans requires a step-zero input queue')
    initial = None
    if args.initial_anchors:
        initial = json.loads(args.initial_anchors.read_bytes())
        if queue['step'] == 0 or initial['step'] != 0:
            parser.error('--initial-anchors requires a refresh queue and step-zero anchor manifest')
        assert initial['execution_sha256'] == queue['inputs_sha256']
        assert set(initial['sources']) == {job['view_id'] for job in queue['queue']}
    queue_sha = sha(args.queue)
    rows = []
    for job in queue['queue']:
        receipt = Path(job['plan']).parent / 'production_receipt.json'
        if not receipt.is_file():
            continue
        frame = json.loads(receipt.read_bytes())
        assert frame['queue_sha256'] == queue_sha
        assert frame['view_id'] == job['view_id'] and frame['plan_sha256'] == job['plan_sha256']
        assert sha(frame['png']) == frame['sha256']
        if args.neutral_plans:
            neutral_folder = args.neutral_plans / frame['view_id']
            witness = neutral_folder / 'witness_receipt.json'
            if not witness.is_file():
                witness = neutral_folder / 'batch_receipt.json'
            neutral = json.loads(witness.read_bytes())
            assert neutral['view_id'] == frame['view_id']
            assert neutral['camera_location_cm'] == frame['camera_location_cm']
            assert sha(neutral['png']) == neutral['sha256']
            rows.append(({**neutral, 'condition': 'neutral'}, sha(witness)))
        if initial:
            before = initial['sources'][frame['view_id']]
            assert sha(before['png']) == before['png_sha256']
            rows.append(({**before, 'view_id': frame['view_id'], 'condition': 'I'}, before['png_sha256']))
        rows.append((frame, sha(receipt)))
    if not rows:
        parser.error('No production frames are ready')
    args.output.mkdir()
    for offset in range(0, len(rows), 6):
        sheet = Image.new('RGB', (1600, 1425), 'white')
        draw = ImageDraw.Draw(sheet)
        for index, (frame, digest) in enumerate(rows[offset:offset + 6]):
            x, y = index % 2 * 800, index // 2 * 475
            with Image.open(frame['png']) as image:
                image.thumbnail((800, 450), Image.Resampling.LANCZOS)
                sheet.paste(image, (x, y + 25))
            draw.text((x + 5, y + 5), f"{frame['view_id']}  {frame['condition']}  {digest[:12]}", fill='black')
        sheet.save(args.output / f'sheet_{offset // 6:02d}.jpg', quality=94)
    anchor_count = len(rows) // 2 if args.neutral_plans or initial else len(rows)
    print(f'{anchor_count}/{len(queue["queue"])} anchors prepared for review')


if __name__ == '__main__':
    main()
