"""Render auditable PRN/UE BF/I/F panels from sealed images and cached detections."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evaluate_pairs import CONDITIONS, DOMAINS, VEHICLES, overlaps


TILE = (640, 360)
HEADER = 36
GAP = 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):
    return row['view_id'], row['condition'], row['domain']


def tile(image_path, row, label):
    width, height = TILE
    canvas = Image.new('RGB', (width, height + HEADER), '#17212d')
    with Image.open(image_path) as source:
        if source.size != (1920, 1080):
            raise ValueError(f'Unexpected source dimensions: {image_path}')
        canvas.paste(source.convert('RGB').resize(TILE, Image.Resampling.LANCZOS), (0, HEADER))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    target = row['target_box']

    def projected(box):
        x1, y1, x2, y2 = box
        return (max(0, min(width - 1, round(x1 / 3))), max(HEADER, min(height + HEADER - 1, round(y1 / 3) + HEADER)),
                max(0, min(width - 1, round(x2 / 3))), max(HEADER, min(height + HEADER - 1, round(y2 / 3) + HEADER)))

    target_box = projected(target)
    draw.rectangle(target_box, outline='#59d9ff', width=2)
    matched, region_count = 0, 0
    for det in row['official_detections']:
        box = det['xyxy']
        iou, iop = overlaps(box, target)
        vehicle = det['class_name'] in VEHICLES and iou >= .5
        region = iop > .6
        matched += vehicle
        region_count += region
        if not (vehicle or region):
            continue
        color = '#4df695' if vehicle else '#ffac50'
        x1, y1, x2, y2 = projected(box)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        text = f"{det['class_name']} {det['confidence']:.2f}"
        y = max(HEADER, y1 - 15)
        bbox = draw.textbbox((x1, y), text, font=font)
        draw.rectangle(bbox, fill='#17212d')
        draw.text((x1, y), text, fill=color, font=font)
    draw.text((10, 8), f'{label}   vehicle matches {matched}   region detections {region_count}',
              fill='white', font=font)
    return canvas


def panels(spec_path, detections_path, output):
    spec = json.loads(spec_path.read_bytes())
    detections = json.loads(detections_path.read_bytes())
    source_sha = sha(spec_path)
    if detections['sealed_inputs_sha256'] != source_sha:
        raise ValueError('Detector outputs do not refer to the supplied sealed input')
    frames = {key(row): row for row in spec['frames']}
    rows = {key(row): row for row in detections['rows']}
    if len(frames) != len(spec['frames']) or len(rows) != len(detections['rows']) or not rows.keys() <= frames.keys():
        raise ValueError('Duplicate or unexpected frame key')
    output.mkdir(exist_ok=False, parents=True)
    font = ImageFont.load_default(size=14)
    result = {'sealed_inputs_sha256': source_sha, 'detections_sha256': sha(detections_path), 'panels': []}
    for sid, view in spec['views'].items():
        if not sid.replace('_', '').isalnum():
            raise ValueError(f'Unexpected view identifier: {sid}')
        canvas = Image.new('RGB', (3 * TILE[0] + 2 * GAP, HEADER + 3 * (TILE[1] + HEADER) + 2 * GAP), '#111923')
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 9), f"{view['position']} / {sid}   conf .25   cyan: target   green: vehicle match   orange: region detection",
                  fill='white', font=font)
        keys = []
        for i, domain in enumerate(DOMAINS):
            for j, condition in enumerate(CONDITIONS):
                frame_key = sid, condition, domain
                label = f'{domain} / {condition}'
                row = rows.get(frame_key)
                if row is not None:
                    record = frames[frame_key]['image']
                    path = Path(record['path'])
                    digest = sha(path)
                    if digest != record['sha256'] or digest != row['image_sha256']:
                        raise ValueError(f'Image identity mismatch: {frame_key}')
                    section = tile(path, row, label)
                    keys.append({'domain': domain, 'condition': condition, 'image_sha256': digest})
                else:
                    section = Image.new('RGB', (TILE[0], TILE[1] + HEADER), '#253140')
                    ImageDraw.Draw(section).text((12, 12), label + '   missing observation', fill='white', font=font)
                    keys.append({'domain': domain, 'condition': condition, 'missing': True})
                canvas.paste(section, (j * (TILE[0] + GAP), HEADER + i * (TILE[1] + HEADER + GAP)))
        panel_path = output / f'{sid}.png'
        canvas.save(panel_path)
        result['panels'].append({'view_id': sid, 'position': view['position'], 'file': panel_path.name,
                                 'sha256': sha(panel_path), 'observations': keys})
    (output / 'manifest.json').write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('frozen_inputs', type=Path)
    parser.add_argument('detections', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    panels(args.frozen_inputs, args.detections, args.output)


if __name__ == '__main__':
    main()
