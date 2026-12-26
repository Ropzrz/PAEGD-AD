"""Fixed full-frame and mask-ROI pairs; unique module name avoids parent shadowing."""
from stage_common import *
import numpy as np
from PIL import Image, ImageDraw


def panels(folder, ids, pairs):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    output = []
    for offset in range(0, len(ids), 3):
        chunk = ids[offset:offset + 3]
        canvas = Image.new('RGB', (1280, 1020), 'white')
        draw = ImageDraw.Draw(canvas)
        for row, sid in enumerate(chunk):
            assert len(pairs[sid]) == 2
            maskfile = Path(SPLIT['rows'][sid]['mask'])
            assert sha(maskfile) == SPLIT['rows'][sid]['mask_sha256']
            with Image.open(maskfile) as image:
                ys, xs = np.where(np.array(image.convert('L')) > 127)
            assert len(xs)
            box = (max(0, int(xs.min()) - 20), max(0, int(ys.min()) - 20),
                   min(1920, int(xs.max()) + 21), min(1080, int(ys.max()) + 21))
            for col, (label, filename) in enumerate(pairs[sid]):
                with Image.open(filename) as image:
                    image = image.convert('RGB')
                    assert image.size == (1920, 1080)
                    canvas.paste(image.resize((480, 270)), (col * 640, row * 340 + 25))
                    crop = image.crop(box)
                    crop.thumbnail((155, 270))
                    canvas.paste(crop, (col * 640 + 480, row * 340 + 25))
                draw.text((col * 640 + 8, row * 340 + 5), sid + ' ' + label, fill='black')
        file = folder / ('panel_%02d.png' % (offset // 3))
        canvas.save(file)
        output.append({'panel': str(file), 'sha256': sha(file), 'ids': list(chunk),
                       'source_images': {sid: [{'label': label, 'png': str(path), 'sha256': sha(path)}
                                               for label, path in pairs[sid]] for sid in chunk}})
    save(folder / 'panels.json', {'status': 'pending_actual_visual_review', 'panels': output,
                                  'source_sha256': sha(__file__)})
    return output
