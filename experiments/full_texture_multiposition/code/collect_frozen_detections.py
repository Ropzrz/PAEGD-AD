"""Extract the two frozen detection streams from sealed BF/I/F images."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from evaluate_pairs import ADR_CONF, CONDITIONS, DOMAINS, LOW_CONF, NMS_IOU, evaluate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(record):
    path = Path(record['path'])
    if sha(path) != record['sha256']:
        raise ValueError(f'Source hash mismatch: {path}')
    return path


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('frozen_inputs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    from PIL import Image
    import numpy as np
    import torch
    from ultralytics import YOLO, __version__

    source_sha = sha(args.frozen_inputs)
    spec = json.loads(args.frozen_inputs.read_bytes())
    assert spec['independent_QA_frozen_before_attack_access'] and spec['selection_frozen']
    assert spec['role'] == 'final_heldout_only'
    selection = json.loads(checked(spec['selection_receipt']).read_bytes())
    assert selection['F_png_sha256'] == spec['textures']['F']['sha256']
    for texture in CONDITIONS:
        checked(spec['textures'][texture])
    weights = checked(spec['detector'])
    assert __version__ == '8.4.183'
    torch.set_num_threads(4)
    detector = YOLO(str(weights))
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'detector_worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cases = set()
    frozen = spec['views']
    assert all(view['visual_and_numeric_QA_passed'] for view in frozen.values())
    for view in frozen.values():
        checked(view['mask'])
    rows = []
    for frame in spec['frames']:
        key = (frame['view_id'], frame['condition'], frame['domain'])
        sid, condition, domain = key
        assert sid in frozen and condition in CONDITIONS and domain in DOMAINS and key not in cases
        cases.add(key)
        assert frame['texture_sha256'] == spec['textures'][condition]['sha256']
        image_path = checked(frame['image'])
        receipt = args.output / ('frame_' + hashlib.sha256(json.dumps(key).encode()).hexdigest() + '.json')
        if receipt.exists():
            row = json.loads(receipt.read_bytes())
            assert row['sealed_inputs_sha256'] == source_sha and row['image_sha256'] == frame['image']['sha256']
            rows.append(row)
            continue
        with Image.open(frozen[sid]['mask']['path']) as mask:
            y, x = np.where(np.asarray(mask.convert('L')) >= 128)
            assert mask.size == (1920, 1080) and len(x)
            target = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
        with Image.open(image_path) as source:
            assert source.size == (1920, 1080)
            image = source.convert('RGB')
        row = {'view_id': sid, 'condition': condition, 'domain': domain, 'target_box': target,
               'sealed_inputs_sha256': source_sha, 'image_sha256': frame['image']['sha256']}
        for name, confidence in (('official_detections', ADR_CONF), ('low_conf_detections', LOW_CONF)):
            result, = detector.predict(source=image, imgsz=640, rect=False, conf=confidence,
                                       iou=NMS_IOU, device='cpu', verbose=False)
            boxes = result.boxes
            row[name] = [{'xyxy': xy, 'confidence': score, 'class_name': result.names[int(label)]}
                         for xy, score, label in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())]
        write(receipt, row)
        rows.append(row)
    data = {'confidence_contract': {'formal_conf': ADR_CONF, 'low_conf': LOW_CONF, 'nms_iou': NMS_IOU},
            'frozen_views': {sid: view['position'] for sid, view in frozen.items()},
            'sealed_inputs_sha256': source_sha, 'rows': rows}
    write(args.output / 'detections.json', data)
    write(args.output / 'evaluation.json', {**evaluate(data), 'sealed_inputs_sha256': source_sha})


if __name__ == '__main__':
    main()
