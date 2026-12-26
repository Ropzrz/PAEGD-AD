"""Score I on the reviewed original training cohort, one view at a time."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def load(path):
    return json.loads(Path(path).read_bytes())


def query():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    return {uid: (int(index), int(free), int(util))
            for index, uid, free, util in csv.reader(raw.splitlines(), skipinitialspace=True)}


def admit():
    while True:
        before = query()
        time.sleep(5)
        choices = [(util, -free, index, uid) for uid, (index, free, util) in query().items()
                   if free >= 6000 and before[uid][1] >= 6000]
        if choices:
            util, negative_free, index, uid = min(choices)
            return {'uuid': uid, 'index': index, 'free_mib': -negative_free, 'utilization': util}
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    e = args.root / 'experiments'
    stage = e / 'full_texture_multiposition'
    surface = e / 'ue_surface_gradient_20261105'
    loop = e / 'prn_ue_loop_20261103'
    sys.path[:0] = [str(surface / 'code'), str(loop / 'code'), str(args.root / 'code')]
    gpu = admit()
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    import numpy as np
    from PIL import Image
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.nms import non_max_suppression
    from a78_prior_execution import A78Prior
    from attack_lit_gray_texture import letterbox_tensor
    from attack_losses import box_overlap, letterbox_target, mask_target_box
    from freeze_inputs import checked, sha
    from objectives import strongest_scores
    from runtime_inputs import mip_chain

    torch.set_num_threads(3)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.18, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = 'cuda:0'
    context = stage / 'original_training_contexts.json'
    design = load(surface / 'input_freeze.json')
    selection = load(loop / 'selected_texture_freeze.json')
    entry_path = selection['initial_codec_entry']
    entry = load(entry_path)
    assert entry['png_sha256'] == design['initial_texture']['png_sha256']
    calibration_path = surface / 'independent_T02/attempt_01/final_evaluation/native_metrics.json'
    calibration = load(calibration_path)['BF']
    calib = []
    for sid, observations in calibration.items():
        level, = {row['resident_level'] for row in observations}
        metadata = args.root / f'MovieRenders/{sid}/LS_TruckRendering_{sid}.json'
        calib.append((load(metadata)['camera_distance'], level))
    boundary = (max(d for d, l in calib if l == 1) + min(d for d, l in calib if l == 2)) / 2
    assert all(level == (1 if distance < boundary else 2) for distance, level in calib)

    class OriginalPrior(A78Prior):
        def __init__(self, rows):
            super().__init__([], device=device)
            self.ids = tuple(rows)
            self.rows = rows
            self.cameras = {sid: {'geometry': row['geometry']} for sid, row in rows.items()}

    rows = load(context)['rows']
    prior = OriginalPrior(rows)
    detector_path = args.root / 'yolov8x.pt'
    detector = YOLO(str(detector_path)).model.to(device).float().eval().requires_grad_(False)
    mips = {k: v.to(device) for k, v in mip_chain(entry, (1, 2)).items()}
    bindings = {str(p): sha(p) for p in (context, entry_path, calibration_path, detector_path, Path(__file__))}
    meta = {'gpu': gpu, 'allocation_fraction': .18, 'source_hashes': bindings,
            'mip_policy': {'type': 'historical distance estimate for training', 'boundary_cm': boundary},
            'scope': 'I-only optimization sampling scores; no formal final results read for this stage'}
    # A prior T02 technical/metric source only calibrates the mip rule. The new
    # held-out positions are absent from every input of this worker.
    if args.output.exists():
        status = load(args.output)
        assert status['meta']['source_hashes'] == bindings
        scores = status['scores']
    else:
        scores = {}
    with torch.inference_mode():
        for sid, row in rows.items():
            if sid in scores:
                continue
            for item in row['inputs'].values():
                checked(item['path'], item['sha256'])
            checked(row['geometry'], row['geometry_sha256'])
            distance = load(row['inputs']['metadata']['path'])['camera_distance']
            level = 1 if distance < boundary else 2
            with Image.open(row['inputs']['target_mask']['path']) as image:
                mask = torch.from_numpy(np.array(image.convert('L'), copy=True))[None, None].float() / 255
            target = letterbox_target(mask_target_box(mask), (1080, 1920), 640).to(device)
            scene = prior.scene(sid, mips[level])
            raw = detector(letterbox_tensor(scene, 640))
            strongest = strongest_scores(raw, target)
            detections = non_max_suppression(raw, conf_thres=.25, iou_thres=.45, nc=80)[0]
            iop, iou = box_overlap(detections[:, :4], target)
            vehicle = torch.isin(detections[:, 5], detections.new_tensor([2, 5, 7]))
            scores[sid] = {'scores': strongest.tolist(), 'cleared': [not bool((iop > .6).any()),
                           not bool((vehicle & (iou >= .5)).any())], 'estimated_level': level}
            temporary = args.output.with_suffix('.tmp')
            temporary.write_text(json.dumps({'meta': meta, 'scores': scores}, indent=2))
            temporary.replace(args.output)
            del scene, raw, strongest, detections
    prior.unchanged()


if __name__ == '__main__':
    main()
