"""Measure I on QA-approved moved training contexts and production I anchors."""
import argparse
import json
import os
from pathlib import Path
import sys

from initial_original_scores import admit
from freeze_holdouts import read, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('technical_review', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    e = root / 'experiments'
    old = e / 'ue_surface_gradient_20261105'
    loop = e / 'prn_ue_loop_20261103'
    review = read(args.technical_review)
    assert review['technical_QA_complete'] and review['role'] == 'train_new_only'
    admitted = review['admitted']
    assert 0 < len(admitted) <= 12
    sys.path[:0] = [str(old / 'code'), str(loop / 'code'), str(root / 'code')]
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
    from freeze_inputs import checked
    from objectives import strongest_scores
    from runtime_inputs import mip_chain, rgb

    torch.set_num_threads(3)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.18, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = 'cuda:0'
    initial = read(old / 'input_freeze.json')['initial_texture']
    entry_path = read(loop / 'selected_texture_freeze.json')['initial_codec_entry']
    entry = read(entry_path)
    assert entry['png_sha256'] == initial['png_sha256']
    rows = {}
    for sid, row in admitted.items():
        assert row['visual_QA_passed']
        checked(row['context'], row['context_sha256'])
        context = read(row['context'])
        assert context['sample_id'] == sid and context['role'] == 'train_new' and context['numeric_QA_passed']
        checked(context['geometry'], context['geometry_sha256'])
        for item in context['inputs'].values():
            checked(item['path'], item['sha256'])
        anchor = row['anchor_source']
        checked(anchor['png'], anchor['png_sha256'])
        checked(row['surface']['path'], row['surface']['sha256'])
        assert anchor['texture_sha256'] == initial['png_sha256']
        assert context['camera_location_cm'] == anchor['camera_location_cm']
        rows[sid] = context
    prior = A78Prior([], device=device)
    prior.ids = tuple(rows)
    prior.rows = rows
    prior.cameras = {sid: {'geometry': row['geometry']} for sid, row in rows.items()}
    levels = {sid: row['anchor_source']['resident_level'] for sid, row in admitted.items()}
    mips = {key: value.to(device) for key, value in mip_chain(entry, levels.values()).items()}
    weights = root / 'yolov8x.pt'
    detector = YOLO(str(weights)).model.to(device).float().eval().requires_grad_(False)
    source_hashes = {str(path): sha(path) for path in
                     (args.technical_review, Path(entry_path), weights, Path(__file__))}
    result = {'technical_QA_complete': True, 'detector_results_from_training_only': True,
              'initial_png_sha256': initial['png_sha256'], 'source_hashes': source_hashes,
              'gpu': gpu, 'admitted': {}}
    if args.output.exists():
        previous = read(args.output)
        assert previous['source_hashes'] == source_hashes
        result['admitted'] = previous['admitted']

    def measure(image, target):
        raw = detector(letterbox_tensor(image, 640))
        scores = strongest_scores(raw, target)
        boxes = non_max_suppression(raw, conf_thres=.25, iou_thres=.45, nc=80)[0]
        iop, iou = box_overlap(boxes[:, :4], target)
        vehicle = torch.isin(boxes[:, 5], boxes.new_tensor([2, 5, 7]))
        return {'scores': scores.tolist(), 'cleared': [not bool((iop > .6).any()),
                                                      not bool((vehicle & (iou >= .5)).any())]}

    with torch.inference_mode():
        for sid, row in admitted.items():
            if sid in result['admitted']:
                continue
            context = rows[sid]
            with Image.open(context['inputs']['target_mask']['path']) as image:
                mask = torch.from_numpy(np.array(image.convert('L'), copy=True))[None, None].float() / 255
            target = letterbox_target(mask_target_box(mask), (1080, 1920), 640).to(device)
            level = levels[sid]
            proxy = measure(prior.scene(sid, mips[level]), target)
            native = measure(rgb(row['anchor_source']['png'], (1920, 1080)).to(device), target)
            result['admitted'][sid] = {**row, 'PRN': proxy, 'UE': native, 'resident_level': level}
            temp = args.output.with_suffix('.tmp')
            temp.write_text(json.dumps(result, indent=2))
            temp.replace(args.output)
    prior.unchanged()
    assert set(result['admitted']) == set(admitted)
    result['complete'] = True
    temp = args.output.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(args.output)


if __name__ == '__main__':
    main()
