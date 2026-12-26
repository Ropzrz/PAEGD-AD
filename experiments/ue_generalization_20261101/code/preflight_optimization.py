"""After92 baselines: same-PNG canonical anchors, frozen S0 and exact UE restoration.

No texture updates, no PRN learning, no validation residuals, no test access.
"""
from stage_common import *
import os
import copy
import traceback
job = load(sys.argv[1])
OUT = Path(job['output'])
OUT.mkdir(exist_ok=False)
gpu = load(job['gpu_preflight'])['chosen']
os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
import torch
import numpy as np
from PIL import Image
from proxy_engine import ProxyEngine, image_tensor, save_png
from official_metrics import Evaluator
from attack_losses import mask_target_box, letterbox_target, box_overlap
from attack_lit_gray_texture import letterbox_tensor
from transforms import transform, letterbox_mask
from ultralytics import YOLO

state = {'status': 'starting_broad_training_preflight', 'pid': os.getpid(),
         'physical_gpu': gpu['physical_index'], 'new_gradients': 0, 'new_UE_frames': 0,
         'PRN_updates': 0, 'validation_residuals': 0, 'test_RGB_reads': 0}


def persist():
    save(OUT / 'status.json', state)


def main():
    verify_sources()
    torch.set_num_threads(4)
    torch.manual_seed(CFG['seed'])
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    acquisition = Path(load(B / 'baseline_launch.json')['output'])
    assert load(acquisition / 'status.json')['status'] == 'completed92_baselines_pending_actual_visual_and_optimization_preflight'
    assert not (Path('/proc') / str(load(acquisition / 'status.json')['pid'])).exists()
    new = load(acquisition / 'baseline_metrics.json')['rows']
    old_sources = load(PARENT / 'initial_calibration_sources.json')['anchors']
    previous = Path(load(PARENT / 'active_launch.json')['output'])
    previous_I_r1 = load(previous / 'development_4/official_metrics.json')['rows']
    previous_I_r2 = load(previous / 'selected_confirmation_combined/official_metrics.json')['rows']
    previous_checkpoint = load(previous / 'block_4/checkpoint.json')
    assert previous_checkpoint['png_sha256'] == CFG['initial_png_sha256']
    levels = {}
    for sid in TRAIN:
        if sid in SPLIT['training_original12']:
            levels[sid] = previous_I_r1[sid]['resident_level']
            assert previous_I_r2[sid]['resident_level'] == levels[sid]
        else:
            levels[sid] = new['training_I_r1'][sid]['resident_level']
            assert new['training_I_r2'][sid]['resident_level'] == new['training_bf_r1'][sid]['resident_level'] == levels[sid]
    for sid in VALID:
        levels[sid] = new['validation_I_r1'][sid]['resident_level']
        assert all(new[name][sid]['resident_level'] == levels[sid] for name in ['validation_I_r2', 'validation_bf_r1', 'validation_bf_r2'])
    save(B / 'resident_levels.json', {'levels': levels, 'test_levels_not_opened': True, 'acquisition_status_sha256': sha(acquisition / 'status.json')})
    e = ProxyEngine('cuda:0', TRAIN, levels=levels)
    detector = YOLO(str(R / 'yolov8x.pt')).model.float().to('cuda:0').eval()
    detector.requires_grad_(False)
    evaluator = Evaluator()
    anchors = [{'anchor': 'original_bf', 'texture': str(B / 'frozen/original_bf.png'),
                'texture_sha256': CFG['original_bf_sha256'], 'codec_entry': old_sources[0]['codec_entry'],
                'codec_entry_sha256': old_sources[0]['codec_entry_sha256'], 'rows': {}},
               {'anchor': 'stage_start', 'texture': str(B / 'frozen/initial.png'),
                'texture_sha256': CFG['initial_png_sha256'], 'codec_entry': previous_checkpoint['codec_entry'],
                'codec_entry_sha256': sha(previous_checkpoint['codec_entry']), 'rows': {}}]
    candidate_sets = {}
    proxies = {}
    with torch.no_grad():
        for anchor in anchors:
            chain = e.chain(anchor['codec_entry'])
            assert load(anchor['codec_entry'])['png_sha256'] == anchor['texture_sha256']
            folder = OUT / anchor['anchor']
            folder.mkdir()
            for sid in TRAIN:
                scene = e.scene(sid, chain[levels[sid]])
                file = folder / (sid + '.png')
                save_png(scene, file)
                proxy = {**evaluator.measure(file, sid), 'texture_sha256': anchor['texture_sha256']}
                proxies.setdefault(sid, {})[anchor['anchor']] = proxy
                if sid in SPLIT['training_original12']:
                    natives = [old_sources[0]['rows'][sid]['native'][0]] if anchor['anchor'] == 'original_bf' else [previous_I_r1[sid], previous_I_r2[sid]]
                else:
                    natives = [new['training_bf_r1'][sid]] if anchor['anchor'] == 'original_bf' else [new['training_I_r1'][sid], new['training_I_r2'][sid]]
                assert all(row['texture_sha256'] == anchor['texture_sha256'] and row['resident_level'] == levels[sid] for row in natives)
                maskpath = OUT / (sid + '_editable.npy')
                if not maskpath.exists():
                    np.save(maskpath, e.masks[sid].numpy())
                anchor['rows'][sid] = {'native': natives, 'full_proxy': proxy,
                                      'editable_mask': str(maskpath), 'editable_mask_sha256': sha(maskpath)}
                if anchor['anchor'] == 'original_bf':
                    with Image.open(SPLIT['rows'][sid]['mask']) as im:
                        original_mask = torch.from_numpy(np.array(im.convert('L'), copy=True))[None, None].to('cuda:0') > 127
                    target = letterbox_target(mask_target_box(original_mask), (1080, 1920), 640).to('cuda:0')
                    mask640 = letterbox_mask(original_mask)
                    candidate_sets[sid] = {}
                    canonical = image_tensor(file, 'cuda:0')
                    for index, spec in enumerate(CFG['augmentation']['conditions']):
                        view, target640, transformed_mask = transform(letterbox_tensor(canonical, 640), target, mask640, spec)
                        raw = detector(view)
                        if sid in SPLIT['training_original12'] and index == 0:
                            source = old_sources[0]['rows'][sid]['survival_candidate_mask']
                            selected = torch.from_numpy(np.load(source)).to('cuda:0').bool()
                            source_kind = 'exact_legacy_identity_S0_reused'
                        else:
                            p = (raw[0] if isinstance(raw, (tuple, list)) else raw)[0]
                            wh = p[:4].T
                            boxes = torch.cat([wh[:, :2] - wh[:, 2:] / 2, wh[:, :2] + wh[:, 2:] / 2], -1)
                            selected = (box_overlap(boxes, target640)[0] > .6).detach()
                            source_kind = 'frozen_originalbf_same_transform_iop_mask'
                        assert selected.any() and selected.shape == (8400,)
                        path = OUT / (sid + '_S0_transform' + str(index) + '.npy')
                        np.save(path, selected.cpu().numpy())
                        candidate_sets[sid][str(index)] = {'file': str(path), 'sha256': sha(path), 'count': int(selected.sum()),
                                                         'source_kind': source_kind, 'target640': target640.tolist(),
                                                         'transform': spec, 'original_bf_proxy_sha256': sha(file)}
            del chain
    canonical = e.prepare_anchor_cache(anchors, OUT / 'canonical_anchors')
    assert len(canonical) == 2 and all(len(a['rows']) == 32 for a in canonical)
    save(B / 'initial_calibration_sources.json', {'anchors': anchors, 'training_only': True})
    save(B / 'initial_anchor_bank.json', {'anchors': canonical, 'training_only': True})
    save(B / 'candidate_sets_freeze.json', {'sets': candidate_sets, 'new_gradients': 0,
                                         'new_UE_results_used_for_selection': False, 'source_sha256': sha(__file__)})
    save(OUT / 'full_proxy_baseline_metrics.json', {'rows': proxies})
    roundtrip = OUT / 'initial_png_roundtrip.png'
    save_png(image_tensor(B / 'frozen/initial.png'), roundtrip)
    assert sha(roundtrip) == CFG['initial_png_sha256'], 'First preupdate container SHA would miss canonical anchor key'
    e.unchanged()
    # Validation receives only complete proxy evaluation, never S0 sets/residuals.
    validation_engine = ProxyEngine('cuda:0', VALID, levels=levels)
    validation_rows = {sid: {} for sid in VALID}
    folder = OUT / 'validation_complete_proxy'
    folder.mkdir()
    with torch.no_grad():
        for anchor in anchors:
            chain = validation_engine.chain(anchor['codec_entry'])
            for sid in VALID:
                file = folder / (sid + '_' + anchor['anchor'] + '.png')
                save_png(validation_engine.scene(sid, chain[levels[sid]]), file)
                validation_rows[sid][anchor['anchor']] = {**evaluator.measure(file, sid),
                    'texture_sha256': anchor['texture_sha256'], 'residual_calibrated': False}
    validation_engine.unchanged()
    save(OUT / 'validation_full_proxy_baseline_metrics.json', {'rows': validation_rows,
        'validation_residuals_or_S0_sets': False, 'geometry_iou': validation_engine.geometry_iou,
        'source_bindings': validation_engine.bindings})
    verify_sources()
    state.update(status='passed32_training_geometry_96_UE_anchor_restorations_256_frozen_S0_sets',
                 geometry_iou=e.geometry_iou, validation_geometry_iou=validation_engine.geometry_iou,
                 exact_UE_input_checks=96, candidate_sets=256,
                 PRN_unchanged=True, cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    persist()


try:
    persist()
    main()
except BaseException:
    state.update(status='failed_stopped_no_retry', error=traceback.format_exc())
    persist()
    raise
