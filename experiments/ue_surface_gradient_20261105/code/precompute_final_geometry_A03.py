"""Precompute the frozen final-pool geometry in a bounded, one-view CUDA job."""

import os
from pathlib import Path
import subprocess
import sys

from freeze_inputs import R, STAGE, checked, load, sha
from run_aux_capture import save, utc


OUTPUT = STAGE / 'final_geometry_precompute_A03'


def run(gpu):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    import torch

    sys.path[:0] = [str(R / 'code'), str(R / 'experiments/survival_anchor_20261030/code')]
    from dataset import TACODataset
    from frozen_context import context
    from renderer import DifferentiableRenderer

    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.10, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    obj = R / 'Truck/Truck.obj'
    mapping = R / 'material_alignment/verified_mapping.json'
    renderer = DifferentiableRenderer(obj, device='cuda:0', image_size=(1080, 1920),
                                      ue_units_per_obj_unit=100., uv_mode='repeat',
                                      material_mapping=mapping).cuda().eval().requires_grad_(False)
    reader = TACODataset.__new__(TACODataset)
    reader.movie_dir = R / 'MovieRenders'
    reader.dtd_raw_dir = R / 'images'
    reader.texture_size = 512
    reader.ue_units_per_obj_unit = 100.
    frozen = STAGE / 'input_freeze.json'
    bindings = {str(p): sha(p) for p in
                (frozen, obj, mapping, Path(__file__), Path(sys.modules['renderer'].__file__),
                 Path(sys.modules['dataset'].__file__), Path(sys.modules['frozen_context'].__file__),
                 Path(sys.modules['editable_regions'].__file__))}
    rows = {}
    with torch.inference_mode():
        for view in load(frozen)['final_pool']:
            sid = view['sample_id']
            meta, mask = (Path(view[key]) for key in ('metadata', 'mask'))
            for path, key in ((meta, 'metadata_sha256'), (mask, 'mask_sha256')):
                checked(path, view[key])
            files = {key: reader._resolve_pass_file(meta.parent, name, sid)
                     for key, name in (('x_ref', 'rgb'), ('x_d', 'Depth'))}
            files['mask'] = mask
            # Only camera_params and mask enter the frozen geometry function.
            # The reader uses x_ref as a temporary shape input for its unused x_gray field.
            files['x_gray'] = files['x_ref']
            info = load(meta)
            reader.samples = [{'sample_id': sid, 'json_path': meta, 'info': info, 'files': files,
                               'texture_path': reader._resolve_texture(info['texture_id'])}]
            sample = reader[0]
            geometry = context(renderer, {key: sample[key] for key in ('camera_params', 'mask')})
            alpha = geometry['alpha'] > .5
            target = sample['mask'][None].cuda() > .5
            edit = geometry['region'] > .5
            iou = float((alpha & target).sum() / (alpha | target).sum().clamp_min(1))
            outside = int((edit & ~target).sum())
            pixels = int(edit.sum())
            output = OUTPUT / f'{sid}_geometry.pt'
            with output.open('xb') as stream:
                torch.save({key: value.cpu() for key, value in geometry.items()}, stream)
            rows[sid] = {'geometry': str(output), 'geometry_sha256': sha(output),
                         'metadata_sha256': view['metadata_sha256'], 'mask_sha256': view['mask_sha256'],
                         'geometry_iou': iou, 'editable_outside_original_mask': outside,
                         'editable_pixels': pixels}
            save(OUTPUT / 'status.json', {'status': 'precomputing_geometry', 'gpu_uuid': gpu,
                                         'completed': len(rows), 'utc': utc()})
            del geometry, alpha, target, edit, sample
    for name, digest in bindings.items():
        checked(name, digest)
    save(OUTPUT / 'manifest.json', {'gpu_uuid': gpu, 'source_bindings': bindings, 'rows': rows,
                                    'torch_max_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
                                    'torch_max_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                                    'texture_or_detection_results_generated': False})
    save(OUTPUT / 'status.json', {'status': 'completed_geometry_only', 'gpu_uuid': gpu,
                                 'completed': len(rows), 'utc': utc()})


if __name__ == '__main__':
    import traceback

    gpu, = sys.argv[1:]
    before = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=memory.free',
                                      '--format=csv,noheader,nounits'], text=True)
    assert int(before.strip()) >= 5500
    OUTPUT.mkdir(exist_ok=False)
    try:
        run(gpu)
    except BaseException:
        save(OUTPUT / 'status.json', {'status': 'stopped', 'traceback': traceback.format_exc(), 'utc': utc()})
        raise
