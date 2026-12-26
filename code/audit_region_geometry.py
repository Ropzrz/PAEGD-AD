"""Geometry-only screen of a frozen adaptation subset; no PRN or YOLO loaded.

Records every planned sample and its mask/bbox disagreement. Does not replace
failed samples with easier views, fit camera parameters, or alter the dataset.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from audit_prn import crop_box, panel_image, sha256, tensor_image, write_json
from dataset import TACODataset


def bounds(mask):
    y, x = torch.where(mask[0] > .5)
    if not y.numel():
        return None
    return [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--movie-dir', default='MovieRenders')
    p.add_argument('--texture-dir', default='images')
    p.add_argument('--obj', default='Truck/Truck.obj')
    p.add_argument('--mapping', default='material_alignment/verified_mapping.json')
    p.add_argument('--min-iou', type=float, default=.9)
    args = p.parse_args()
    if not 0 < args.min_iou < 1:
        raise ValueError('Invalid geometric threshold')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan = json.loads(args.plan.read_text())
    if sha256(Path(args.obj)) != plan['obj_sha256'] or sha256(Path(args.mapping)) != plan['mapping_sha256']:
        raise ValueError('Mesh/mapping does not match frozen source plan')
    from renderer import DifferentiableRenderer
    dataset = TACODataset(args.movie_dir, args.texture_dir, ue_units_per_obj_unit=100.)
    indices = sorted({i for v in plan['indices'].values() for i in v})
    first = dataset[indices[0]]
    renderer = DifferentiableRenderer(args.obj, device=torch.device(args.device), image_size=first['mask'].shape[-2:],
              ue_units_per_obj_unit=100., uv_mode='repeat', material_mapping=args.mapping).eval()
    report = {'schema_version': 1, 'status': 'running', 'source_plan_sha256': sha256(args.plan),
              'source_plan_identity': {k:plan[k] for k in ('indices','sample_ids','checkpoint_sha256','obj_sha256','mapping_sha256','split_sha256','dataset_metadata_sha256')},
              'min_iou': args.min_iou, 'samples': [], 'excluded_sample_ids': [],
              'selection_rule': 'All samples in frozen plan, no replacement; exclude IoU<min_iou or empty editable region, independent of PRN/YOLO',
              'errors': [], 'device': args.device}
    write_json(args.output_dir/'summary.json', report)
    for n, index in enumerate(indices):
        started = time.time(); sample = dataset[index]; sid = sample['sample_id']
        try:
            if sid not in plan['dataset_metadata_sha256'] or sha256(dataset.samples[index]['json_path']) != plan['dataset_metadata_sha256'][sid]:
                raise ValueError('Frozen sample metadata changed')
            with torch.no_grad():
                _, regions = renderer(sample['texture'][None].to(args.device), sample['camera_params']['eye'][None].to(args.device),
                                      sample['camera_params']['at'][None].to(args.device), return_regions=True)
                visible = regions['alpha'][0].cpu() > .5; gt = sample['mask'] > .5
                iou = float((visible & gt).sum()/(visible | gt).sum().clamp_min(1))
                editable = (regions['editable_mask'][0].cpu() > .5) & gt
            accepted = iou >= args.min_iou and bool(editable.any())
            row = {'index': index, 'sample_id': sid, 'silhouette_iou': iou, 'accepted': accepted,
                   'raw_bbox': bounds(visible), 'ue_bbox': bounds(gt), 'editable_pixels': int(editable.sum()),
                   'camera_distance': dataset.samples[index]['info']['camera_distance'],
                   'camera_elevation': dataset.samples[index]['info']['camera_elevation'], 'seconds': time.time()-started}
            report['samples'].append(row)
            if not accepted:
                report['excluded_sample_ids'].append(sid)
                box = crop_box(gt, visible)
                rgb = tensor_image(sample['x_ref'])
                masks = [tensor_image(m.float().expand(3,-1,-1)) for m in (gt, visible)]
                tile = panel_image([rgb.crop(box), masks[0].crop(box), masks[1].crop(box)],
                                   ['UE reference', 'UE mask', f'Projected mask IoU={iou:.3f}'], (420,320))
                tile.save(args.output_dir/f'{sid}_alignment.png')
                print('QUARANTINE',json.dumps(row),flush=True)
        except Exception as exc:
            report['errors'].append({'index':index,'sample_id':sid,'error':repr(exc)})
            report['status']='failed';write_json(args.output_dir/'summary.json',report)
            raise
        if (n+1)%16==0:
            write_json(args.output_dir/'summary.json',report)
            print(f'geometry {n+1}/{len(indices)} quarantined={len(report["excluded_sample_ids"])}',flush=True)
    report['groups']={name:{'planned_count':len(ids),'accepted_count':sum(row['accepted'] for row in report['samples'] if row['index'] in ids),
                           'excluded_ids':[row['sample_id'] for row in report['samples'] if row['index'] in ids and not row['accepted']]}
                      for name,ids in plan['indices'].items()}
    report['status']='completed';write_json(args.output_dir/'summary.json',report)
    print(json.dumps(report['groups'],indent=2),flush=True)


if __name__=='__main__':
    main()
