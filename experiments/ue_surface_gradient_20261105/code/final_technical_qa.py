"""Inspect and freeze the new final camera cohort before any attack evaluation."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from freeze_inputs import PREVIOUS, STAGE, checked, load, sha


def make_panels(output):
    context_path = STAGE / 'pool_context_manifest.json'
    context = load(context_path)
    source = PREVIOUS / 'code/make_pool_QA_panels.py'
    spec = importlib.util.spec_from_file_location('surface_pool_panels_private', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output.mkdir(exist_ok=False)
    compare, diagnostic = {}, {}
    ids = [sid for sid in context['pool_ids'] if sid in context['rows']]
    for sid in ids:
        row = context['rows'][sid]
        checked(row['geometry'], row['geometry_sha256'])
        geometry = torch.load(row['geometry'], map_location='cpu', weights_only=True)
        paths = row['inputs']
        for file in paths.values():
            checked(file['path'], file['sha256'])
        ref = paths['reference']['path']
        compare[sid] = [('original reference', ref), ('native technical gray', paths['gray']['path'])]
        with Image.open(ref) as image:
            overlay = np.asarray(image.convert('RGB')).astype(np.float32) * .4
        with Image.open(paths['target_mask']['path']) as image:
            target = np.asarray(image.convert('L')) >= 128
        alpha = geometry['alpha'].squeeze().numpy() > .5
        edit = geometry['region'].squeeze().numpy() > .5
        overlay[target] += [100, 0, 0]
        overlay[alpha] += [0, 100, 0]
        overlay[edit] += [0, 0, 100]
        geometry_png = output / f'{sid}_geometry.png'
        Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).save(geometry_png)
        with Image.open(paths['depth']['path']) as image:
            depth = np.asarray(image.convert('L'))
        display = np.repeat(depth[..., None], 3, axis=-1)
        display[(depth < 150) & edit] = [255, 0, 255]
        depth_png = output / f'{sid}_depth_diagnostic.png'
        Image.fromarray(display).save(depth_png)
        diagnostic[sid] = [('target/geometry/editable overlay', str(geometry_png)),
                           ('depth <150 diagnostic, not foreground truth', str(depth_png))]
    panels = module.panels(output / 'reference_gray', ids, compare)
    panels += module.panels(output / 'geometry_depth', ids, diagnostic)
    manifest = {'context_sha256': sha(context_path), 'panels': panels, 'ids': ids,
                'panel_source_sha256': sha(source), 'actual_visual_review_complete': False}
    with (output / 'panel_manifest.json').open('x') as out:
        json.dump(manifest, out, indent=2)


def freeze(panel_manifest, observations, decision_path=None):
    context_path = STAGE / 'pool_context_manifest.json'
    context = load(context_path)
    frozen = load(STAGE / 'input_freeze.json')
    manifest, notes = load(panel_manifest), load(observations)
    assert manifest['context_sha256'] == sha(context_path)
    assert notes['panel_manifest_sha256'] == sha(panel_manifest)
    assert set(notes['rows']) == set(manifest['ids']) == set(context['rows'])
    ledger = load(STAGE / 'production_attempts.json')
    assert not any(row['request']['role'] == 'final_BF_I_F_two_rounds' for row in ledger)
    assert not (STAGE / 'selected_texture_freeze.json').exists()
    seen = {sid: [] for sid in manifest['ids']}
    for row in manifest['panels']:
        checked(row['panel'], row['sha256'])
        for sid, sources in row['source_images'].items():
            assert sid in row['ids']
            for item in sources:
                checked(item['png'], item['sha256'])
            seen[sid].append(row['sha256'])
    results = {}
    for view in frozen['final_pool']:
        sid = view['sample_id']
        if sid not in seen:
            results[sid] = {'technical_passed': False, 'reason': 'no_valid_technical_gray_context'}
            continue
        row = context['rows'][sid]
        note = notes['rows'][sid]
        assert len(seen[sid]) == 2 and set(note['viewed_panel_SHA256']) == set(seen[sid])
        assert note['actual_full_frame_and_ROI_review'] and note['note'].strip()
        assert isinstance(note['composition_passed'], bool) and isinstance(note['foreground_passed'], bool)
        checked(row['gray_receipt'], row['gray_receipt_sha256'])
        checked(row['geometry'], row['geometry_sha256'])
        passed = row['numeric_geometry_gate_passed'] and note['composition_passed'] and note['foreground_passed']
        results[sid] = {**note, 'technical_passed': passed, 'geometry_iou': row['geometry_iou'],
                        'editable_outside_original_mask': row['editable_outside_original_mask']}
    passed = [sid for sid in context['pool_ids'] if results[sid]['technical_passed']]
    selected = passed[:16]
    cells = {(view['azimuth_bin'], view['near']) for view in frozen['final_pool'] if view['sample_id'] in selected}
    complete = len(selected) == len(cells) == 16
    result = {'status': 'final_technical_admission' if complete else 'insufficient_fixed_pool_technical_coverage',
              'actual_visual_review_complete': True, 'final_attack_results_read_at_freeze': 0,
              'valid_ids': selected, 'technical_pass_ids': passed, 'per_view': results,
              'coverage_cells': sorted(cells), 'full16_coverage': complete,
              'context_sha256': sha(context_path), 'input_freeze_sha256': sha(STAGE / 'input_freeze.json'),
              'panel_manifest_sha256': sha(panel_manifest), 'observations_sha256': sha(observations),
              'source_sha256': sha(__file__)}
    destination = decision_path or (STAGE / ('final_technical_QA_freeze.json' if complete else 'final_technical_QA_stop.json'))
    with destination.open('x') as out:
        json.dump(result, out, indent=2)
    return complete


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    panels = commands.add_parser('panels')
    panels.add_argument('--output', required=True, type=Path)
    gate = commands.add_parser('freeze')
    gate.add_argument('--panel-manifest', required=True, type=Path)
    gate.add_argument('--observations', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'panels':
        make_panels(args.output)
    else:
        raise SystemExit(0 if freeze(args.panel_manifest, args.observations) else 1)
