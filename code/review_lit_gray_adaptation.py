"""Paired61-view evidence and native-pixel detail panels after lit-gray training."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from PIL import Image, ImageDraw


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired(before, after, expected_ids):
    a = {r['sample_id']: r for r in before['samples']}
    b = {r['sample_id']: r for r in after['samples']}
    if len(a) != before['count'] or len(b) != after['count'] or set(a) != set(expected_ids) or a.keys() != b.keys():
        raise ValueError('Paired comparison requires every exact frozen view once')
    keys = ['editable_mae', 'editable_edge_mae', 'gradient_energy_ratio', 'boundary_gradient_mae']
    rows = []
    for sid in expected_ids:
        if a[sid]['fixed_output_max_error'] != 0 or b[sid]['fixed_output_max_error'] != 0:
            raise ValueError('Fixed output contract changed')
        if not all(math.isfinite(r[k]) and r[k] >= 0 for r in [a[sid], b[sid]] for k in keys):
            raise ValueError('Nonfinite or negative comparable metric')
        rows.append({'sample_id': sid, **{'before_'+k: a[sid][k] for k in keys},
                     **{'after_'+k: b[sid][k] for k in keys}})
    result = {'count': len(rows), 'samples': rows}
    for k in keys:
        result['before_mean_'+k] = statistics.mean(r['before_'+k] for r in rows)
        result['after_mean_'+k] = statistics.mean(r['after_'+k] for r in rows)
    result['relative_color_mae_improvement'] = 1-result['after_mean_editable_mae']/max(result['before_mean_editable_mae'], 1e-12)
    result['color_improved_views'] = sum(r['after_editable_mae'] < r['before_editable_mae'] for r in rows)
    result['edge_improved_views'] = sum(r['after_editable_edge_mae'] < r['before_editable_edge_mae'] for r in rows)
    result['boundary_improved_views'] = sum(r['after_boundary_gradient_mae'] < r['before_boundary_gradient_mae'] for r in rows)
    result['before_median_gradient_energy_ratio'] = statistics.median(r['before_gradient_energy_ratio'] for r in rows)
    result['after_median_gradient_energy_ratio'] = statistics.median(r['after_gradient_energy_ratio'] for r in rows)
    return result


def panels(root, output, role, ids):
    result = []
    for sid in ids:
        before_folder = 'regional_lit_gray_before' if role == 'validation' else 'monitored_lit_gray_before'
        folders = [('original_old_gray', 'Original100 weights / old gray'),
                   ('regional_old_gray', 'Regional weights / old gray'),
                   (before_folder, 'Before lit-gray adaptation'),
                   ('best_'+role, 'After lit-gray adaptation')]
        pictures = []; labels = []
        for name, title in folders:
            path = root/name/(sid+'_prediction.png')
            if path.exists():
                with Image.open(path) as im: pictures.append(im.convert('RGB').copy())
                labels.append(title)
        ref_path = root/('best_'+role)/(sid+'_reference.png')
        if not ref_path.exists(): continue
        with Image.open(ref_path) as im: pictures.append(im.convert('RGB').copy())
        labels.append('UE reference')
        if len({im.size for im in pictures}) != 1:
            raise ValueError('Native before/after crop coordinates changed')
        # Also compare target crops byte-for-byte: screenshots cannot hide a changed target.
        target_before = root/before_folder/(sid+'_reference.png')
        with Image.open(target_before) as im:
            if im.convert('RGB').tobytes() != pictures[-1].tobytes():
                raise ValueError('Before/after reference pixels differ')
        w, h = pictures[0].size
        canvas = Image.new('RGB', (len(pictures)*w, h+30), (24, 24, 24)); draw = ImageDraw.Draw(canvas)
        for i, (im, title) in enumerate(zip(pictures, labels)):
            canvas.paste(im, (i*w, 30)); draw.text((i*w+6, 7), title, fill='white')
        target = output/(sid+'_native_comparison.png'); canvas.save(target)
        result.append({'sample_id': sid, 'path': str(target), 'source_crop_size': [w, h],
                       'resized': False, 'sha256': sha(target)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(); root = args.run_dir
    plan = load(root/'plan.json'); summary = load(root/'summary.json'); smoke = load(root/'smoke.json')
    digest = sha(root/'plan.json')
    if (summary['status'] != 'completed' or smoke['status'] != 'passed'
            or summary['plan_sha256'] != digest or smoke['plan_sha256'] != digest
            or sha(root/'best.pt') != summary['best_sha256']):
        raise ValueError('Actual completed adaptation and matching checkpoint required')
    if summary['texture_response']['gradient']['status'] != 'passed':
        raise ValueError('Post-adaptation actual texture derivative check did not pass')
    output = root/'paired_review'; output.mkdir(exist_ok=False)
    report = {'status': 'paired_metrics_complete_visual_and_ue_review_pending', 'plan_sha256': digest,
              'checkpoint_sha256': summary['best_sha256'], 'best_epoch': summary['best_epoch'],
              'gray_manifest_sha256': plan['gray_manifest_sha256'], 'comparisons': {},
              'limits': 'Validation61 selects best checkpoint; not a blind test. Fixed pixels excluded. Boundary-gradient metric measures editable/fixed boundary, not every interior panel seam. Gradient-energy ratio is a diagnostic requiring native-pixel visual review. UE attacks are a separate real-render check.'}
    for name in ['original_old_gray', 'regional_old_gray', 'regional_lit_gray_before']:
        report['comparisons'][name+'_to_adapted'] = paired(summary[name], summary['best_validation'], plan['sample_ids']['validation'])
    report['comparisons']['monitored_before_to_after'] = paired(summary['monitored_lit_gray_before'], summary['best_monitored'], plan['sample_ids']['monitored'])
    report['native_panels'] = panels(root, output, 'validation', plan['sample_ids']['validation'][:8]) + panels(root, output, 'monitored', plan['sample_ids']['monitored'])
    (output/'review.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: {a: b for a, b in v.items() if a != 'samples'} for k, v in report['comparisons'].items()}, indent=2))


if __name__ == '__main__': main()
