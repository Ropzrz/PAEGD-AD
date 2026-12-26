"""Bind full-frame and target-crop review of final proxy and production renders."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from freeze_inputs import STAGE, checked, load, sha
from run_aux_capture import save, utc


CONDITIONS = ('BF', 'I', 'F')
EVALUATION = STAGE / 'final_evaluation'


def sources():
    status = load(EVALUATION / 'status.json')
    assert status['status'] == 'fixed_independent_attempts_finished_pending_actual_QA_and_report'
    selection = load(STAGE / 'selected_texture_freeze.json')
    gate = STAGE / 'final_technical_QA_freeze.json'
    checked(gate, selection['technical_QA_sha256'])
    assert selection['final_ids'] == load(gate)['valid_ids']
    assert len(set(selection['final_ids'])) == 16
    pending = load(EVALUATION / 'results_pending_actual_render_QA.json')
    checked(STAGE / 'selected_texture_freeze.json', pending['selected_freeze_sha256'])
    assert pending['final_ids'] == selection['final_ids']
    frozen = load(STAGE / 'input_freeze.json')
    identities = {'BF': frozen['original_bf']['png_sha256'],
                  'I': frozen['initial_texture']['png_sha256'], 'F': selection['png_sha256']}
    proxy = load(EVALUATION / 'proxy_metrics.json')
    native_file = EVALUATION / 'native_metrics.json'
    if native_file.is_file():
        native = load(native_file)
    else:
        assert status['native_rows'] == 0
        native = {condition: {sid: [None, None] for sid in selection['final_ids']} for condition in CONDITIONS}
    result = {}
    for sid in selection['final_ids']:
        rows = {}
        for condition in CONDITIONS:
            assert len(native[condition][sid]) == 2
            rows['proxy_' + condition] = proxy[condition][sid]
            for repeat, row in enumerate(native[condition][sid], 1):
                if row is not None:
                    request = row['request']
                    assert (request['sample_id'], request['condition'], request['repeat']) == (sid, condition, repeat)
                rows[f'UE{repeat}_{condition}'] = row
        result[sid] = {}
        for label, row in rows.items():
            if row is None:
                result[sid][label] = None
                continue
            assert row['sample_id'] == sid and row['texture_sha256'] == identities[label.split('_')[1]]
            checked(row['png'], row['png_sha256'])
            assert row['target_box'] == proxy['BF'][sid]['target_box']
            result[sid][label] = {key: row[key] for key in ('png', 'png_sha256', 'target_box', 'texture_sha256')}
    assert sum(item is not None for entries in result.values() for item in entries.values()) == 48 + status['native_rows']
    return result


def render_panel(destination, sid, entries):
    canvas = Image.new('RGB', (1800, 1050), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, domain in enumerate(('proxy', 'UE1', 'UE2')):
        for column, condition in enumerate(CONDITIONS):
            label = f'{domain}_{condition}'
            x, y = column * 600, row * 350
            item = entries[label]
            draw.text((x + 8, y + 8), f'{sid}   {label}', fill='black')
            if item is None:
                draw.text((x + 8, y + 36), 'Missing production observation', fill='black')
                continue
            left, top, right, bottom = item['target_box']
            box = (max(0, int(left) - 24), max(0, int(top) - 24),
                   min(1920, int(right) + 25), min(1080, int(bottom) + 25))
            with Image.open(item['png']) as image:
                assert image.size == (1920, 1080)
                rgb = image.convert('RGB')
                canvas.paste(rgb.resize((432, 243), Image.Resampling.LANCZOS), (x + 4, y + 31))
                crop = rgb.crop(box)
                crop.thumbnail((155, 300), Image.Resampling.LANCZOS)
                canvas.paste(crop, (x + 440, y + 31))
    canvas.save(destination)


def make_panels(output):
    rows = sources()
    output.mkdir(exist_ok=False)
    panels = {}
    for sid, entries in rows.items():
        panel = output / f'{sid}.png'
        render_panel(panel, sid, entries)
        panels[sid] = {'panel': str(panel), 'panel_sha256': sha(panel), 'observations': entries}
    binding_files = [STAGE / 'selected_texture_freeze.json',
                     STAGE / 'final_technical_QA_freeze.json', Path(__file__)]
    binding_files.extend(EVALUATION / name for name in (
        'status.json', 'proxy_metrics.json', 'results_pending_actual_render_QA.json'))
    if (EVALUATION / 'native_metrics.json').is_file():
        binding_files.append(EVALUATION / 'native_metrics.json')
    save(output / 'panel_manifest.json', {'panels': panels, 'actual_review_complete': False,
                                         'bindings': {str(p): sha(p) for p in binding_files}})


def record_review(manifest, observations, output):
    panel_data = load(manifest)
    notes = load(observations)
    checked(manifest, notes['panel_manifest_sha256'])
    for filename, digest in panel_data['bindings'].items():
        checked(filename, digest)
    rows = sources()
    assert set(rows) == set(notes['views']) == set(panel_data['panels'])
    issues = {}
    for sid, entries in rows.items():
        panel = panel_data['panels'][sid]
        note = notes['views'][sid]
        checked(panel['panel'], panel['panel_sha256'])
        assert note['viewed_panel_sha256'] == panel['panel_sha256'] and panel['observations'] == entries
        assert set(note['observations']) == {label for label, item in entries.items() if item is not None}
        for label, decision in note['observations'].items():
            assert decision['actual_full_frame_and_target_crop_review'] is True
            assert isinstance(decision['technical_passed'], bool) and decision['note'].strip()
            if not decision['technical_passed']:
                issues.setdefault(sid, {})[label] = decision['note']
    assert not output.exists()
    save(output, {'utc': utc(), 'actual_review_complete': True, 'technical_issues': issues,
                  'missing_native': {sid: [label for label, row in entries.items() if row is None]
                                     for sid, entries in rows.items() if None in entries.values()},
                  'panel_manifest_sha256': sha(manifest), 'observations_sha256': sha(observations),
                  'source_sha256': sha(__file__)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='action', required=True)
    panels = subcommands.add_parser('panels')
    panels.add_argument('--output', type=Path, required=True)
    review = subcommands.add_parser('record')
    review.add_argument('--manifest', type=Path, required=True)
    review.add_argument('--observations', type=Path, required=True)
    review.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'panels':
        make_panels(args.output)
    else:
        record_review(args.manifest, args.observations, args.output)
