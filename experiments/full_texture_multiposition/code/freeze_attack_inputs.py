"""Bind both routes to one reviewed cohort, starting texture and exposure schedule."""
import argparse
import json
from pathlib import Path
import sys

from attack_schedule import plan
from freeze_holdouts import choose, read, sha


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Input changed: {path}')


def write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2)


def state(row):
    assert len(row['scores']) == len(row['cleared']) == 2
    assert all(0 <= value <= 1 for value in row['scores'])
    assert all(isinstance(value, bool) for value in row['cleared'])
    return {key: row[key] for key in ('scores', 'cleared')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('holdout', type=Path)
    parser.add_argument('moved_training_review', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    e = root / 'experiments'
    stage = e / 'full_texture_multiposition'
    old = e / 'ue_surface_gradient_20261105'
    original = stage / 'original_training_contexts.json'
    original_scores = stage / 'initial_original_scores.json'
    source_inputs = old / 'input_freeze.json'
    previous_selection = e / 'prn_ue_loop_20261103/selected_texture_freeze.json'
    visible_path = old / 'visible_uv_freeze.json'
    response = old / 'color_response_review.json'
    historical_admission = old / 'run/initial_admission/admission.json'
    holdout, moved, sources = map(read, (args.holdout, args.moved_training_review, source_inputs))
    assert holdout['frozen_before_optimization'] and holdout['final_attack_results_read'] == 0
    assert moved['complete'] and moved['technical_QA_complete'] and moved['detector_results_from_training_only']
    for path, digest in moved['source_hashes'].items():
        check(path, digest)
    assert moved['initial_png_sha256'] == sources['initial_texture']['png_sha256']
    initial = sources['initial_texture']
    check(initial['png'], initial['png_sha256'])
    codec_path = Path(read(previous_selection)['initial_codec_entry'])
    assert read(codec_path)['png_sha256'] == initial['png_sha256']
    detector = root / 'yolov8x.pt'
    original_receipt = read(original_scores)
    for path, digest in original_receipt['meta']['source_hashes'].items():
        check(path, digest)
    contexts = read(original)
    rows = contexts['rows']
    assert set(rows) == set(original_receipt['scores'])
    initial_scores = {}
    for sid, row in rows.items():
        receipt = original_receipt['scores'][sid]
        row['resident_level'] = receipt['estimated_level']
        initial_scores[sid] = {'PRN': state(receipt)}
    bindings = {str(path.resolve()): sha(path) for path in (
        original, original_scores, args.holdout, args.moved_training_review, source_inputs,
        previous_selection, visible_path, response, historical_admission, codec_path, detector,
        *(stage / 'code' / name for name in ('freeze_attack_inputs.py', 'attack_schedule.py',
                                             'freeze_holdouts.py', 'run_attack_segment.py', 'texture_update.py')))}
    surfaces, anchor_sources = {}, {}
    for sid, row in moved['admitted'].items():
        assert sid not in rows and row['visual_QA_passed']
        context = Path(row['context'])
        check(context, row['context_sha256'])
        bindings[str(context.resolve())] = row['context_sha256']
        receipt = read(context)
        assert receipt['sample_id'] == sid and receipt['role'] == 'train_new' and receipt['numeric_QA_passed']
        assert row['resident_level'] == row['anchor_source']['resident_level']
        rows[sid] = {**receipt, 'resident_level': row['resident_level']}
        initial_scores[sid] = {'PRN': state(row['PRN']), 'UE': state(row['UE'])}
        surfaces[sid], anchor_sources[sid] = row['surface'], row['anchor_source']
        assert receipt['truck_location_cm'] != contexts['rows'][next(iter(original_receipt['scores']))]['truck_location_cm']
    assert moved['admitted'] and len(moved['admitted']) <= 12
    moved_locations = {tuple(rows[sid]['truck_location_cm']) for sid in moved['admitted']}
    heldout_locations = {tuple(row['truck_location_cm']) for row in holdout['views'].values()}
    assert len(moved_locations) == 1 and moved_locations.isdisjoint(heldout_locations)
    assert not set(rows).intersection(contexts['development_ids'] + list(holdout['views']))

    sys.path.insert(0, str(old / 'code'))
    from runtime_inputs import initial_sources
    visible = read(visible_path)
    assert visible['all16_numeric_and_visual_QA_passed']
    historical = initial_sources(sources, visible)
    legacy_state = read(historical_admission)['rows']
    old_ids, _ = choose({sid: rows[sid] for sid in historical if sid in rows}, limit=16 - len(surfaces))
    assert old_ids
    for sid in old_ids:
        surfaces[sid] = visible['surfaces'][sid]
        anchor_sources[sid] = {**historical[sid], 'texture_sha256': initial['png_sha256']}
        source = legacy_state[sid]['UE']
        initial_scores[sid]['UE'] = state({'scores': source['raw_scores_region_vehicle'],
                                           'cleared': source['I_cleared_region_vehicle']})
    for sid, source in anchor_sources.items():
        assert source['texture_sha256'] == initial['png_sha256']
        check(source['png'], source['png_sha256'])
        check(surfaces[sid]['path'], surfaces[sid]['sha256'])
    confidence = {sid: max(scores['PRN']['scores']) for sid, scores in initial_scores.items()}
    schedule, exposures = plan(rows, confidence, 20261111)
    aux_exposures = sum(exposures[sid] for sid in surfaces)
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    schedule_path = out / 'schedule.json'
    write(schedule_path, {'schedule': schedule, 'exposures': exposures, 'seed': 20261111,
                          'initial_max_confidence': confidence, 'per_route_PRN_exposures': 8000,
                          'B_UE_auxiliary_exposures': aux_exposures})
    gain = read(response)
    assert gain['passed']
    execution_path = out / 'execution.json'
    write(execution_path, {'bindings': bindings, 'schedule': str(schedule_path), 'schedule_sha256': sha(schedule_path),
                           'training_rows': rows, 'heldout_ids': list(holdout['views']),
                           'development_ids': contexts['development_ids'], 'initial_scores': initial_scores,
                           'initial_png': initial['png'], 'initial_png_sha256': initial['png_sha256'],
                           'initial_codec_entry': str(codec_path), 'initial_codec_entry_sha256': sha(codec_path),
                           'detector': str(detector), 'detector_sha256': sha(detector),
                           'anchor_ids': list(surfaces), 'color_gain': gain['gain_RGB']})
    write(out / 'anchors_step0000.json', {'execution_sha256': sha(execution_path), 'step': 0,
                                           'technical_QA_passed': True, 'sources': anchor_sources, 'surfaces': surfaces,
                                           'codec_entry': str(codec_path), 'codec_entry_sha256': sha(codec_path)})


if __name__ == '__main__':
    main()
