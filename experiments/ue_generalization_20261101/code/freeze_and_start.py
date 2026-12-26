"""Freeze every execution dependency, then start exactly one detached2560 run."""
from stage_common import *
import ast
import datetime
import os
import subprocess
from collections import Counter
from expected_schedule import expected


def main():
    assert not (B / 'optimization_launch.json').exists()
    assert not (B / 'optimization_source_freeze.json').exists()
    verify_sources()
    baseline = load(B / 'baseline_input_manifest.json')
    assert baseline['status'] == 'passed92_new_plus36_cached_native_source_contracts'
    assert len(baseline['verified_rows']) == 128 and baseline['new_frames'] == 92 and baseline['cached_frames'] == 36
    for path in ['baseline_launch.json', 'preflight_queue_launch.json']:
        pid = load(B / path)['pid']
        assert not Path('/proc', str(pid)).exists(), ('Previous stage controller must actually exit before optimization', pid)
    if (B / 'baseline_QA_queue_launch.json').exists():
        assert not Path('/proc', str(load(B / 'baseline_QA_queue_launch.json')['pid'])).exists()
    pre = B / 'preflight_optimization'
    assert load(pre / 'status.json')['status'] == 'passed32_training_geometry_96_UE_anchor_restorations_256_frozen_S0_sets'
    assert len(load(pre / 'status.json')['geometry_iou']) == 32
    assert len(load(pre / 'status.json')['validation_geometry_iou']) == 8
    assert load(pre / 'status.json')['exact_UE_input_checks'] == 96
    assert load(pre / 'status.json')['candidate_sets'] == 256
    assert load(B / 'optimization_preflight_queue/status.json')['status'] == 'completed_preflight_pending_actual_baseline_QA_and_final_optimization_source_freeze'
    prior_snapshot = load(B / 'optimization_preflight_queue/preflight_source_snapshot.json')['bindings']
    assert all(sha(path) == digest for path, digest in prior_snapshot.items())
    qa = load(B / 'baseline_QA/manifest.json')
    gate = load(B / 'baseline_QA/actual_visual_review.json')
    assert qa['actual_visual_review_complete'] and len(qa['panels']) == 28 and qa['distinct_native_images'] == 128
    assert gate['status'] == 'passed_all28_baseline_panels_actually_viewed'
    assert gate['reviewed_panels'] == {row['panel']: row['sha256'] for row in qa['panels']}
    covered = {}
    for panel in qa['panels']:
        assert sha(panel['panel']) == panel['sha256']
        for rows in panel['source_images'].values():
            for row in rows:
                assert sha(row['png']) == row['sha256']
                covered[row['png']] = row['sha256']
    assert covered == {row['png']: row['png_sha256'] for row in baseline['verified_rows']}
    schedule = load(B / 'transform_schedule.json')['rows']
    visits = Counter((row['sample_id'], row['transform_index']) for row in schedule)
    assert len(schedule) == 2560 and len(visits) == 256 and set(visits.values()) == {10}
    assert load(B / 'expected_native_schedule.json')['rows'] == expected(SPLIT)
    candidates = load(B / 'candidate_sets_freeze.json')
    assert candidates['new_gradients'] == 0 and set(candidates['sets']) == set(TRAIN)
    assert load(B / 'evidence/contract_tests.json')['status'] == 'passed'
    assert load(B / 'evidence/result_contract_tests.json')['status'] == 'passed'
    assert load(B / 'evidence/numerical_contract_tests.json')['status'] == 'passed_synthetic_duplicate_anchor_and8_module_origin_checks'
    bindings = {**load(B / 'protocol_freeze.json')['bindings'], **prior_snapshot}
    files = ['protocol_freeze.json', 'split_freeze.json', 'transform_schedule.json', 'expected_native_schedule.json', 'config.json',
             'NUMERICAL_EXECUTION_RULES.json', 'initial_calibration_sources.json', 'initial_anchor_bank.json',
             'resident_levels.json', 'baseline_input_manifest.json', 'candidate_sets_freeze.json',
             'baseline_QA/manifest.json', 'baseline_QA/actual_visual_review.json',
             'evidence/contract_tests.json', 'evidence/result_contract_tests.json', 'evidence/numerical_contract_tests.json',
             'evidence/acquisition_adapter_scope_review.json', 'prepared_assets_train_validation.json',
             'preflight_optimization/status.json', 'preflight_optimization/canonical_anchors/manifest.json',
             'preflight_optimization/full_proxy_baseline_metrics.json',
             'preflight_optimization/validation_full_proxy_baseline_metrics.json',
             'optimization_preflight_queue/status.json', 'optimization_preflight_queue/preflight_source_snapshot.json']
    for name in files:
        path = B / name
        bindings[str(path)] = sha(path)
    for path in (B / 'code').rglob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
        bindings[str(path)] = sha(path)
    for sid in TRAIN:
        assert set(candidates['sets'][sid]) == {str(i) for i in range(8)}
        for record in candidates['sets'][sid].values():
            assert sha(record['file']) == record['sha256']
            bindings[record['file']] = record['sha256']
    for filename in ['initial_calibration_sources.json', 'initial_anchor_bank.json']:
        for anchor in load(B / filename)['anchors']:
            assert set(anchor['rows']) == set(TRAIN)
            bindings[anchor['texture']] = anchor['texture_sha256']
            bindings[anchor['codec_entry']] = anchor['codec_entry_sha256']
            for row in anchor['rows'].values():
                bindings[row['full_proxy']['png']] = row['full_proxy']['png_sha256']
                for item in row['native']:
                    bindings[item['png']] = item['png_sha256']
                if 'editable_mask' in row:
                    bindings[row['editable_mask']] = row['editable_mask_sha256']
    for row in baseline['verified_rows']:
        bindings[row['png']] = row['png_sha256']
        source_plan = Path(row['png']).parents[2] / 'plan.json'
        plan = load(source_plan)
        for path, digest in plan['protected_asset_sha256'].items():
            assert sha(path) == digest, ('Source camera/material asset changed after baseline', path)
            bindings[path] = digest
    for panel in qa['panels']:
        bindings[panel['panel']] = panel['sha256']
    assert all(sha(path) == digest for path, digest in bindings.items())
    freeze = {'status': 'frozen_all_execution_inputs_before_first_of2560_gradients',
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'bindings': bindings,
              'new_gradients': 0, 'new_UE_frames_already_acquired': 92, 'total_new_UE_budget': 372,
              'new_test_RGB_reads': 0, 'validation_or_test_gradient_or_residuals': False}
    save(B / 'optimization_source_freeze.json', freeze)
    out = B / ('run_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_UTC'))
    out.mkdir(exist_ok=False)
    with (out / 'coordinator.log').open('x') as stream:
        proc = subprocess.Popen([PY, '-u', str(B / 'code/run_stage.py'), str(out)], cwd=B,
                                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    launch = {'pid': proc.pid, 'output': str(out), 'detached': True, 'steps': 2560, 'new_native_budget': 372,
              'source_sha256': sha(B / 'code/run_stage.py'), 'optimization_source_freeze_sha256': sha(B / 'optimization_source_freeze.json')}
    save(B / 'optimization_launch.json', launch)
    print(launch)


if __name__ == '__main__':
    main()
