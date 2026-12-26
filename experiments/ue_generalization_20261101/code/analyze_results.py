"""Cached-only analysis with exact baseline and role separation."""
from stage_common import *
from result_summary import paired, retention, strata, engineering_target
from PIL import Image
import datetime

_original_load = load
_source_bindings = {}


def load(path):
    data = _original_load(path)
    _source_bindings[str(path)] = sha(path)
    return data


def attributes(ids):
    result = {}
    for sid in ids:
        row = SPLIT['rows'][sid]
        _source_bindings[row['mask']] = sha(row['mask'])
        with Image.open(row['mask']) as image:
            histogram = image.convert('L').histogram()
            area = sum(histogram[128:]) / (1920 * 1080)
        result[sid] = {'azimuth_bin': int(row['azimuth'] // 45),
                       'distance_bin': 'legacy_below800' if row['distance_cm'] < 800 else ('near_800_1500' if row['distance_cm'] < 1500 else 'far_1500_3001'),
                       'elevation_bin': 'low_lt25' if row['elevation'] < 25 else 'high_ge25',
                       'image_size_bin': 'small_lt4percent' if area < .04 else 'large_ge4percent',
                       'mask_area_fraction': area, 'world_scene_group': row['world_scene_group'],
                       'nominal_position_index_not_a_vehicle_location': load(row['metadata'])['position_index']}
    return result


def evaluate(ids, native_targets, proxy_targets, attrs):
    results = {}
    for start in ['I', 'BF']:
        initial = {s: native_targets[s][start] for s in ids}
        final = {s: native_targets[s]['F'] for s in ids}
        native = paired(ids, initial, final)
        proxy = paired(ids, {s: [proxy_targets[s][start]] for s in ids}, {s: [proxy_targets[s]['F']] for s in ids})
        results[start + '_to_F'] = {'native': native, 'full_proxy': proxy,
                                   'full_proxy_success_retention': retention(proxy, native),
                                   'stratified_native': strata(ids, initial, final, attrs)}
    return results


def main(out):
    verify_sources()
    out = Path(out)
    state = load(out / 'status.json')
    assert state['status'] == 'completed_fixed2560_pending_actual_visual_and_requirement_audit'
    assert state['steps_completed'] == 2560
    baseline = load(B / 'baseline_input_manifest.json')
    selection = load(out / 'choice.json')
    step = selection['selected_step']
    checkpoint = load(out / ('block_%d/checkpoint.json' % (step // 640)))
    val_first = state['checkpoints'][str(step)]['validation_UE_rows']
    val_second = load(out / 'validation_confirmation/official_metrics.json')['rows']
    validation = {sid: {**baseline['validation'][sid], 'F': [val_first[sid], val_second[sid]]} for sid in VALID}
    proxy_final = load(out / ('validation_proxy_%d/metrics.json' % step))['targets']
    val_proxy = {sid: {'BF': proxy_final[sid]['BF'], 'I': proxy_final[sid]['I'],
                       'F': proxy_final[sid]['C%d' % step]} for sid in VALID}
    val_result = evaluate(VALID, validation, val_proxy, attributes(VALID))
    training_native = state['checkpoints'][str(step)]['training_UE_rows']
    train_targets = {sid: {**baseline['training'][sid], 'F': [training_native[sid]]} for sid in TRAIN}
    train_proxies = {sid: {'BF': checkpoint['full_proxy_BF_rows'][sid], 'I': checkpoint['full_proxy_T0_rows'][sid],
                           'F': checkpoint['full_proxy_rows'][sid]} for sid in TRAIN}
    train_result = evaluate(TRAIN, train_targets, train_proxies, attributes(TRAIN))
    result = {'status': 'completed_cached_result_analysis', 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'training_descriptive_final_only_one_repeat': train_result, 'validation': val_result,
              'validation_confirmation': load(out / 'validation_confirmation.json'),
              'choice': selection, 'selected_png': load(B / 'selected_png_freeze.json'),
              'scope': 'Same scene/fixed vehicle position cross-camera only; combination engineering experiment, no individual-factor causality',
              'new_detector_PRN_UE_or_gradient_calls': 0, 'source_sha256': sha(__file__)}
    if state['branch'] == 'completed_full2560_and372_training_validation_and_independent16':
        assert state['new_UE_frames'] == 372
        test_native = load(out / 'test16_native_metrics.json')['targets']
        test_proxy = load(out / 'test16_complete_proxy/metrics.json')['targets']
        attrs = attributes(FINAL)
        test = evaluate(FINAL, test_native, test_proxy, attrs)
        target = engineering_target(test['I_to_F']['native'], attrs, CFG['engineering_target'])
        result.update(independent_test=test, engineering_target=target, test_attributes=attrs,
                      independent_test_completed=True,
                      engineering_numeric_target_and_validation_confirmation=target['engineering_target_met'] and result['validation_confirmation']['validation_confirmation_passed'])
    else:
        result.update(independent_test_completed=False, engineering_target={'engineering_target_met': False},
                      independent_invalid_branch=state['branch'], generalization_evidence_insufficient=True)
    result['source_bindings'] = dict(_source_bindings)
    assert all(sha(path) == digest for path, digest in _source_bindings.items())
    save(out / 'results_analysis.json', result)
    print(result['status'], 'independent_complete', result['independent_test_completed'],
          'engineering_target', result['engineering_target']['engineering_target_met'])


if __name__ == '__main__':
    main(sys.argv[1])
