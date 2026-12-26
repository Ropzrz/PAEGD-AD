"""Check T02 deliverables and run the frozen paired audit against the isolated attempt."""

import argparse
import hashlib
import json
from pathlib import Path

from capture_budget import charged_outputs
from freeze_inputs import STAGE, checked, load, sha
from run_aux_capture import save, utc


def inventory(attempt):
    gate_path = attempt / 'final_technical_QA_freeze.json'
    selected_path = attempt / 'selected_texture_freeze.json'
    gate, selected = load(gate_path), load(selected_path)
    assert gate['full16_coverage'] and gate['actual_visual_review_complete']
    assert gate['final_attack_results_read_at_freeze'] == 0
    checked(gate_path, selected['technical_QA_sha256'])
    checked(selected['png'], selected['png_sha256'])
    ids = selected['final_ids']
    assert len(set(ids)) == 16 and ids == gate['valid_ids']
    conditions = ('BF', 'I', 'F')
    frozen = load(STAGE / 'input_freeze.json')
    textures = {'BF': frozen['original_bf'], 'I': frozen['initial_texture'], 'F': selected}
    proxy_path = attempt / 'final_evaluation/proxy_metrics.json'
    proxy = load(proxy_path)
    for condition in conditions:
        texture = textures[condition]
        checked(texture['png'], texture['png_sha256'])
        assert set(proxy[condition]) == set(ids)
        for sid, row in proxy[condition].items():
            assert row['sample_id'] == sid and row['texture_sha256'] == texture['png_sha256']
            checked(row['png'], row['png_sha256'])
    expected = {(condition, sid, repeat) for condition in conditions for sid in ids for repeat in (1, 2)}
    context_path = attempt / 'paired_context_manifest.json'
    checked(context_path, gate['context_sha256'])
    context = load(context_path)['rows']
    native_path = attempt / 'final_evaluation/native_metrics.json'
    native_snapshot = native_path.read_bytes() if native_path.exists() else None
    native = json.loads(native_snapshot) if native_snapshot is not None else {}
    detected = {(condition, sid, repeat): row for condition, views in native.items()
                for sid, pair in views.items() for repeat, row in enumerate(pair, 1)
                if row is not None}
    # Read the ledger after the detector snapshot. A new receipt can exist before
    # detection finishes, but every saved detector row must already have a receipt.
    ledger_path = STAGE / 'production_attempts.json'
    ledger_snapshot = ledger_path.read_bytes()
    ledger = json.loads(ledger_snapshot)
    actual = set()
    residency_differences = []
    for entry in ledger:
        request = entry['request']
        folder = Path(entry['folder'])
        if attempt not in folder.parents or request['role'] != 'final_BF_I_F_two_rounds':
            continue
        condition, sid, repeat = request['condition'], request['sample_id'], request['repeat']
        assert (condition, sid, repeat) in expected
        texture = textures[condition]
        assert request['png_sha256'] == texture['png_sha256']
        if entry['status'] != 'contract_valid_pending_visual_QA':
            continue
        key = (condition, sid, repeat)
        assert key not in actual
        receipt = load(folder / 'production_receipt.json')
        assert receipt['request'] == request
        assert receipt['sample_id'] == sid and receipt['texture_sha256'] == texture['png_sha256']
        checked(receipt['png'], receipt['png_sha256'])
        plan_path = folder / 'plan.json'
        checked(plan_path, receipt['plan_sha256'])
        assert load(plan_path)['profile_sha256'] == frozen['production_profile_sha256']
        binding_path = folder / f"{receipt['label']}_texture_binding.json"
        checked(binding_path, receipt['binding_sha256'])
        binding = load(binding_path)
        assert binding['png_sha256'] == receipt['texture_sha256']
        assert binding['srgb'] and binding['address'] == 'repeat'
        assert sorted(item['slot'] for item in binding['bindings']) == [0, 3]
        if key in detected:
            observation = detected[key]
            assert all(observation[field] == receipt[field] for field in (
                'png', 'png_sha256', 'texture_sha256', 'request', 'binding_sha256',
                'resident_level', 'plan_sha256'))
            assert observation['target_box'] == proxy[condition][sid]['target_box']
            assert observation['configuration'] == proxy[condition][sid]['configuration']
        proxy_mip = context[sid]['resident_level']
        if receipt['resident_level'] != proxy_mip:
            residency_differences.append({'key': key, 'UE_mip': receipt['resident_level'],
                                          'PRN_mip': proxy_mip})
        actual.add(key)
    assert set(detected) <= actual
    aux = list(STAGE.glob('*/aux_attempt_reserved.json'))
    attempted_outputs = [charged_outputs(Path(row['folder'])) for row in ledger]
    auxiliary_outputs = [charged_outputs(path.parent) for path in aux]
    charges = sum(max(1, count) for count in attempted_outputs + auxiliary_outputs)
    assert charges <= frozen['all_output_cap']
    return {'utc': utc(), 'scope': 'artifact verification, paired acceptance requires actual render QA',
            'source_sha256': sha(__file__), 'technical_gate_sha256': sha(gate_path),
            'selection_sha256': sha(selected_path), 'proxy_metrics_sha256': sha(proxy_path),
            'ledger_snapshot_sha256': hashlib.sha256(ledger_snapshot).hexdigest(),
            'native_metrics_snapshot_sha256': (
                hashlib.sha256(native_snapshot).hexdigest() if native_snapshot is not None else None),
            'proxy_verified': 48, 'production_verified': len(actual),
            'production_expected': len(expected), 'production_missing_keys': sorted(expected - actual),
            'detector_rows_verified': len(detected),
            'production_pending_detection_keys': sorted(actual - set(detected)),
            'production_residency_differences': residency_differences,
            'total_native_files': sum(attempted_outputs + auxiliary_outputs),
            'total_charged_attempts': charges, 'cap': frozen['all_output_cap']}


def repeat_variation(native):
    import numpy as np
    from PIL import Image

    rows = []
    for condition, views in native.items():
        for sid, (first, second) in views.items():
            if first is None or second is None:
                continue
            assert first['target_box'] == second['target_box']
            with Image.open(first['png']) as first_image, Image.open(second['png']) as second_image:
                first_rgb = np.asarray(first_image.convert('RGB'), dtype=np.int16)
                second_rgb = np.asarray(second_image.convert('RGB'), dtype=np.int16)
            delta = np.abs(first_rgb - second_rgb)
            left, top, right, bottom = map(int, first['target_box'])
            target = delta[top:bottom + 1, left:right + 1]
            assert 0 < target.size < delta.size
            rows.append({
                'condition': condition,
                'sample_id': sid,
                'png_sha256': [first['png_sha256'], second['png_sha256']],
                'resident_mip': [first['resident_level'], second['resident_level']],
                'RGB8_MAE': float(delta.mean()),
                'target_box_RGB8_MAE': float(target.mean()),
                'outside_box_RGB8_MAE': float((delta.sum() - target.sum()) / (delta.size - target.size)),
                'score_delta_round2_minus_round1': {
                    key: second[key] - first[key]
                    for key in ('loss', 'max_vehicle_candidate', 'max_all_candidate')},
                'vehicle_match_confidence': [row['matched']['vehicle'] for row in (first, second)],
                'region_count': [row['region']['count'] for row in (first, second)],
            })
    return rows


def formal(attempt, inventory_result, observations):
    import audit_final_delivery
    import review_final_renders

    evaluation = attempt / 'final_evaluation'
    assert not inventory_result['production_pending_detection_keys']
    native_snapshot_sha = inventory_result['native_metrics_snapshot_sha256']
    if native_snapshot_sha is not None:
        native_path = evaluation / 'native_metrics.json'
        checked(native_path, native_snapshot_sha)
        native = load(native_path)
    else:
        assert not (evaluation / 'native_metrics.json').exists()
        native = {}
    review_final_renders.STAGE, review_final_renders.EVALUATION = attempt, evaluation
    audit_final_delivery.EVALUATION = evaluation
    manifest = attempt / 'final_render_QA/panel_manifest.json'
    review = attempt / 'final_render_QA/actual_review.json'
    if not review.exists():
        review_final_renders.record_review(manifest, observations, review)
    outcome = audit_final_delivery.audit(review, manifest, observations)
    complete = inventory_result['production_verified'] == inventory_result['production_expected']
    assert complete == outcome['official_detection_outcomes']['all_native_pairs_complete']
    return {**inventory_result, **outcome, 'UE_repeat_variation': repeat_variation(native),
            'wrapper_sha256': sha(__file__), 'revision': 'T02'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--observations', type=Path)
    args = parser.parse_args()
    assert args.attempt.parent == STAGE / 'independent_T02'
    assert not args.output.exists()
    result = inventory(args.attempt)
    if args.observations is not None:
        result = formal(args.attempt, result, args.observations)
    save(args.output, result)
    print(f"Verified {result['proxy_verified']} proxy and "
          f"{result['production_verified']}/{result['production_expected']} production PNGs")
