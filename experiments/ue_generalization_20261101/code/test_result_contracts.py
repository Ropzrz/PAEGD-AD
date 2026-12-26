"""Test the new repeated/groupped acceptance arithmetic with synthetic records only."""
from stage_common import *
from result_summary import paired, retention, engineering_target
from decisions import choose, judge, confirmation
import datetime


def row(on, raw=.8):
    return {'matched': {'vehicle': .8 if on else 0}, 'region': {'count': int(on)},
            'max_vehicle_candidate': raw, 'max_all_candidate': raw}


def main():
    ids = ['detected_then_cleared', 'initial_miss', 'unstable_initial', 'unstable_final']
    initial = {ids[0]: [row(True), row(True)], ids[1]: [row(False), row(False)],
               ids[2]: [row(True), row(False)], ids[3]: [row(True), row(True)]}
    final = {ids[0]: [row(False), row(False)], ids[1]: [row(False), row(False)],
             ids[2]: [row(False), row(False)], ids[3]: [row(True), row(False)]}
    results = paired(ids, initial, final)
    for kind in ['vehicle', 'region']:
        assert results[kind]['eligible'] == [ids[0], ids[3]]
        assert results[kind]['success'] == [ids[0]] and results[kind]['ASR'] == .5
        assert results[kind]['initial_stable_miss'] == [ids[1]]
        assert results[kind]['initial_unstable'] == [ids[2]] and results[kind]['final_unstable'] == [ids[3]]
    zero = paired(['x'], {'x': [row(False), row(False)]}, {'x': [row(False), row(False)]})
    assert zero['vehicle']['ASR'] is None and retention(zero, zero)['vehicle']['retention'] is None
    proxy = paired(ids, {s: [row(True)] for s in ids}, {s: [row(False)] for s in ids})
    keep = retention(proxy, results)['vehicle']
    assert keep['retention'] == .25 and keep['retention_conditioned_on_UE_initial_eligible'] == .5
    assert keep['proxy_success_UE_initial_ineligible'] == [ids[1], ids[2]]
    descriptive = paired(['x'], {'x': [row(True)]}, {'x': [row(False)]})
    assert retention(descriptive, descriptive)['vehicle']['retained_in_confirmed_native'] is None
    attrs = {s: {'azimuth_bin': 0, 'distance_bin': 'near'} for s in ids}
    assert not engineering_target(results, attrs, CFG['engineering_target'])['engineering_target_met']
    # 50% alone is insufficient: explicitly require12 eligible and multiple directions/distances.
    ids16 = [str(i) for i in range(16)]
    baseline = {s: [row(True), row(True)] for s in ids16}
    success = {s: [row(int(s) >= 8), row(int(s) >= 8)] for s in ids16}
    attrs16 = {s: {'azimuth_bin': int(s) // 2, 'distance_bin': 'near' if int(s) % 2 == 0 else 'far'} for s in ids16}
    assert engineering_target(paired(ids16, baseline, success), attrs16, CFG['engineering_target'])['engineering_target_met']
    validation_ids = [str(i) for i in range(8)]
    reference = {s: [row(True), row(True)] for s in validation_ids}
    poor = {s: row(True) for s in validation_ids}
    good = {s: row(False, .1) for s in validation_ids}
    failed = {**good, validation_ids[-1]: row(True, .99)}
    assert judge(reference, good)['accepted'] and not judge(reference, failed)['accepted']
    selection = choose(reference, {'640': failed, '1280': poor, '1920': good, '2560': good})
    assert selection['selected_step'] == 1920
    assert not confirmation(reference, {s: [good[s], failed[s]] for s in validation_ids})['validation_confirmation_passed']
    evidence = {'status': 'passed', 'source_sha256': sha(__file__),
                'checks': ['stable initial eligibility,initial miss exclusion,no majority confirmation',
                           'zero denominators are N/A and retention reports UE initial-ineligible proxy cases',
                           'single-repeat training evidence never labeled repeated confirmation',
                           'engineering50percent additionally requires eligible count,directions and distances',
                           'validation single-view failures cannot be hidden by average,rank tie picks earliest'],
                'new_detector_PRN_UE_or_texture_updates': 0,
                'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    save(B / 'evidence/result_contract_tests.json', evidence)
    print(evidence['status'], len(evidence['checks']))


if __name__ == '__main__':
    main()
