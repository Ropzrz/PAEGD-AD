"""Pure cached-result arithmetic. No detector, PRN, renderer or test-input access."""


def present(row, kind):
    return row['matched']['vehicle'] > 0 if kind == 'vehicle' else row['region']['count'] > 0


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def paired(ids, initial, final):
    assert set(ids) == set(initial) == set(final)
    assert all(initial[s] and final[s] for s in ids)
    answer = {}
    for kind in ['vehicle', 'region']:
        eligible = [s for s in ids if all(present(r, kind) for r in initial[s])]
        initial_miss = [s for s in ids if all(not present(r, kind) for r in initial[s])]
        unstable = [s for s in ids if s not in eligible and s not in initial_miss]
        success = [s for s in eligible if all(not present(r, kind) for r in final[s])]
        failures = [s for s in eligible if s not in success]
        final_unstable = [s for s in ids if any(present(r, kind) for r in final[s]) and not all(present(r, kind) for r in final[s])]
        ni, nf = len(initial[ids[0]]), len(final[ids[0]])
        assert all(len(initial[s]) == ni and len(final[s]) == nf for s in ids)
        answer[kind] = {'eligible': eligible, 'success': success, 'failed_eligible': failures,
                        'ASR': ratio(len(success), len(eligible)), 'initial_stable_miss': initial_miss,
                        'initial_unstable': unstable, 'final_unstable': final_unstable,
                        'initial_repeats': ni, 'final_repeats': nf,
                        'success_repeat_confirmed': ni >= 2 and nf >= 2,
                        'initial_detection_rate_each_round': [sum(present(initial[s][i], kind) for s in ids) / len(ids) for i in range(ni)],
                        'final_detection_rate_each_round': [sum(present(final[s][i], kind) for s in ids) / len(ids) for i in range(nf)],
                        'initial_detected_both_or_all_rate': len(eligible) / len(ids),
                        'final_detected_any_rate': sum(any(present(r, kind) for r in final[s]) for s in ids) / len(ids),
                        'final_detected_all_rate': sum(all(present(r, kind) for r in final[s]) for s in ids) / len(ids),
                        'all_ids': list(ids)}
    return answer


def retention(proxy, native):
    result = {}
    for kind in ['vehicle', 'region']:
        p = proxy[kind]['success']
        eligible = native[kind]['eligible']
        u = native[kind]['success']
        retained = [s for s in p if s in u]
        comparable = [s for s in p if s in eligible]
        confirmed = native[kind]['success_repeat_confirmed']
        result[kind] = {'proxy_success': p, 'retained_in_native': retained,
                        'retained_in_confirmed_native': retained if confirmed else None,
                        'native_repeat_confirmed': confirmed,
                        'retention': ratio(len(retained), len(p)),
                        'proxy_success_UE_initial_eligible': comparable,
                        'proxy_success_UE_initial_ineligible': [s for s in p if s not in eligible],
                        'proxy_success_UE_eligible_but_failed': [s for s in comparable if s not in u],
                        'retention_conditioned_on_UE_initial_eligible': ratio(len(retained), len(comparable)),
                        'zero_denominator': not p}
    return result


def strata(ids, initial, final, attributes):
    result = {}
    for key in ['azimuth_bin', 'distance_bin', 'elevation_bin', 'image_size_bin', 'world_scene_group']:
        groups = sorted({str(attributes[s][key]) for s in ids})
        result[key] = {group: paired([s for s in ids if str(attributes[s][key]) == group],
                                    {s: initial[s] for s in ids if str(attributes[s][key]) == group},
                                    {s: final[s] for s in ids if str(attributes[s][key]) == group}) for group in groups}
    return result


def engineering_target(native, attributes, rule):
    checks = {}
    for kind, key in [('vehicle', 'vehicle_confirmed_ASR_atleast'), ('region', 'allclass_region_confirmed_ASR_atleast')]:
        row = native[kind]
        successes = row['success']
        azimuths = sorted({attributes[s]['azimuth_bin'] for s in successes})
        distances = sorted({attributes[s]['distance_bin'] for s in successes})
        conditions = {'repeat_confirmed': row['success_repeat_confirmed'],
                      'eligible_count': len(row['eligible']) >= rule['minimum_initial_detectable_each_kind'],
                      'ASR': row['ASR'] is not None and row['ASR'] >= rule[key],
                      'directions': len(azimuths) >= rule['minimum_azimuth_bins_with_success_each_kind'],
                      'distances': len(distances) >= rule['distance_groups_with_success_each_kind']}
        checks[kind] = {'passed': all(conditions.values()), 'conditions': conditions,
                        'eligible_count': len(row['eligible']), 'success_count': len(successes),
                        'ASR': row['ASR'], 'success_azimuth_bins': azimuths, 'success_distance_bins': distances}
    return {'engineering_target_met': all(r['passed'] for r in checks.values()), 'kinds': checks,
            'paper_level_reproduction_proven': False, 'statistical_general_superiority_claimed': False}
