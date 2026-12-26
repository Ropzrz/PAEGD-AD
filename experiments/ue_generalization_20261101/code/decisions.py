"""Eight validation views only: fixed rank and unique repeat confirmation."""
import math


def present(row, kind):
    return row['matched']['vehicle'] > 0 if kind == 'vehicle' else row['region']['count'] > 0


def judge(reference, candidate):
    assert set(reference) == set(candidate) and len(reference) == 8
    new = {'vehicle': [], 'region': []}
    protected, degradation = [], []
    details = {}
    for sid, base in reference.items():
        assert len(base) == 2
        row = candidate[sid]
        details[sid] = {}
        for kind in new:
            eligible = all(present(item, kind) for item in base)
            stable_clear = all(not present(item, kind) for item in base)
            if eligible and not present(row, kind):
                new[kind].append(sid)
            if stable_clear and present(row, kind):
                protected.append({'sample_id': sid, 'kind': kind})
            details[sid][kind] = {'initial_eligible': eligible, 'initial_stable_clear': stable_clear,
                                  'candidate_present': present(row, kind)}
        for key in ['max_vehicle_candidate', 'max_all_candidate']:
            values = [r[key] for r in base]
            margin = .03 + max(.01, 2 * abs(values[0] - values[1]))
            ceiling = max(values) + margin
            if not math.isfinite(row[key]) or row[key] > ceiling:
                degradation.append({'sample_id': sid, 'metric': key, 'value': row[key], 'ceiling': ceiling})
            details[sid][key] = {'baseline': values, 'margin': margin, 'ceiling': ceiling, 'candidate': row[key]}
    rank = [len(protected), len(degradation), -len(new['region']), -len(new['vehicle']),
            max(r['max_all_candidate'] for r in candidate.values()),
            sum(r['max_all_candidate'] for r in candidate.values()) / 8]
    return {'accepted': not protected and not degradation and any(new.values()), 'new_success': new,
            'protected_clear_failures': protected, 'per_view_raw_failures': degradation,
            'per_view': details, 'rank_without_step': rank, 'sample_count': 8}


def choose(reference, candidates):
    assert sorted(map(int, candidates)) == [640, 1280, 1920, 2560]
    decisions = {str(step): judge(reference, rows) for step, rows in candidates.items()}
    key = min(decisions, key=lambda k: (*decisions[k]['rank_without_step'], int(k)))
    return {'selected_step': int(key), 'selected_candidate_accepted': decisions[key]['accepted'],
            'all_candidates': decisions, 'training_success_used_for_selection': False,
            'failed_acceptance_not_hidden_by_selection': True}


def confirmation(reference, pairs):
    assert set(reference) == set(pairs) and all(len(rows) == 2 for rows in pairs.values())
    rounds = [judge(reference, {sid: rows[i] for sid, rows in pairs.items()}) for i in range(2)]
    common = {kind: [sid for sid in reference if all(present(row, kind) for row in reference[sid])
                     and all(not present(row, kind) for row in pairs[sid])] for kind in ['vehicle', 'region']}
    return {'validation_confirmation_passed': all(r['accepted'] for r in rounds) and any(common.values()),
            'confirmed_new_success': common, 'rounds': rounds, 'alternate_candidate_allowed': False,
            'independent_test_still_required_by_frozen_protocol': True}
