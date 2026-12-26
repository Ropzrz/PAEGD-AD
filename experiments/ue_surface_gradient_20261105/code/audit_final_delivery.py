"""Reconcile final paired detections with actual render QA and missing observations."""

import argparse
from pathlib import Path
import tempfile

from freeze_inputs import load, sha
from review_final_renders import CONDITIONS, EVALUATION, record_review, sources
from run_aux_capture import save
from surface_metrics import final_outcomes


def coverage(ids, proxy, native, kind):
    """Keep BF eligibility separate from completeness of I and F."""
    def present(row):
        return row['matched']['vehicle'] > 0 if kind == 'vehicle' else row['region']['count'] > 0

    def state(condition, sid):
        pair = native[condition][sid]
        if any(row is None for row in pair):
            return None
        return not present(proxy[condition][sid]) and all(not present(row) for row in pair)

    cohort, unknown_bf = [], []
    for sid in ids:
        if not present(proxy['BF'][sid]):
            continue
        pair = native['BF'][sid]
        if any(row is not None and not present(row) for row in pair):
            continue
        if None in pair:
            unknown_bf.append(sid)
        else:
            cohort.append(sid)
    outcome = {name: [] for name in ('added', 'lost', 'retained', 'still_present', 'unknown_I', 'unknown_F')}
    for sid in cohort:
        before, after = state('I', sid), state('F', sid)
        if before is None:
            outcome['unknown_I'].append(sid)
        if after is None:
            outcome['unknown_F'].append(sid)
        if before is None or after is None:
            continue
        if before:
            outcome['retained' if after else 'lost'].append(sid)
        else:
            outcome['added' if after else 'still_present'].append(sid)
    known_net = len(outcome['added']) - len(outcome['lost'])
    return {**outcome, 'BF_eligible': cohort, 'unknown_BF_eligibility': unknown_bf,
            'known_net_gain': known_net,
            'net_gain': None if unknown_bf or outcome['unknown_I'] or outcome['unknown_F'] else known_net}


def audit(review, panel_manifest, observations):
    # Recompute the review binding so a detached or stale decision cannot certify a result.
    with tempfile.TemporaryDirectory() as folder:
        rebuilt = Path(folder) / 'review.json'
        record_review(panel_manifest, observations, rebuilt)
        actual, expected = load(review), load(rebuilt)
        assert {k: v for k, v in actual.items() if k != 'utc'} == {
            k: v for k, v in expected.items() if k != 'utc'}
    ids = list(sources())
    proxy = load(EVALUATION / 'proxy_metrics.json')
    native_path = EVALUATION / 'native_metrics.json'
    native = load(native_path) if native_path.is_file() else {
        c: {sid: [None, None] for sid in ids} for c in CONDITIONS}
    detected = final_outcomes(ids, proxy, native)
    pending = load(EVALUATION / 'results_pending_actual_render_QA.json')
    assert all(pending[key] == value for key, value in detected.items())
    net = {kind: coverage(ids, proxy, native, kind) for kind in ('vehicle', 'region')}
    if detected['all_native_pairs_complete']:
        for kind, result in net.items():
            assert result['net_gain'] == detected['net_I_to_F_on_BF_cohort'][kind]['net_gain_count']
    technical_passed = not actual['technical_issues'] and not actual['missing_native']
    return {'final_ids': ids, 'actual_render_review_sha256': sha(review),
            'source_sha256': sha(__file__), 'official_detection_outcomes': detected,
            'net_gain_with_observation_coverage': net,
            'technical_issues': actual['technical_issues'], 'missing_native': actual['missing_native'],
            'technical_complete': technical_passed,
            'engineering_accepted': detected['engineering_accepted'] if technical_passed else None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--panel-manifest', type=Path, required=True)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    result = audit(args.review, args.panel_manifest, args.observations)
    save(args.output, result)
