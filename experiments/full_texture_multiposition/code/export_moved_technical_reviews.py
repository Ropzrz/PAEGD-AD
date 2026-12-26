"""Bind actual panel review to the moved training and independent position records."""
import argparse
from pathlib import Path

from plan_final_production import read, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plans', type=Path)
    parser.add_argument('cohort_worker', type=Path)
    parser.add_argument('visual_review', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    queue_path = args.plans / 'queue.json'
    ids = read(queue_path)['views']
    cohort, visual = map(read, (args.cohort_worker, args.visual_review))
    assert cohort['status'] == 'ready_for_moved_cohort_visual_QA'
    assert visual['cohort_worker_sha256'] == sha(args.cohort_worker) and visual['actual_visual_QA_complete']
    assert visual['detector_results_read'] == 0
    ready, excluded = cohort['ready'], cohort['excluded']
    assert set(ready).isdisjoint(excluded) and set(ready) | set(excluded) == set(ids)
    assert set(visual['views']) == set(ready)
    holdout, training, training_excluded = {}, {}, {}
    for sid in ids:
        plan = read(args.plans / sid / 'plan.json')
        role = plan['stage_request']['role']
        if sid in excluded:
            result = {'passed': False, 'reason': excluded[sid]}
        else:
            row = ready[sid]
            decision = visual['views'][sid]
            assert row['role'] == role
            assert sha(row['panel']) == row['panel_sha256'] == decision['panel_sha256']
            assert sha(row['context']) == row['context_sha256']
            assert decision['reviewed_full_frame_and_vehicle']
            passed = row['numeric_QA_passed'] and decision['passed']
            if role == 'train_new':
                passed = passed and row.get('uv_numeric_passed', False) and decision.get('UV_review_passed', False)
            if passed:
                result = {'passed': True, 'visual_review_complete': True, 'context': row['context'],
                          'context_sha256': row['context_sha256']}
            else:
                result = {'passed': False, 'reason': decision.get('technical_reason') or
                          ('geometry correspondence failed' if not row['numeric_QA_passed'] else 'UV QA failed')}
            if passed and role == 'train_new':
                assert sha(row['uv_panel']) == row['uv_panel_sha256'] == decision['uv_panel_sha256']
                uv_report_path = Path(row['uv_report'])
                assert sha(uv_report_path) == row['uv_report_sha256'] == decision['uv_report_sha256']
                uv_report = read(uv_report_path)
                surface = uv_report_path.parent / 'visible_surface.npz'
                assert sha(surface) == uv_report['visible_surface_sha256']
                training[sid] = {'visual_QA_passed': True, 'context': row['context'],
                                 'context_sha256': row['context_sha256'],
                                 'surface': {'path': str(surface), 'sha256': sha(surface),
                                             'numeric_QA_sha256': sha(uv_report_path)}}
        if role.startswith('heldout_'):
            holdout[sid] = result
        elif not result['passed']:
            training_excluded[sid] = result['reason']
    assert len(holdout) == 32 and len(training) + len(training_excluded) == 12
    args.output.mkdir(exist_ok=False)
    provenance = {'queue_sha256': sha(queue_path), 'detector_results_read': 0,
                  'cohort_worker_sha256': sha(args.cohort_worker), 'visual_review_sha256': sha(args.visual_review)}
    write(args.output / 'holdout_technical_review.json', {**provenance, 'views': holdout})
    write(args.output / 'moved_training_technical_review.json', {**provenance, 'role': 'train_new_only',
          'technical_QA_complete': True, 'admitted': training, 'excluded': training_excluded})


if __name__ == '__main__':
    main()
