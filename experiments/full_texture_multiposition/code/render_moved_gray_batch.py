"""Continue the frozen 44-view neutral queue after actual witness review."""
import argparse
import fcntl
from pathlib import Path
import shutil
import sys

from native_launch_lock import admitted_native_launch
from render_gray_witnesses import inspect, read


WAITING = 'waiting_for_idle_GPU_20000MiB_60s'
COMPLETE = 'completed_awaiting_quality_and_memory_review'


def prior_status(folder):
    path = folder / 'status.json'
    return read(path)['status'] if path.exists() else None


def is_no_output_oom(folder, plan):
    label = plan['jobs'][0]['label']
    log = folder / (label + '_engine.log')
    if not log.is_file() or any((folder / 'images').rglob('*.png')):
        return False
    content = log.read_text(errors='replace').lower()
    return any(signature in content for signature in (
        'vk_error_out_of_device_memory', 'out of memory on vulkan; memorytypeindex='))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('plans', type=Path)
    parser.add_argument('witness_review', type=Path)
    parser.add_argument('--shared-P02', action='store_true', dest='shared_p02')
    args = parser.parse_args()
    experiments = args.root / 'experiments'
    sys.path[:0] = [str(experiments / 'ue_surface_gradient_20261105/code'),
                    str(experiments / 'prn_ue_loop_20261103/code/native_adapter')]
    from draw_capture_core import render
    from freeze_inputs import sha
    from run_aux_capture import BASE, idle_gpu, save
    lock_path = BASE / 'guarded_collection.lock'
    shared = None

    queue_path = args.plans / 'queue.json'
    queue = read(queue_path)
    ids = queue['views']
    assert len(ids) == len(set(ids)) == 44
    review = read(args.witness_review)
    assert review['queue_sha256'] == sha(queue_path) and review['visual_review_complete']
    witness_ids = {}
    for sid in ids:
        role = read(args.plans / sid / 'plan.json')['stage_request']['role']
        witness_ids.setdefault(role, sid)
    assert set(review['witnesses']) == set(witness_ids.values())
    for sid, row in review['witnesses'].items():
        assert row['passed']
        assert row['receipt_sha256'] == sha(args.plans / sid / 'witness_receipt.json')
    journal = args.plans / 'batch_worker.json'
    if journal.exists():
        old = read(journal)
        assert old['witness_review_sha256'] == sha(args.witness_review)
    results = {}

    def status(name, **fields):
        save(journal, {'status': name, 'witness_review_sha256': sha(args.witness_review),
                       'completed_or_failed': results, **fields})

    def attempt(folder, plan):
        original = prior_status(folder)
        if original != COMPLETE:
            if original not in (None, WAITING):
                return None
            def before_render():
                state = folder / 'status.json'
                if state.exists():
                    assert prior_status(folder) == WAITING
                    state.rename(folder / 'waiting_status.json')
            try:
                if shared:
                    shared.render(folder, plan, before_render)
                else:
                    with admitted_native_launch(folder, lock_path, idle_gpu) as gpu:
                        before_render()
                        render(folder, preflight_callback=lambda *_: gpu)
            except Exception:
                if is_no_output_oom(folder, plan):
                    return None
                raise
        return inspect(folder, plan, sha)

    with (args.plans / 'witness_worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.shared_p02:
            from shared_production_gate import SharedProductionGate
            shared = SharedProductionGate(args.root, args.plans, lock_path)
        try:
            for sid in ids:
                folder = args.plans / sid
                if sid in review['witnesses']:
                    results[sid] = {'status': 'reused_witness',
                                    'receipt': str(folder / 'witness_receipt.json')}
                    continue
                plan_file = folder / 'plan.json'
                plan = read(plan_file)
                assert plan['stage_request']['view_id'] == sid
                assert plan['profile_sha256'] == queue['production_profile_sha256']
                receipt = folder / 'batch_receipt.json'
                status('capturing_or_waiting', active_view=sid)
                if not receipt.exists():
                    row = attempt(folder, plan)
                    if row is None and is_no_output_oom(folder, plan):
                        retry = folder / 'recovery01'
                        retry.mkdir(exist_ok=True)
                        retry_plan = retry / 'plan.json'
                        if not retry_plan.exists():
                            shutil.copyfile(plan_file, retry_plan)
                        assert sha(retry_plan) == sha(plan_file)
                        row = attempt(retry, plan)
                    if row is None:
                        results[sid] = {'status': 'unavailable_after_recorded_attempt'}
                        continue
                    save(receipt, row)
                result = read(receipt)
                assert result['view_id'] == sid and sha(Path(result['png'])) == result['sha256']
                results[sid] = {'status': 'rendered_pending_visual', 'receipt': str(receipt)}
            status('complete_pending_cohort_visual_QA')
        except Exception as exc:
            status('stopped_pending_review', error=str(exc))
            raise


if __name__ == '__main__':
    main()
