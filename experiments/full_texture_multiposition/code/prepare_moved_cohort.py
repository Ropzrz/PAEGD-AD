"""Collect technical channels for the reviewed, fixed moved-view candidate pool."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from initial_original_scores import admit


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('gray_review', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    e = root / 'experiments'
    stage = e / 'full_texture_multiposition'
    plans = stage / 'native_gray_plans'
    queue_path = plans / 'queue.json'
    followup = stage / 'training_witness_followup'
    witness = read(followup / 'status.json')
    assert witness['status'] == 'ready_for_visual_and_UV_alignment_QA'
    review = read(args.gray_review)
    queue = read(queue_path)
    assert review['queue_sha256'] == sha(queue_path) and review['actual_visual_QA_complete']
    assert review['detector_results_read'] == 0
    assert set(review['views']) == set(queue['views']) and len(queue['views']) == 44
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / 'cohort_worker.json'
    binding = sha(args.gray_review)
    results = {}
    excluded = {}

    def status(name, **fields):
        temp = out / 'cohort_worker.tmp'
        temp.write_text(json.dumps({'status': name, 'gray_review_sha256': binding, 'ready': results,
                                    'excluded': excluded, **fields}, indent=2))
        temp.replace(receipt_path)

    def execute(name, folder, cmd, env=None):
        for run_index in range(100):
            log_path = folder / f'{name}_{run_index:02d}.log'
            if not log_path.exists():
                break
        else:
            raise RuntimeError(f'Too many attempts for {name}')
        with log_path.open('x') as log:
            child = subprocess.Popen([sys.executable, *map(str, cmd)], cwd=stage, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            status(name, active_view=folder.name, child_pid=child.pid, log=str(log_path))
            if child.wait():
                raise RuntimeError(f'{name} failed: {log_path}')

    def auxiliary(kind, plan, folder, reused):
        target = reused / kind if reused else folder / kind
        if kind == 'uv' and reused:
            target = reused / 'uv_linear_retry01'
        existing = target / 'status.json'
        if existing.exists() and read(existing)['status'] == 'passed':
            request = read(target / 'request.json')
            assert request['manifest_sha256'] == read(plan)['jobs'][0]['manifest_sha256']
            assert request['sample_id'] == folder.name and request['mode'] == 'capture'
            return target / 'receipt.json'
        if target.exists():
            raise RuntimeError(f'Incomplete or failed {kind} attempt needs review: {target}')
        preflight = stage / ('moved_geometry_preflight' if kind == 'geometry' else 'uv_moved_preflight_retry01')
        execute(kind, folder, [stage / 'code/render_moved_uv.py', root, plan, target, '--pass-kind', kind,
                               '--preflight-receipt', preflight / 'receipt.json'])
        return target / 'receipt.json'

    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt_path.exists():
            assert read(receipt_path)['gray_review_sha256'] == binding
        try:
            for sid in queue['views']:
                decision = review['views'][sid]
                if not decision['passed']:
                    assert decision['technical_reason']
                    excluded[sid] = decision['technical_reason']
                    continue
                plan = plans / sid / 'plan.json'
                role = read(plan)['stage_request']['role']
                gray = Path(decision['receipt']).resolve()
                assert gray.resolve().parent == plan.parent.resolve()
                assert gray.name in ('witness_receipt.json', 'batch_receipt.json')
                assert sha(gray) == decision['receipt_sha256']
                gray_data = read(gray)
                assert gray_data['view_id'] == sid and sha(gray_data['png']) == gray_data['sha256']
                folder = out / sid
                folder.mkdir(exist_ok=True)
                reused = followup if sid == witness['view'] else None
                geometry_receipt = auxiliary('geometry', plan, folder, reused)
                context_dir = (reused or folder) / 'context'
                context = context_dir / 'context.json'
                if not context.exists():
                    status('waiting_for_context_GPU', active_view=sid)
                    gpu = admit()
                    execute('context', folder, [stage / 'code/build_moved_context.py', root, plan, gray,
                                                geometry_receipt, context_dir],
                            {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu['uuid']})
                data = read(context)
                assert data['sample_id'] == sid and data['role'] == role
                assert data['source_bindings'][str(gray)] == sha(gray)
                assert data['source_bindings'][str(geometry_receipt)] == sha(geometry_receipt)
                panel = folder / 'qa_panel.png'
                if not panel.exists():
                    execute('qa_panel', folder, [stage / 'code/build_moved_qa_panel.py', context, panel])
                row = {'role': role, 'context': str(context), 'context_sha256': sha(context),
                       'panel': str(panel), 'panel_sha256': sha(panel), 'numeric_QA_passed': data['numeric_QA_passed']}
                if role == 'train_new' and data['numeric_QA_passed']:
                    uv = auxiliary('uv', plan, folder, reused)
                    numeric = folder / 'uv_numeric'
                    report = numeric / 'numeric_QA.json'
                    if not report.exists():
                        # A numerical QA failure still produces a report and is a technical exclusion.
                        cmd = [sys.executable, str(e / 'ue_surface_gradient_20261105/code/verify_visible_uv_linear.py'),
                               '--receipt', str(uv), '--geometry', data['geometry'],
                               '--mask', data['inputs']['target_mask']['path'],
                               '--rgb', data['inputs']['gray']['path'], '--output', str(numeric)]
                        status('UV_alignment', active_view=sid)
                        run = subprocess.run(cmd, cwd=stage, capture_output=True, text=True)
                        (folder / 'uv_numeric.log').write_text(run.stdout + run.stderr)
                        if not report.exists() or run.returncode not in (0, 1):
                            raise RuntimeError(f'UV QA did not produce a technical report for {sid}')
                    row['uv_report'] = str(report)
                    row['uv_report_sha256'] = sha(report)
                    uv_record = read(report)
                    row['uv_numeric_passed'] = uv_record['passed']
                    if uv_record['passed']:
                        surface = numeric / 'visible_surface.npz'
                        assert sha(surface) == uv_record['visible_surface_sha256']
                        uv_panel = folder / 'uv_qa_panel.png'
                        if not uv_panel.exists():
                            execute('UV_QA_panel', folder, [stage / 'code/build_moved_qa_panel.py', context,
                                                            uv_panel, '--uv-surface', surface])
                        row.update(uv_panel=str(uv_panel), uv_panel_sha256=sha(uv_panel))
                results[sid] = row
                status('building_cohort')
            status('ready_for_moved_cohort_visual_QA')
        except Exception as exc:
            status('stopped_pending_review', error=str(exc))
            raise


if __name__ == '__main__':
    main()
