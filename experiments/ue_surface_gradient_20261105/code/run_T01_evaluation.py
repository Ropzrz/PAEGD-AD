"""Seal or evaluate the approved, isolated T01 cohort."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import time
import traceback

from freeze_inputs import STAGE, checked, load, sha
from run_aux_capture import save, utc
from run_T01_technical import SID, T01, configure_capture, verify

GATE = T01 / 'final_technical_QA_freeze.json'
SELECTED = T01 / 'selected_texture_freeze.json'
CONTEXT = T01 / 'pool_context_manifest.json'
OUTPUT = T01 / 'final_evaluation'


def seal(observations):
    verify()
    assert not GATE.exists() and not SELECTED.exists() and not OUTPUT.exists()
    assert not (STAGE / 'final_evaluation').exists()
    assert load(T01 / 'technical_status.json')['status'] == 'waiting_for_actual_2693_technical_review'
    original_path = STAGE / 'final_technical_QA_stop.json'
    original = load(original_path)
    original_context = STAGE / 'pool_context_manifest.json'
    checked(original_context, original['context_sha256'])
    added_context = T01 / 'pool_context_manifest.json'
    # The builder's one-row context stays immutable. Write the merged context to a separate file.
    merged_path = T01 / 'paired_context_manifest.json'
    panels_path = T01 / 'panels/panel_manifest.json'
    panels, note = load(panels_path), load(observations)
    checked(added_context, panels['context_sha256'])
    checked(panels_path, note['panel_manifest_sha256'])
    assert panels['ids'] == [SID] and len(panels['panels']) == 2
    assert note['actual_full_frame_and_ROI_review'] is True and note['note'].strip()
    assert isinstance(note['composition_passed'], bool) and isinstance(note['foreground_passed'], bool)
    assert set(note['viewed_panel_SHA256']) == {item['sha256'] for item in panels['panels']}
    for item in panels['panels']:
        checked(item['panel'], item['sha256'])
        for image in item['source_images'][SID]:
            checked(image['png'], image['sha256'])
    added = load(added_context)['rows'][SID]
    for path, digest in ((added['geometry'], added['geometry_sha256']),
                         (added['camera_cache'], added['camera_cache_sha256']),
                         (added['gray_receipt'], added['gray_receipt_sha256'])):
        checked(path, digest)
    approval = load(T01 / 'authorization.json')
    ids = approval['candidate_order_before_any_attack_reads']
    result = {'revision': 'T01', 'old_stop_sha256': sha(original_path), 'actual_visual_review_complete': True,
              'final_attack_results_read_at_freeze': 0, 'authorization_sha256': sha(T01 / 'authorization.json'),
              'observations_sha256': sha(observations), 'panel_manifest_sha256': sha(panels_path)}
    passed = added['numeric_geometry_gate_passed'] and note['composition_passed'] and note['foreground_passed']
    if not passed:
        save(T01 / 'final_technical_QA_stop.json', {**result, 'status': 'T01_2693_technical_stop', '2693': note})
        return False
    assert len(ids) == len(set(ids)) == 16 and ids[-1] == SID
    assert set(ids[:-1]) <= set(original['technical_pass_ids'])
    assert not {'2410', '4108'} & set(ids)
    freeze = T01 / 'evaluation_inputs.json'
    by_id = {view['sample_id']: view for view in load(freeze)['final_pool']}
    cells = [(by_id[sid]['azimuth_bin'], by_id[sid]['near']) for sid in ids]
    assert len(set(cells)) == 16
    rows = load(original_context)['rows']
    selected_rows = {sid: added if sid == SID else rows[sid] for sid in ids}
    for row in selected_rows.values():
        for file in row['inputs'].values():
            checked(file['path'], file['sha256'])
        for path, digest in ((row['geometry'], row['geometry_sha256']),
                             (row['camera_cache'], row['camera_cache_sha256']),
                             (row['gray_receipt'], row['gray_receipt_sha256'])):
            checked(path, digest)
    save(merged_path, {'status': 'T01_merged_technical_contexts', 'rows': selected_rows,
                       'pool_ids': ids, 'source_context_sha256': [sha(original_context), sha(added_context)]})
    result.update(status='T01_final_technical_admission', full16_coverage=True, valid_ids=ids,
                  coverage_cells=cells, context_sha256=sha(merged_path), input_freeze_sha256=sha(freeze),
                  per_view={sid: note if sid == SID else original['per_view'][sid] for sid in ids})
    save(GATE, result)
    from run_fixed_optimization_vulkan import read_execution_freeze
    choice_path = STAGE / 'run/choice.json'
    choice = load(choice_path)
    assert choice['steps_completed'] == 960 and choice['method_frozen']
    assert choice['source_freeze_sha256'] == read_execution_freeze()
    checked(choice['png'], choice['png_sha256'])
    checked(choice['codec_entry'], choice['codec_entry_sha256'])
    save(SELECTED, {**choice, 'revision': 'T01', 'choice_sha256': sha(choice_path),
                    'technical_QA_sha256': sha(GATE), 'final_ids': ids,
                    'created_utc': utc(), 'final_attack_reads_before_freeze': 0})
    return True


def evaluation(phase):
    verify()
    source_file = T01 / 'evaluation_sources.json'
    for path, digest in load(source_file)['bindings'].items():
        checked(path, digest)
    gate, selected = load(GATE), load(SELECTED)
    assert selected['technical_QA_sha256'] == sha(GATE) and selected['final_ids'] == gate['valid_ids']
    checked(T01 / 'paired_context_manifest.json', gate['context_sha256'])
    import production_capture
    import run_independent_split_R01 as runner
    import surface_metrics
    import surface_prior

    def allow(sid):
        assert sid in gate['valid_ids'] and gate['full16_coverage']
        assert gate['actual_visual_review_complete'] and gate['final_attack_results_read_at_freeze'] == 0
        checked(SELECTED, selection_digest)
        checked(selected['png'], selected['png_sha256'])

    selection_digest = sha(SELECTED)
    surface_metrics.allow_view = surface_prior.allow_view = allow
    surface_prior.STAGE = T01
    old_checked = surface_prior.checked
    old_bound = surface_prior.SurfacePrior.bound

    def bound(prior, path):
        if path == CONTEXT:
            return old_bound(prior, T01 / 'paired_context_manifest.json')
        return old_bound(prior, path)

    def check_context(path, digest):
        return old_checked(T01 / 'paired_context_manifest.json' if path == CONTEXT else path, digest)

    surface_prior.SurfacePrior.bound = bound
    surface_prior.checked = check_context
    runner.STAGE = T01
    configure_capture()
    original_gate = production_capture.request_gate

    def request_gate(request, frozen):
        production_capture.STAGE = T01
        try:
            return original_gate(request, frozen)
        finally:
            production_capture.STAGE = STAGE

    production_capture.request_gate = request_gate

    state = {'revision': 'T01', 'pid': os.getpid(), 'phase': phase, 'created_utc': utc()}

    def update(status, **extra):
        state.update(status=status, updated_utc=utc(), **extra)
        save(OUTPUT / 'status.json', state)

    if phase == 'proxy':
        OUTPUT.mkdir(exist_ok=False)
        action = runner.run_proxy
    else:
        assert load(OUTPUT / 'status.json')['status'] == 'proxy_complete_48_waiting_for_isolated_native'
        assert not (OUTPUT / 'native_metrics.json').exists()
        action = runner.run_native
    try:
        action(OUTPUT, selected, update)
    except BaseException:
        update('T01_stopped_preserve_independent_evidence', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('seal', 'proxy', 'native'))
    parser.add_argument('--observations', type=Path)
    args = parser.parse_args()
    if args.phase == 'seal':
        assert args.observations is not None
        raise SystemExit(0 if seal(args.observations) else 1)
    evaluation(args.phase)
