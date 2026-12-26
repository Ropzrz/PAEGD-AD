"""Launch the next geometry-qualified T02 candidate using the frozen T01 adapters."""

import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys

from freeze_inputs import STAGE, checked, load, sha
from run_aux_capture import save, utc

ROOT = STAGE / 'independent_T02'
CODE = STAGE / 'code'


def write_source(path, source):
    compile(source, str(path), 'exec')
    with path.open('x') as stream:
        stream.write(source)


def launch(ordinal):
    revfile = ROOT / 'technical_revision.json'
    revision = load(revfile)
    screen_file = ROOT / 'geometry_screen/manifest.json'
    screen = load(screen_file)
    checked(ROOT / 'geometry_screen_inputs.json', revision['geometry_inputs_sha256'])
    checked(ROOT / 'precompute_T02_geometry.py', revision['geometry_source_sha256'])
    checked(STAGE / 'final_technical_QA_stop.json', revision['original_stop_sha256'])
    checked(STAGE / 'independent_T01/final_technical_QA_stop.json', revision['T01_stop_sha256'])
    checked(STAGE / 'run/choice.json', revision['frozen_choice_sha256'])
    for filename, digest in screen['source_bindings'].items():
        checked(filename, digest)
    assert list(screen['rows']) == [row['sample_id'] for row in revision['candidates']]
    assert 1 <= ordinal <= revision['max_new_neutral_gray_attempts']
    qualified = []
    for view in revision['candidates']:
        row = screen['rows'][view['sample_id']]
        checked(row['geometry'], row['geometry_sha256'])
        assert all(row[key] == view[key] for key in ('metadata_sha256', 'mask_sha256'))
        if row['geometry_iou'] >= .9 and row['editable_outside_original_mask'] == 0 and row['editable_pixels'] > 0:
            qualified.append(view)
    assert ordinal <= len(qualified)
    for previous in range(1, ordinal):
        folder = ROOT / f'attempt_{previous:02d}'
        assert not (folder / 'final_evaluation').exists()
        assert not (folder / 'final_technical_QA_freeze.json').exists()
        assert (folder / 'final_technical_QA_stop.json').exists() or load(
            folder / 'technical_status.json')['status'] == 'T02_stopped_preserve_evidence_no_retry'
    original = load(STAGE / 'input_freeze.json')
    view = qualified[ordinal - 1]
    sid = view['sample_id']
    out = ROOT / f'attempt_{ordinal:02d}'
    out.mkdir(exist_ok=False)
    (out / 'data').mkdir()
    path_from_stage = out.relative_to(STAGE).as_posix()
    ids = [r['sample_id'] for r in original['final_pool'][:16]]
    ids[ids.index('2410')] = '0319'
    ids[ids.index('4108')] = sid
    save(out / 'input_freeze.json', {**original, 'final_pool': [view]})
    expanded = copy.deepcopy(original)
    expanded['final_pool'].append(view)
    expanded['new_outputs_upper_bounds']['final_gray'] += revision['max_new_neutral_gray_attempts']
    expanded['normal_upper_bound'] += revision['max_new_neutral_gray_attempts']
    save(out / 'evaluation_inputs.json', expanded)

    templates = {
        'prepare_T01_editor.py': STAGE / 'independent_T01/prepare_T01_editor.py',
        'readback_T01_editor.py': STAGE / 'independent_T01/readback_T01_editor.py',
        'build_2693_context.py': STAGE / 'independent_T01/build_2693_context.py',
        'run_T01_technical.py': CODE / 'run_T01_technical.py',
        'run_T01_evaluation.py': CODE / 'run_T01_evaluation.py',
        'start_T01_after_QA.py': CODE / 'start_T01_after_QA.py',
    }
    derived = []
    for name, source in templates.items():
        text = source.read_text(encoding='utf-8-sig')
        text = text.replace('independent_T01', path_from_stage)
        text = text.replace('IndependentT01', f'IndependentT02_{ordinal:02d}')
        text = text.replace('T01', 'T02').replace('2693', sid)
        text = text.replace("str(STAGE / 'code/run_T02_evaluation.py')", "str(T02 / 'run_T02_evaluation.py')")
        path = out / name.replace('T01', 'T02').replace('2693', sid)
        write_source(path, text)
        derived.append(path)
    source_files = [revfile, screen_file, Path(__file__), STAGE / 'input_freeze.json',
                    STAGE / 'asset_source_freeze.json', STAGE / 'pool_context_manifest.json',
                    STAGE / 'final_pool_QA/actual_observations.json', STAGE / 'final_technical_QA_stop.json',
                    STAGE / 'independent_T01/final_technical_QA_stop.json', STAGE / 'run/choice.json',
                    out / 'input_freeze.json', out / 'evaluation_inputs.json',
                    Path(view['metadata']), Path(view['mask']), *templates.values(), *derived]
    source_files.extend(CODE / name for name in (
        'production_capture.py', 'optimization_capture_vulkan.py', 'capture_budget.py', 'build_final_context.py',
        'final_technical_qa.py', 'run_independent_split_R01.py', 'surface_metrics.py', 'surface_prior.py',
        'review_final_renders.py', 'audit_final_delivery.py'))
    bindings = {str(p): sha(p) for p in source_files}
    save(out / 'authorization.json', {'revision': 'T02', 'utc': utc(), 'only_supplemental_id': sid,
         'ordinal': ordinal, 'numeric_screened_ids_in_order': [r['sample_id'] for r in qualified],
         'candidate_order_before_any_attack_reads': ids, 'single_gray_attempt_no_retry': True,
         'original_stops_retained': True, 'bindings': bindings})
    save(out / 'evaluation_sources.json', {'bindings': {**bindings, str(out / 'authorization.json'): sha(out / 'authorization.json')}})
    env = {**os.environ, 'PYTHONPATH': str(CODE)}
    for label, script in (('technical', 'run_T02_technical.py'), ('evaluation', 'start_T02_after_QA.py')):
        argv = [sys.executable, '-u', str(out / script)]
        with (out / f'{label}_worker.log').open('x') as log:
            process = subprocess.Popen(argv, cwd=STAGE, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(out / f'{label}_launch.json', {'pid': process.pid, 'argv': argv, 'utc': utc()})
    print(out, sid, [row['sample_id'] for row in qualified])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ordinal', type=int)
    launch(parser.parse_args().ordinal)
