"""Freeze the single formal run only after real surface and color admission."""

import json
from pathlib import Path

from freeze_inputs import PREVIOUS, R, STAGE, checked, load, sha
from run_aux_capture import utc


def admit(stage=STAGE):
    path = stage / 'execution_source_freeze.json'
    if path.exists() or (stage / 'run').exists():
        raise FileExistsError('The fixed run and its source freeze are one-shot')
    names = ('input_freeze.json', 'visible_uv_freeze.json', 'color_response_review.json',
             'color_probe_actual_review.json', 'cached_response_pair_freeze.json', 'color_probes/probe_freeze.json',
             'initial_I_1636_production/production_receipt.json', 'docs/PROTOCOL.md',
             'aux_linear_transport_source_freeze.json', 'workflow_linear_sources.json',
             'uv_QA_linear_decoded_1541/actual_visual_review.json', 'workflow_probe_resume_sources.json',
             'probe_0088_minus_OOM_adjudication.json')
    paths = [stage / name for name in names]
    inputs, uv, color, visual = map(load, paths[:4])
    assert len(inputs['optimization_ids']) == 16 and len(inputs['development_ids']) == 8
    assert inputs['normal_upper_bound'] == 201 and inputs['all_output_cap'] == 300
    assert uv['all16_numeric_and_visual_QA_passed'] and uv['ids'] == inputs['optimization_ids']
    assert uv['input_freeze_sha256'] == sha(paths[0])
    assert color['passed'] and color['source_bindings'][str(paths[1])] == sha(paths[1])
    assert visual['all_eight_probe_images_actually_reviewed'] and visual['color_response_sha256'] == sha(paths[2])
    for file, digest in {**color['source_bindings'], **visual['source_bindings']}.items():
        checked(file, digest)
        paths.append(Path(file))
    for sid in uv['ids']:
        entry = uv['surfaces'][sid]
        checked(entry['path'], entry['sha256'])
        paths.append(Path(entry['path']))
    source = PREVIOUS / 'execution_source_freeze.json'
    original = load(source)['bindings']
    bindings = {**original, **{str(p): sha(p) for p in paths}, str(source): sha(source)}
    execution_files = [
        'run_fixed_optimization.py', 'optimization_capture.py', 'optimization_step.py', 'runtime_inputs.py',
        'surface_prior.py', 'surface_math.py', 'surface_metrics.py', 'objectives.py', 'surface_codec.py',
        'production_capture.py', 'capture_budget.py', 'run_aux_capture.py', 'freeze_inputs.py',
        'calibrate_response.py', 'admit_fixed_execution.py', 'review_color_probes.py',
        'review_optimization_uv.py', 'verify_visible_uv.py', 'ue_uv_editor.py', 'encode_response_inputs.py',
        'build_final_context.py', 'final_technical_qa.py', 'run_independent_evaluation.py',
        'admit_fixed_execution_linear.py', 'run_surface_workflow_linear.py',
        'run_aux_capture_linear.py', 'ue_uv_editor_linear.py', 'review_optimization_uv_linear.py',
        'verify_visible_uv_linear.py', 'optimization_capture_vulkan.py', 'run_fixed_optimization_vulkan.py',
        'run_independent_evaluation_vulkan.py', 'admit_fixed_execution_vulkan.py', 'run_surface_workflow_probe_resume.py',
    ]
    paths = [stage / 'code' / file for file in execution_files]
    paths += [R / 'yolov8x.pt', Path(inputs['initial_texture']['png']), Path(inputs['original_bf']['png']),
              Path(inputs['frozen_PRN']['path']), PREVIOUS / 'selected_texture_freeze.json']
    bindings.update({str(p): sha(p) for p in paths})
    for file, digest in bindings.items():
        checked(file, digest)
    frozen = {'created_utc': utc(), 'admitted': True, 'steps': 960, 'checkpoints': [320, 640, 960],
              'seed': 'deterministic zero initialization and fixed view order',
              'native_success_and_recovery_cap': 300, 'actual_Oodle_logical_updates': 960,
              'frozen_a78_no_model_training': True, 'bindings': bindings,
              'actual_I_same_process_numerical_admission_required': True, 'final_attack_results_read': 0}
    with path.open('x') as out:
        json.dump(frozen, out, indent=2)
    print(json.dumps({'status': 'fixed_run_sources_admitted', 'sha256': sha(path), 'bindings': len(bindings)}))


if __name__ == '__main__':
    admit()
