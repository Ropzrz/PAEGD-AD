"""One fixed-input A02 production render and its image/residency/telemetry gate."""

from pathlib import Path
import sys

import cv2
import numpy as np

from capture_budget import charged_outputs
from freeze_inputs import R, STAGE, checked, load, sha
from production_capture import prepare, render
from run_aux_capture import save, utc


BASELINE = STAGE / 'anchor_refresh_1541_C0320'
OUTPUT = STAGE / 'resource_validation_A02_1541'


def validate(gpu):
    old = load(BASELINE / 'production_receipt.json')
    checked(old['png'], old['png_sha256'])
    checked(BASELINE / 'plan.json', old['plan_sha256'])
    request = old['request']
    prepare(OUTPUT, request)
    before, after = (load(folder / 'plan.json') for folder in (BASELINE, OUTPUT))
    for field in ('profile_sha256', 'engine_install_sha256', 'project', 'map', 'cpu_core_limit',
                  'editor_sha256', 'driver_sha256'):
        assert before[field] == after[field], field
    old_job, = before['jobs']
    new_job, = after['jobs']
    assert old_job['manifest_sha256'] == new_job['manifest_sha256']
    # Outside the UV subplan. Reserve one extra technical attempt under the global cap.
    frozen = load(STAGE / 'input_freeze.json')
    ledger = load(STAGE / 'production_attempts.json')
    aux = list(STAGE.glob('*/aux_attempt_reserved.json'))
    counts = {tuple(row['key']) for row in ledger}
    left = sum(n for k, n in frozen['new_outputs_upper_bounds'].items() if k != 'opt_uv_aux') - len(counts)
    cost = sum(max(1, charged_outputs(path.parent)) for path in aux)
    cost += sum(max(1, charged_outputs(Path(row['folder']))) for row in ledger)
    assert cost + left + 1 <= frozen['all_output_cap']
    save(OUTPUT / 'aux_attempt_reserved.json',
         {'role': 'A02_same_input_runtime_validation', 'sample_id': request['sample_id'],
          'utc': utc(), 'requested_outputs': 1, 'counts_toward_300': True,
          'original_receipt_sha256': sha(BASELINE / 'production_receipt.json')})
    render(OUTPUT, preflight_callback=lambda *_: gpu)
    sys.path.insert(0, str(R / 'experiments/ue_generalization_20261101/code'))
    from native_capture import inspect
    new, = inspect(OUTPUT)['rows']
    assert charged_outputs(OUTPUT) == 1
    for key in ('sample_id', 'condition', 'texture_sha256', 'camera_position', 'resident_level', 'last10_width'):
        assert new[key] == old[key], key
    label = new['label']
    post_files = [folder / f'{label}_post_draw.json' for folder in (BASELINE, OUTPUT)]
    baseline_post, actual_post = map(load, post_files)
    assert baseline_post == {**actual_post, 'texture': baseline_post['texture']}
    reference = cv2.imread(old['png'], cv2.IMREAD_COLOR)
    actual = cv2.imread(new['png'], cv2.IMREAD_COLOR)
    assert reference is not None and actual is not None and actual.shape == reference.shape
    delta = np.abs(actual.astype(np.int16) - reference.astype(np.int16))
    mean = float(delta.mean())
    p99 = float(np.percentile(delta, 99))
    import json
    with (OUTPUT / f'{label}_memory.jsonl').open() as stream:
        telemetry = [json.loads(line) for line in stream]
    peak = max(row['owned_ue_used_mib'] or 0 for row in telemetry)
    floor = min(row['free_mib'] for row in telemetry)
    growth = max(row['foreign_growth_mib'] or 0 for row in telemetry)
    no_new_foreign = not any(row['new_foreign_pids'] for row in telemetry)
    passed = (mean <= 2 and p99 <= 12 and len(telemetry) >= 20 and
              0 < peak <= 11000 and floor >= 3000 and growth <= 512 and no_new_foreign)
    return {'passed': passed, 'mode': gpu['a02_mode'], 'sample_count': len(telemetry),
            'owned_peak_mib': peak, 'device_free_floor_mib': floor, 'foreign_growth_mib': growth,
            'no_new_foreign_pids': no_new_foreign, 'pixel_mae_255': mean, 'pixel_p99_255': p99,
            'baseline': old, 'candidate': new, 'identical_residency_and_RHI': True,
            'post_draw_sha256': [sha(path) for path in post_files]}
