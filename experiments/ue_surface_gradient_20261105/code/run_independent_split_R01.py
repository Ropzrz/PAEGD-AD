"""Evaluate the one selected texture on the untouched final cohort."""

import json
import os
from pathlib import Path
import traceback

from freeze_inputs import PREVIOUS, STAGE, checked, load, sha
from optimization_capture_vulkan import NativeOOM, admit, capture_fixed
from run_aux_capture import save, utc
from run_fixed_optimization_vulkan import read_execution_freeze, save_texture_full_rgb


def freeze_final():
    source_sha = read_execution_freeze()
    choice_file = STAGE / 'run/choice.json'
    choice = load(choice_file)
    assert choice['steps_completed'] == 960 and choice['method_frozen']
    assert choice['source_freeze_sha256'] == source_sha
    assert set(choice['checkpoint_ranks']) == {'320', '640', '960'}
    assert choice['step'] == min((320, 640, 960), key=lambda k: choice['checkpoint_ranks'][str(k)])
    checked(choice['png'], choice['png_sha256'])
    checked(choice['codec_entry'], choice['codec_entry_sha256'])
    gate_file = STAGE / 'final_technical_QA_freeze.json'
    gate = load(gate_file)
    assert gate['full16_coverage'] and gate['actual_visual_review_complete']
    assert gate['final_attack_results_read_at_freeze'] == 0 and len(gate['valid_ids']) == 16
    assert gate['input_freeze_sha256'] == sha(STAGE / 'input_freeze.json')
    checked(STAGE / 'pool_context_manifest.json', gate['context_sha256'])
    result = {**choice, 'choice_sha256': sha(choice_file), 'technical_QA_sha256': sha(gate_file),
              'final_ids': gate['valid_ids'], 'created_utc': utc(), 'final_attack_reads_before_freeze': 0}
    with (STAGE / 'selected_texture_freeze.json').open('x') as out:
        json.dump(result, out, indent=2)
    return result


def run_proxy(output, selected, update):
    update('waiting_for_evaluation_GPU')
    gpu = admit(output, set(), stable_seconds=60)
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['chosen']['uuid']

    import torch
    from runtime_inputs import mip_chain
    from surface_metrics import evaluator
    from surface_prior import SurfacePrior

    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    frozen = load(STAGE / 'input_freeze.json')
    ids = selected['final_ids']
    prior = SurfacePrior(ids)
    formal = evaluator()
    old = load(PREVIOUS / 'selected_texture_freeze.json')
    textures = {'BF': frozen['original_bf'], 'I': frozen['initial_texture'], 'F': selected}
    entries = {'BF': load(old['original_bf_codec_entry']), 'I': load(old['initial_codec_entry']),
               'F': load(selected['codec_entry'])}
    proxy = {}
    update('evaluating_frozen_a78_final_BF_I_F', physical_gpu=gpu['chosen'])
    with torch.no_grad():
        for condition in ('BF', 'I', 'F'):
            identity = textures[condition]['png_sha256']
            entry = entries[condition]
            assert entry['png_sha256'] == identity
            chain = mip_chain(entry, prior.levels.values())
            directory = output / ('proxy_' + condition)
            directory.mkdir()
            proxy[condition] = {}
            for sid in ids:
                path = directory / (sid + '.png')
                save_texture_full_rgb(path, prior.scene(sid, chain[prior.levels[sid]].cuda()))
                proxy[condition][sid] = {**formal.measure(path, sid), 'texture_sha256': identity}
    save(output / 'proxy_metrics.json', proxy)
    prior.unchanged()
    update('proxy_complete_48_waiting_for_isolated_native', proxy_rows=48)


def run_native(output, selected, update):
    from surface_metrics import evaluator, final_outcomes

    frozen = load(STAGE / 'input_freeze.json')
    ids = selected['final_ids']
    textures = {'BF': frozen['original_bf'], 'I': frozen['initial_texture'], 'F': selected}
    formal = evaluator()
    proxy = load(output / 'proxy_metrics.json')
    for condition, texture in textures.items():
        assert set(proxy[condition]) == set(ids)
        for row in proxy[condition].values():
            assert row['texture_sha256'] == texture['png_sha256']
            checked(row['png'], row['png_sha256'])
    native = {condition: {sid: [None, None] for sid in ids} for condition in textures}
    missing = []
    for repeat, views, order in ((1, ids, ('BF', 'I', 'F')), (2, ids[::-1], ('F', 'BF', 'I'))):
        for condition in order:
            texture = textures[condition]
            for sid in views:
                update('capturing_final_production', repeat=repeat, condition=condition, sample_id=sid)
                request = {'role': 'final_BF_I_F_two_rounds', 'sample_id': sid, 'condition': condition,
                           'repeat': repeat, 'png': texture['png'], 'png_sha256': texture['png_sha256']}
                folder = STAGE / f'final_{sid}_{condition}_r{repeat}'
                try:
                    row = capture_fixed(folder, request, set())
                except NativeOOM:
                    missing.append({'request': request, 'reason': 'confirmed_OOM_after_one_recovery'})
                    continue
                native[condition][sid][repeat - 1] = {**row, **formal.measure(row['png'], sid)}
                save(output / 'native_metrics.json', native)
    results = final_outcomes(ids, proxy, native)
    save(output / 'results_pending_actual_render_QA.json',
         {**results, 'missing_captures': missing, 'final_ids': ids,
          'selected_freeze_sha256': sha(STAGE / 'selected_texture_freeze.json'),
          'actual_render_QA_completed': False, 'automatic_expansion_allowed': False})
    update('fixed_independent_attempts_finished_pending_actual_QA_and_report',
           native_rows=96 - len(missing), proxy_rows=48)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('proxy', 'native'))
    args = parser.parse_args()
    output = STAGE / 'final_evaluation'
    if args.phase == 'proxy':
        selected = freeze_final()
        output.mkdir(exist_ok=False)
        action = run_proxy
    else:
        selected = load(STAGE / 'selected_texture_freeze.json')
        assert load(output / 'status.json')['status'] == 'proxy_complete_48_waiting_for_isolated_native'
        assert not (output / 'native_metrics.json').exists()
        action = run_native
    state = {'pid': os.getpid(), 'created_utc': utc(), 'phase': args.phase}

    def update(status, **fields):
        state.update(status=status, updated_utc=utc(), **fields)
        save(output / 'status.json', state)

    try:
        action(output, selected, update)
    except BaseException:
        update('stopped_preserve_independent_evidence', error=traceback.format_exc())
        raise
