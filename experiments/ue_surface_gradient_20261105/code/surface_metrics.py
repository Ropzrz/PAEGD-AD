"""Use the frozen official evaluator with the current stage's access gates."""

import importlib.util
from pathlib import Path

from freeze_inputs import PREVIOUS, STAGE, checked, load, sha


def allow_view(sid):
    inputs = load(STAGE / 'input_freeze.json')
    if sid in inputs['optimization_ids'] or sid in inputs['development_ids']:
        return
    gate_path = STAGE / 'final_technical_QA_freeze.json'
    selection = load(STAGE / 'selected_texture_freeze.json')
    gate = load(gate_path)
    assert gate['actual_visual_review_complete'] and gate['final_attack_results_read_at_freeze'] == 0
    assert selection['method_frozen'] and selection['steps_completed'] == 960
    assert selection['technical_QA_sha256'] == sha(gate_path) and sid in gate['valid_ids']
    assert sid in {row['sample_id'] for row in inputs['final_pool']}
    checked(selection['png'], selection['png_sha256'])


def evaluator():
    source = PREVIOUS / 'code/official_metrics.py'
    hashes = load(PREVIOUS / 'execution_source_freeze.json')['bindings']
    checked(source, hashes[str(source)])
    spec = importlib.util.spec_from_file_location('surface_official_metrics_private', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.allow_view = allow_view
    return module.Evaluator()


def final_outcomes(ids, proxy, native):
    """Separate BF-conditioned changes, I-conditioned ASR and net gain."""
    source = PREVIOUS / 'code/paired_metrics.py'
    hashes = load(PREVIOUS / 'execution_source_freeze.json')['bindings']
    checked(source, hashes[str(source)])
    spec = importlib.util.spec_from_file_location('surface_paired_metrics_private', source)
    paired = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paired)
    bf = paired.summarize(ids, proxy['BF'], proxy['F'], native['BF'], native['F'])
    incremental = paired.summarize(ids, proxy['I'], proxy['F'], native['I'], native['F'])
    target = paired.engineering_target(bf)
    net = {}
    for kind in ('vehicle', 'region'):
        base_eligible = bf[kind]['corresponding_dual_domain_eligible']
        known = [sid for sid in base_eligible if all(row is not None for row in native['I'][sid])]
        initially_clear = [sid for sid in known if not paired.present(proxy['I'][sid], kind)
                           and all(not paired.present(row, kind) for row in native['I'][sid])]
        final_clear = [sid for sid in known if sid in bf[kind]['corresponding_dual_domain_success']]
        added = [sid for sid in final_clear if sid not in initially_clear]
        lost = [sid for sid in initially_clear if sid not in final_clear]
        net[kind] = {'complete_BF_conditioned_cohort': known, 'I_dual_clear': initially_clear,
                     'F_dual_clear': final_clear, 'added': added, 'lost': lost,
                     'retained': [sid for sid in final_clear if sid in initially_clear],
                     'net_gain_count': len(added) - len(lost),
                     'incomplete_I_for_BF_eligible': [sid for sid in base_eligible if sid not in known]}
    complete = all(all(row is not None for row in native[c][sid]) for c in ('BF', 'I', 'F') for sid in ids)
    both_positive = all(net[k]['net_gain_count'] > 0 for k in ('vehicle', 'region'))
    return {'BF_to_F': bf, 'I_to_F': incremental, 'net_I_to_F_on_BF_cohort': net,
            'engineering_BF_target': target, 'all_native_pairs_complete': complete,
            'both_net_gains_positive': both_positive,
            'engineering_accepted': bool(complete and target['both_passed'] and both_positive)}
