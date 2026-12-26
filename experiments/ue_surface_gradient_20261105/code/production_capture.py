"""Stage-specific request gates around the frozen production UE adapter."""

import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys

from capture_budget import charged_outputs, finish, reserve
from freeze_inputs import PREVIOUS, PROFILE, R, STAGE, checked, load, sha
from run_aux_capture import BASE, idle_gpu, save, source_job, utc


ADAPTER = PREVIOUS / 'code/native_adapter'
sys.path.insert(0, str(ADAPTER))
from draw_capture_core import render
from relocated_sources import source_sha


def request_gate(request, frozen):
    role, sid, condition, repeat = (request[k] for k in ('role', 'sample_id', 'condition', 'repeat'))
    png = Path(request['png'])
    checked(png, request['png_sha256'])
    final_ids = [row['sample_id'] for row in frozen['final_pool']]
    phase_sources = []
    if role == 'opt_initial_I':
        assert sid in frozen['new_opt_I_ids'] and (condition, repeat) == ('I', 1)
        identity = frozen['initial_texture']['png_sha256']
    elif role == 'probe_upper_bound':
        path = STAGE / 'color_probes/probe_freeze.json'
        probe = load(path)
        assert sid in probe['views'] and repeat == 1 and condition in ('minus', 'plus')
        identity = probe['textures'][condition]['sha256']
        phase_sources.append(path)
    elif role in ('anchor_refresh', 'development_checkpoints'):
        freeze = STAGE / 'execution_source_freeze.json'
        step = request['step']
        if role == 'anchor_refresh':
            assert step in (320, 640) and sid in frozen['optimization_ids']
        else:
            assert step in (320, 640, 960) and sid in frozen['development_ids']
        assert repeat == 1 and condition == f'C{step:04d}'
        checkpoint = STAGE / f'run/checkpoint_{step:04d}/texture_freeze.json'
        texture = load(checkpoint)
        assert texture['step'] == step and texture['source_freeze_sha256'] == sha(freeze)
        identity = texture['png_sha256']
        phase_sources.extend([freeze, checkpoint])
    elif role == 'final_gray':
        assert sid in final_ids and (condition, repeat) == ('neutral_gray', 1)
        assert png == PREVIOUS / 'frozen/neutral127.png'
        identity = sha(png)
    elif role == 'final_BF_I_F_two_rounds':
        gate_path = STAGE / 'final_technical_QA_freeze.json'
        selected_path = STAGE / 'selected_texture_freeze.json'
        gate, selected = load(gate_path), load(selected_path)
        assert gate['actual_visual_review_complete'] and gate['final_attack_results_read_at_freeze'] == 0
        assert selected['method_frozen'] and selected['steps_completed'] == 960
        assert selected['technical_QA_sha256'] == sha(gate_path)
        assert sid in gate['valid_ids'] and sid in final_ids and repeat in (1, 2)
        identity = {'BF': frozen['original_bf']['png_sha256'], 'I': frozen['initial_texture']['png_sha256'],
                    'F': selected['png_sha256']}[condition]
        phase_sources.extend([gate_path, selected_path])
    else:
        raise ValueError(f'Unknown request role: {role}')
    assert request['png_sha256'] == identity
    return phase_sources


def pool_queue(sid, folder, template):
    assets_path = STAGE / 'prepared_assets_pool24.json'
    readback_path = STAGE / 'data/pool24_camera_asset_readback.json'
    assets, readback = load(assets_path), load(readback_path)
    assert readback['assets_manifest_sha256'] == sha(assets_path)
    assert assets['pool_freeze_sha256'] == sha(STAGE / 'input_freeze.json')
    assert sid in {row['sample_id'] for row in assets['views']}
    assert sid in {row['sample_id'] for row in readback['rows']}
    source = BASE / 'collection_inputs/queue_2632.utxt'
    changes = []

    def substitute(value):
        if isinstance(value, dict):
            return {key: substitute(item) for key, item in value.items()}
        if isinstance(value, list):
            return [substitute(item) for item in value]
        if not isinstance(value, str):
            return value
        new = value.replace('TACO_LitGray_2632', 'TACO_LitGray_' + sid)
        new = new.replace('/LS_Gray_2632.LS_Gray_2632', f'/LS_Gray_{sid}.LS_Gray_{sid}')
        if value.endswith(chr(92) + '2632') and 'TACOLitGrayNative' in value:
            new = new[:-4] + sid
        if new != value:
            changes.append((value, new))
        return new

    queue = substitute(load(source))
    assert len(changes) == 3
    old_namespace = '/Game/TACOReplay/LitGrayNativeSubset_20261027_015744_699396_UTC'
    queue = json.loads(json.dumps(queue).replace(old_namespace + '/', assets['namespace'] + '/'))
    path = folder / f'queue_{sid}.utxt'
    save(path, queue)
    materials = {str(slot): f'{assets["namespace"]}/MI_Neutral_{slot}.MI_Neutral_{slot}' for slot in (0, 3)}
    sequence = next(row['sequence'] for row in assets['views'] if row['sample_id'] == sid)
    content = Path(template['project']).parent / 'Content'
    assets_on_disk = [content / Path(item.split('.')[0].removeprefix('/Game/')).with_suffix('.uasset')
                      for item in [sequence, *materials.values()]]
    return path, materials, assets_on_disk, [source, assets_path, readback_path]


def prepare(folder, request):
    frozen = load(STAGE / 'input_freeze.json')
    bindings = request_gate(request, frozen)
    sid = request['sample_id']
    role = request['role']
    folder.mkdir(exist_ok=False)
    if sid in frozen['optimization_ids']:
        template, original_job, manifest = source_job(sid, frozen)
    else:
        ledger = load(PREVIOUS / 'data/native_budget_ledger.json')['records']
        # Use a previously passed production receipt for the same development
        # view, or a passed production template for a newly prepared sequence.
        development = sid in frozen['development_ids']
        base = next(row for row in ledger if row['request']['group'] == 'final_texture'
                    and row['request']['condition'] == 'BF'
                    and row['status'] == 'captured_contract_valid_pending_actual_QA'
                    and (not development or row['request']['sample_id'] == sid))
        template_path = Path(base['folder']) / 'plan.json'
        checked(template_path, base['plan_sha256'])
        template = load(template_path)
        original_job, = template['jobs']
        manifest = Path(original_job['manifest'])
        bindings.append(template_path)
    protected = copy.deepcopy(template['protected_asset_sha256'])
    job = copy.deepcopy(original_job)
    if role in ('final_gray', 'final_BF_I_F_two_rounds'):
        manifest, materials, assets, extra = pool_queue(sid, folder, template)
        protected.update({str(path): sha(path) for path in assets})
        job['texture_replay']['materials'] = materials
        bindings.extend(extra)
    else:
        checked(manifest, original_job['manifest_sha256'])
    condition, repeat = request['condition'], request['repeat']
    label = f'{sid}_{condition}_r{repeat}'
    job.update(label=label, sample_id=sid, variant=condition, manifest=str(manifest),
               manifest_sha256=sha(manifest))
    job.pop('frozen_resident_base_mip', None)
    job['texture_replay'].update(png=request['png'], png_sha256=request['png_sha256'],
                                 transient_namespace=f'/Game/TACOReplay/LitAttackTransient_Surface_{folder.name}_{label}')
    job['observation']['original_replay_sha256'] = sha(ADAPTER / 'replay_materials_editor.py')
    profile_bytes = json.dumps(template['profile'], sort_keys=True, separators=(',', ':')).encode()
    assert hashlib.sha256(profile_bytes).hexdigest() == template['profile_sha256'] == PROFILE
    binding = copy.deepcopy(template['bound_dependencies'])
    binding.update(protected)
    required = [STAGE / 'input_freeze.json', STAGE / 'docs/PROTOCOL.md', manifest, Path(request['png']),
                R / 'MovieRenders' / sid / f'LS_TruckRendering_{sid}.json', Path(__file__), *bindings]
    binding.update({str(path): sha(path) for path in required})
    for name, digest in binding.items():
        assert source_sha(name) == digest, name
    keys = ('build_report', 'build_report_sha256', 'cpu_core_limit', 'cpu_preflight', 'cpu_preflight_sha256',
            'engine', 'engine_install_sha256', 'map', 'portability_records', 'profile', 'profile_sha256',
            'project', 'quality_criteria_sha256', 'quality_reviewer_sha256', 'scene_transfer_evidence_sha256',
            'source_inputs_sha256')
    plan = {k: template[k] for k in keys}
    plan.update(jobs=[job], bound_dependencies=binding, protected_asset_sha256=protected,
                driver_sha256=sha(ADAPTER / 'draw_capture_core.py'), editor_sha256=sha(ADAPTER / 'ue_draw_probe_editor.py'),
                minimum_free_mib=20000, temporarily_excluded_gpus=[], created_utc=utc(), stage_request=request,
                response_protocol_file=str(STAGE / 'docs/PROTOCOL.md'),
                response_protocol_sha256=sha(STAGE / 'docs/PROTOCOL.md'))
    save(folder / 'plan.json', plan)


def capture(folder, request):
    prepare(folder, request)
    with (BASE / 'guarded_collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        gpu = idle_gpu(folder)
        # The production core requires an unattempted status path.
        if (folder / 'status.json').exists():
            (folder / 'status.json').rename(folder / 'waiting_status.json')
        index = reserve(folder, request)
        try:
            render(folder, preflight_callback=lambda *_: gpu)
            legacy = R / 'experiments/ue_generalization_20261101/code'
            sys.path.insert(0, str(legacy))
            from native_capture import inspect
            result = inspect(folder)
            row, = result['rows']
            assert row['sample_id'] == request['sample_id'] and row['texture_sha256'] == request['png_sha256']
            assert charged_outputs(folder) == 1
            save(folder / 'production_receipt.json', {**row, 'request': request, 'attempt_index': index,
                                                       'plan_sha256': sha(folder / 'plan.json')})
        except Exception:
            label = load(folder / 'plan.json')['jobs'][0]['label']
            log = folder / (label + '_engine.log')
            text = log.read_text(errors='replace').lower() if log.is_file() else ''
            oom = 'vk_error_out_of_device_memory' in text or 'out of device memory' in text
            status = 'failed_Vulkan_OOM_without_output' if oom and charged_outputs(folder) == 0 else 'failed_technical'
            finish(index, status)
            raise
        else:
            finish(index, 'contract_valid_pending_visual_QA')
            return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.output.resolve().parent != STAGE:
        raise ValueError('Output must be under the active stage')
    if args.prepare_only:
        prepare(args.output, load(args.request))
    else:
        capture(args.output, load(args.request))
