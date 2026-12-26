"""Detached one-pass baseline acquisition: 92 new frames; no optimization/test access."""
from stage_common import *
import datetime
import os
import signal
import subprocess
import traceback
from native_capture import prepare, inspect, template
from official_metrics import Evaluator

OUT = Path(sys.argv[1])
assert OUT.is_dir()
state = {'status': 'starting_training_validation_baseline_acquisition', 'pid': os.getpid(),
         'output': str(OUT), 'new_UE_frames': 0, 'new_UE_budget_stage': 372,
         'new_baseline_budget': 92, 'steps_completed': 0, 'prn_updates': 0,
         'test_RGB_reads': 0, 'native_folders': {}, 'source_sha256': sha(__file__)}
children = []


def persist():
    save(OUT / 'status.json', state)
    save(B / 'stage_status.json', state)


def run(command, log, env=None):
    with Path(log).open('x') as stream:
        process = subprocess.Popen(command, cwd=B, env=env or {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    children.append(process)
    state.update(child_pid=process.pid, child_command=command)
    persist()
    assert process.wait() == 0, ('Technical stop, no automatic retry', command, str(log))


def native(name, ids, texture, condition, repeat):
    verify_sources()
    folder = prepare(OUT / name, [(sid, condition, texture) for sid in ids], 'Frozen broad-camera372 protocol: training/validation baseline, no tests')
    state['native_folders'][name] = str(folder)
    state['status'] = 'rendering_' + name
    persist()
    run([PY, '-u', str(B / 'code/native_adapter/run_draw_capture.py'), '--plan-dir', str(folder)], folder / 'supervisor.log')
    checked = inspect(folder)
    evaluator = Evaluator()
    rows = {}
    for row in checked['rows']:
        sid = row['sample_id']
        assert sid not in FINAL
        rows[sid] = {**row, **evaluator.measure(row['png'], sid), 'repeat': repeat}
    save(folder / 'official_metrics.json', {'rows': rows, 'formal_contract': CFG['formal']})
    state['new_UE_frames'] += len(rows)
    persist()
    return rows


def main():
    verify_sources()
    assert not (B / 'selected_png_freeze.json').exists()
    persist()
    gpu = admit_gpu(OUT / 'prepare_assets_GPU.json')
    env = {**os.environ, **gpu['launch_environment'], 'TACO_PREPARE_ROLE': 'train_validation', 'PYTHONDONTWRITEBYTECODE': '1'}
    env.pop('CUDA_VISIBLE_DEVICES', None)
    command = [str(BASE / 'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'), template()['project'],
               '/Game/CityStreets/Maps/CityStreets', '-ddc=InstalledNoZenLocalFallback', '-editor', '-vulkan',
               gpu['ue_graphicsadapter_argument'], '-RenderOffscreen', '-nohmd', '-corelimit=8',
               '-ExecutePythonScript=' + str(B / 'code/prepare_views_editor.py'), '-ScriptErrorsAreFatal',
               '-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities', '-unattended', '-nosplash', '-nosound', '-stdout']
    state.update(status='preparing_28_dedicated_training_validation_assets', gpu=gpu['chosen'])
    persist()
    run(command, OUT / 'prepare_assets.log', env)
    assets = load(B / 'prepared_assets_train_validation.json')
    assert not assets['original_assets_saved'] and len(assets['views']) == 28
    additional = SPLIT['training_additional20']
    bf = B / 'frozen/original_bf.png'
    initial = B / 'frozen/initial.png'
    rows = {}
    rows['training_bf_r1'] = native('training_bf_r1', additional, bf, 'BF_train_r1', 1)
    rows['training_I_r1'] = native('training_I_r1', additional, initial, 'I_train_r1', 1)
    rows['training_I_r2'] = native('training_I_r2', list(reversed(additional)), initial, 'I_train_r2', 2)
    rows['validation_bf_r1'] = native('validation_bf_r1', VALID, bf, 'BF_val_r1', 1)
    rows['validation_I_r1'] = native('validation_I_r1', VALID, initial, 'I_val_r1', 1)
    rows['validation_I_r2'] = native('validation_I_r2', list(reversed(VALID)), initial, 'I_val_r2', 2)
    rows['validation_bf_r2'] = native('validation_bf_r2', list(reversed(VALID)), bf, 'BF_val_r2', 2)
    assert state['new_UE_frames'] == 92
    verify_sources()
    save(OUT / 'baseline_metrics.json', {'rows': rows, 'new_frames': 92, 'test_inputs_read': False})
    state.update(status='completed92_baselines_pending_actual_visual_and_optimization_preflight',
                 completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 no_automatic_optimization_before_source_freeze=True)
    persist()
except_message = None
try:
    main()
except BaseException:
    state.update(status='failed_stopped_no_retry', error=traceback.format_exc())
    state['actual_completed_native_frames'] = sum(len(load(Path(folder) / 'status.json').get('results', {}))
        for folder in state['native_folders'].values() if (Path(folder) / 'status.json').exists())
    persist()
    for process in children:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
    raise
