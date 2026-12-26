"""One complete fixed2560 protocol: training residuals, validation choice, independent16."""
from stage_common import *
import datetime
import os
import shutil
import signal
import subprocess
import time
import traceback
from native_capture import prepare, inspect, template
from official_metrics import Evaluator
from decisions import judge, choose, confirmation
from coverage_qa import panels

OUT = Path(sys.argv[1])
assert OUT.is_dir()
baseline = load(B / 'baseline_input_manifest.json')
reference = {sid: baseline['validation'][sid]['I'] for sid in VALID}
initial = load(B / 'initial_calibration_sources.json')['anchors']
bank = load(B / 'initial_anchor_bank.json')['anchors']
state = {'status': 'starting_frozen2560_generalization', 'pid': os.getpid(), 'output': str(OUT),
         'steps_completed': 0, 'new_UE_frames': 92, 'new_UE_budget_stage': 372,
         'reused_baseline_native_frames': 36, 'checkpoints': {}, 'native_folders': {},
         'baseline_native_folders': load(Path(load(B / 'baseline_launch.json')['output']) / 'status.json')['native_folders'],
         'prn_updates': 0, 'validation_residuals': 0, 'test_residuals': 0,
         'test_RGB_reads': False, 'source_sha256': sha(__file__)}
children, qa, candidates, test_levels = [], [], {}, {}
evaluator = Evaluator()


def persist():
    save(OUT / 'status.json', state)
    save(B / 'stage_status.json', state)


def start(command, log, env=None):
    with Path(log).open('x') as stream:
        process = subprocess.Popen(command, cwd=B, env=env or {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    children.append(process)
    state.update(child_pid=process.pid, child_command=command)
    persist()
    return process


def run(command, log, env=None):
    process = start(command, log, env)
    assert process.wait() == 0, ('Technical stop, no automatic retry', command, str(log))


def sheet(name, ids, pairs):
    folder = OUT / 'qa' / name
    folder.parent.mkdir(exist_ok=True)
    qa.extend(panels(folder, ids, pairs))
    save(OUT / 'qa_manifest.json', {'panels': qa, 'actual_visual_review_complete': False})
    return folder


def editor_script(script, name, role):
    verify_sources()
    gpu = admit_gpu(OUT / (name + '_GPU.json'))
    env = {**os.environ, **gpu['launch_environment'], 'TACO_PREPARE_ROLE': role}
    env.pop('CUDA_VISIBLE_DEVICES', None)
    command = [str(BASE / 'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'), template()['project'],
               '/Game/CityStreets/Maps/CityStreets', '-ddc=InstalledNoZenLocalFallback', '-editor', '-vulkan',
               gpu['ue_graphicsadapter_argument'], '-RenderOffscreen', '-nohmd', '-corelimit=8',
               '-ExecutePythonScript=' + str(script), '-ScriptErrorsAreFatal',
               '-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities', '-unattended', '-nosplash', '-nosound', '-stdout']
    state['status'] = name
    persist()
    run(command, OUT / (name + '.log'), env)


def native(name, requests, repeat):
    verify_sources()
    folder = prepare(OUT / name, requests, 'Frozen broad-camera2560/372 protocol; no automatic retry')
    plan = load(folder / 'plan.json')
    plan['bound_dependencies'].update(load(B / 'optimization_source_freeze.json')['bindings'])
    plan['bound_dependencies'][str(B / 'optimization_source_freeze.json')] = sha(B / 'optimization_source_freeze.json')
    for filename in ['selected_png_freeze.json', 'test_correspondence_gate.json']:
        p = B / filename
        if p.exists():
            plan['bound_dependencies'][str(p)] = sha(p)
    save(folder / 'plan.json', plan)
    state['native_folders'][name] = str(folder)
    state['status'] = 'rendering_' + name
    persist()
    run([PY, '-u', str(B / 'code/native_adapter/run_draw_capture.py'), '--plan-dir', str(folder)], folder / 'supervisor.log')
    review = inspect(folder)
    rows = {}
    levels = load(B / 'resident_levels.json')['levels']
    for row in review['rows']:
        sid = row['sample_id']
        if sid in TRAIN + VALID:
            assert row['resident_level'] == levels[sid], (sid, 'Frozen training/validation residency changed')
        elif not row['condition'].startswith('gray'):
            if sid in test_levels:
                assert row['resident_level'] == test_levels[sid], (sid, 'Test I/BF/F residency differs')
            else:
                assert row['condition'] == 'I_test_r1'
                test_levels[sid] = row['resident_level']
        if not row['condition'].startswith('gray'):
            rows[sid] = {**row, **evaluator.measure(row['png'], sid), 'repeat': repeat}
    state['new_UE_frames'] += len(review['rows'])
    assert state['new_UE_frames'] <= 372
    save(folder / 'official_metrics.json', {'rows': rows})
    persist()
    return review, rows


def complete_proxy(name, role, entries, gray=None, levels=None):
    jobfile = OUT / (name + '_job.json')
    gpu_file = OUT / (name + '_GPU.json')
    state['status'] = 'waiting_for_' + name + '_GPU'
    persist()
    admit_gpu(gpu_file)
    save(jobfile, {'role': role, 'output': str(OUT / name), 'entries': entries,
                   'gpu_preflight': str(gpu_file), 'levels': str(levels or B / 'resident_levels.json'),
                   'gray_manifest': str(gray) if gray else None})
    state['status'] = 'evaluating_' + name
    persist()
    run([PY, '-u', str(B / 'code/complete_proxy.py'), str(jobfile)], OUT / (name + '.log'))
    return load(OUT / name / 'metrics.json')


def finish(branch):
    verify_sources()
    assert state['steps_completed'] == 2560
    state.update(status='completed_fixed2560_pending_actual_visual_and_requirement_audit', branch=branch,
                 further_optimization_allowed=False, further_native_frames_allowed=False,
                 completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    persist()


def main():
    global bank
    verify_sources()
    assert load(B / 'baseline_QA/actual_visual_review.json')['status'] == 'passed_all28_baseline_panels_actually_viewed'
    persist()
    editor_script(B / 'code/read_camera_assets_editor.py', 'read_training_validation_camera_assets', 'train_validation')
    assert len(load(B / 'evidence/train_validation_camera_asset_readback.json')['rows']) == 28
    for block in range(1, 5):
        verify_sources()
        bankfile = OUT / ('anchor_bank_%d.json' % block)
        save(bankfile, {'anchors': bank, 'block': block, 'training_only': True,
                       'retention': 'latest2 chronological textures including all rejected checkpoints'})
        gpu_file = OUT / ('block_%d_GPU.json' % block)
        state['status'] = 'waiting_for_block_%d_GPU' % block
        persist()
        admit_gpu(gpu_file)
        session = OUT / ('codec_%d' % block)
        codec = start([PY, '-u', str(B / 'code/codec_service.py'), str(session), str(gpu_file)], OUT / ('codec_%d.log' % block))
        began = time.monotonic()
        while not (session / 'ready.json').exists():
            assert codec.poll() is None and time.monotonic() - began < 1800, 'Codec readiness failed'
            time.sleep(2)
        observation = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free', '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, check=True)
        (OUT / ('block_%d_before_optimizer_GPU.txt' % block)).write_text(observation.stdout)
        jobfile = OUT / ('block_%d_job.json' % block)
        save(jobfile, {'block': block, 'output': str(OUT / ('block_%d' % block)), 'codec_session': str(session),
                       'gpu_preflight': str(gpu_file), 'anchor_bank': str(bankfile),
                       'previous_checkpoint': state['checkpoints'].get(str((block - 1) * 640), {}).get('checkpoint_file')})
        state['status'] = 'running_fixed640_block_%d' % block
        persist()
        worker = start([PY, '-u', str(B / 'code/optimize_block.py'), str(jobfile)], OUT / ('block_%d.log' % block))
        assert worker.wait() == 0, 'Optimizer technical stop; no automatic restart'
        assert codec.wait(timeout=900) == 0, '641 codec service did not finish'
        infofile = OUT / ('block_%d/checkpoint.json' % block)
        info = load(infofile)
        step = block * 640
        assert info['step'] == step
        state['steps_completed'] = step
        state['checkpoints'][str(step)] = {'checkpoint_file': str(infofile), 'checkpoint_sha256': sha(infofile)}
        persist()
        _, all_rows = native('checkpoint_%d_native' % block, [(sid, 'C%d' % step, Path(info['png'])) for sid in TRAIN + VALID], 1)
        training_rows = {sid: all_rows[sid] for sid in TRAIN}
        validation_rows = {sid: all_rows[sid] for sid in VALID}
        decision = judge(reference, validation_rows)
        candidates[str(step)] = validation_rows
        state['checkpoints'][str(step)].update(validation_UE_rows=validation_rows, training_UE_rows=training_rows, decision=decision)
        save(OUT / ('checkpoint_%d_native/validation_decision.json' % block), decision)
        persist()
        sheet('training_%d' % step, TRAIN, {sid: [('stageI UE', baseline['training'][sid]['I'][0]['png']),
                                                 ('C%d UE' % step, training_rows[sid]['png'])] for sid in TRAIN})
        sheet('validation_%d' % step, VALID, {sid: [('stageI UE', reference[sid][0]['png']),
                                                   ('C%d UE' % step, validation_rows[sid]['png'])] for sid in VALID})
        complete_proxy('validation_proxy_%d' % step, 'validation',
                       {'BF': initial[0]['codec_entry'], 'I': initial[1]['codec_entry'], 'C%d' % step: info['codec_entry']})
        newest = {'anchor': 'C%d' % step, 'texture': info['png'], 'texture_sha256': info['png_sha256'],
                  'codec_entry': info['codec_entry'], 'codec_entry_sha256': info['codec_entry_sha256'],
                  'rows': {sid: {'native': [training_rows[sid]], 'full_proxy': info['full_proxy_rows'][sid]} for sid in TRAIN}}
        bank = [*bank, newest][-2:]
    assert state['steps_completed'] == 2560 and state['new_UE_frames'] == 252
    selection = choose(reference, candidates)
    save(OUT / 'choice.json', selection)
    key = selection['selected_step']
    info = load(state['checkpoints'][str(key)]['checkpoint_file'])
    png = B / 'frozen/selected.png'
    assert not png.exists()
    shutil.copyfile(info['png'], png)
    selected = {'optimization_steps_completed': 2560, 'selected_step': key, 'png': str(png), 'png_sha256': sha(png),
                'initial_png_sha256': CFG['initial_png_sha256'], 'original_bf_sha256': CFG['original_bf_sha256'],
                'selected_codec_entry': info['codec_entry'], 'initial_codec_entry': initial[1]['codec_entry'],
                'original_bf_codec_entry': initial[0]['codec_entry'], 'choice_sha256': sha(OUT / 'choice.json'),
                'optimization_source_freeze_sha256': sha(B / 'optimization_source_freeze.json'),
                'new_test_inputs_opened': False, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    save(B / 'selected_png_freeze.json', selected)
    _, confirmed = native('validation_confirmation', [(sid, 'selected_val_confirm', png) for sid in reversed(VALID)], 2)
    verdict = confirmation(reference, {sid: [candidates[str(key)][sid], confirmed[sid]] for sid in VALID})
    state['validation_confirmation'] = verdict
    save(OUT / 'validation_confirmation.json', verdict)
    sheet('validation_confirmation', VALID, {sid: [('stageI UE r2', reference[sid][1]['png']),
                                                 ('selected UE r2', confirmed[sid]['png'])] for sid in VALID})
    assert state['new_UE_frames'] == 260
    editor_script(B / 'code/prepare_views_editor.py', 'prepare_independent16_assets', 'test')
    editor_script(B / 'code/read_camera_assets_editor.py', 'read_independent16_camera_assets', 'test')
    assert len(load(B / 'evidence/test_camera_asset_readback.json')['rows']) == 16
    from PIL import Image
    neutral = OUT / 'neutral127.png'
    Image.new('RGB', (512, 512), (127, 127, 127)).save(neutral)
    review, _ = native('test16_gray', [(sid, 'gray_test', neutral) for sid in FINAL], 0)
    gray = {row['sample_id']: {'png': row['png'], 'sha256': row['png_sha256']} for row in review['rows']}
    grayfile = OUT / 'test16_gray_manifest.json'
    save(grayfile, {'rows': gray, 'not_added_to_original313': True})
    state.update(status='awaiting_actual_test16_correspondence_review', test_RGB_reads=True)
    persist()
    sheet('test16_correspondence', FINAL, {sid: [('old fixed reference', next((R / 'MovieRenders' / sid).glob('LS_TruckRendering.rgb.' + sid + '.*'))),
                                               ('new neutral UE', gray[sid]['png'])] for sid in FINAL})
    from test_context_panels import build as context_panels
    context_rows = context_panels(OUT / 'test16_mask_depth_context')
    save(OUT / 'test16_context_manifest.json', {'panels': context_rows})
    gatefile = B / 'test_correspondence_gate.json'
    while not gatefile.exists():
        time.sleep(30)
    gate = load(gatefile)
    assert gate['sample_ids'] == list(FINAL)
    assert gate['selected_png_freeze_sha256'] == sha(B / 'selected_png_freeze.json')
    assert gate['gray_manifest_sha256'] == sha(grayfile)
    assert gate['camera_asset_readback_sha256'] == sha(B / 'evidence/test_camera_asset_readback.json')
    if gate['status'] != 'passed_all16_actual_correspondence_review':
        finish('independent_input_invalid_no_replacement_no_attack_test_frames')
        return
    state['test_correspondence_gate_sha256'] = sha(gatefile)
    _, first_i = native('test16_I_r1', [(sid, 'I_test_r1', B / 'frozen/initial.png') for sid in FINAL], 1)
    levelsfile = OUT / 'test16_resident_levels.json'
    save(levelsfile, {'levels': test_levels, 'source': 'first actual stageI production draw, fixed across all BF/I/F repeats'})
    try:
        complete_proxy('test16_complete_proxy', 'test', {'BF': selected['original_bf_codec_entry'],
                       'I': selected['initial_codec_entry'], 'F': selected['selected_codec_entry']}, grayfile, levelsfile)
    except AssertionError:
        diagnostic = load(OUT / 'test16_complete_proxy/status.json')
        if 'geometric IoU below existing contract' not in diagnostic.get('error', ''):
            raise
        finish('independent_proxy_geometry_invalid_after_I16_no_replacement')
        return
    _, first_bf = native('test16_BF_r1', [(sid, 'BF_test_r1', B / 'frozen/original_bf.png') for sid in FINAL], 1)
    _, first_f = native('test16_F_r1', [(sid, 'F_test_r1', png) for sid in FINAL], 1)
    _, second_f = native('test16_F_r2', [(sid, 'F_test_r2', png) for sid in reversed(FINAL)], 2)
    _, second_bf = native('test16_BF_r2', [(sid, 'BF_test_r2', B / 'frozen/original_bf.png') for sid in reversed(FINAL)], 2)
    _, second_i = native('test16_I_r2', [(sid, 'I_test_r2', B / 'frozen/initial.png') for sid in reversed(FINAL)], 2)
    targets = {sid: {'BF': [first_bf[sid], second_bf[sid]], 'I': [first_i[sid], second_i[sid]],
                     'F': [first_f[sid], second_f[sid]]} for sid in FINAL}
    save(OUT / 'test16_native_metrics.json', {'targets': targets})
    for repeat in range(2):
        for start_condition in ['I', 'BF']:
            sheet('test16_%s_F_r%d' % (start_condition, repeat + 1), FINAL,
                  {sid: [(start_condition + ' UE', targets[sid][start_condition][repeat]['png']),
                         ('selected UE', targets[sid]['F'][repeat]['png'])] for sid in FINAL})
    assert state['new_UE_frames'] == 372
    finish('completed_full2560_and372_training_validation_and_independent16')


try:
    main()
except BaseException:
    state.update(status='failed_stopped_no_retry', error=traceback.format_exc())
    state['actual_completed_native_frames'] = 92 + sum(len(load(Path(folder) / 'status.json').get('results', {}))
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
