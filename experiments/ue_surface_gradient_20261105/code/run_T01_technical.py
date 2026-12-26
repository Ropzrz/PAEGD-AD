"""Approved T01 technical preparation. One new production gray, no attack evaluation."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import capture_budget
from freeze_inputs import PREVIOUS, STAGE, checked, load, sha
import optimization_capture_vulkan as native
import production_capture
from run_aux_capture import BASE, save, utc

T01 = STAGE / 'independent_T01'
SID = '2693'
OLD_POOL_QUEUE = production_capture.pool_queue
OLD_PREPARE = production_capture.prepare


def status(name, **extra):
    save(T01 / 'technical_status.json', {'status': name, 'pid': os.getpid(), 'utc': utc(), **extra})


def verify():
    for path, digest in load(T01 / 'authorization.json')['bindings'].items():
        checked(path, digest)


def editor():
    proof = load(STAGE / 'asset_source_freeze.json')
    env = {**os.environ, **proof['environment'], 'CUDA_VISIBLE_DEVICES': ''}
    with (BASE / 'guarded_organizer.lock').open('a') as organizer, (BASE / 'guarded_collection.lock').open('a') as collection:
        fcntl.flock(organizer, fcntl.LOCK_EX)
        fcntl.flock(collection, fcntl.LOCK_EX)
        for role in ('prepare', 'readback'):
            verify()
            script = T01 / f'{role}_T01_editor.py'
            command = [proof['engine_cmd'], proof['project'], '/Game/CityStreets/Maps/CityStreets',
                       '-ddc=InstalledNoZenLocalFallback', '-editor', '-nullrhi', '-unattended', '-nohmd',
                       '-corelimit=8', '-ExecutePythonScript=' + str(script), '-ScriptErrorsAreFatal',
                       '-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities', '-nosplash', '-nosound',
                       '-stdout', '-abslog=' + str(T01 / f'{role}_engine.log')]
            status(f'{role}_isolated_2693_NullRHI')
            with (T01 / f'{role}_stdout.log').open('x') as log:
                subprocess.run(command, cwd=STAGE, env=env, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, timeout=2400, check=True)
        assets = load(T01 / 'prepared_assets_pool24.json')
        readback = load(T01 / 'data/pool24_camera_asset_readback.json')
        assert [row['sample_id'] for row in assets['views']] == [SID]
        assert [row['sample_id'] for row in readback['rows']] == [SID]
        assert not assets['original_assets_saved'] and not readback['assets_saved']
        assert readback['MRQ_or_image_calls'] == 0


def pool_queue(sid, folder, template):
    if sid != SID:
        return OLD_POOL_QUEUE(sid, folder, template)
    production_capture.STAGE = T01
    try:
        return OLD_POOL_QUEUE(sid, folder, template)
    finally:
        production_capture.STAGE = STAGE


def routed_load(path):
    if Path(path) == STAGE / 'input_freeze.json':
        return load(T01 / 'evaluation_inputs.json')
    return load(path)


def prepare(folder, request):
    verify()
    OLD_PREPARE(folder, request)
    path = folder / 'plan.json'
    plan = load(path)
    bindings = (T01 / 'authorization.json', T01 / 'evaluation_inputs.json', Path(__file__))
    plan['bound_dependencies'].update({str(p): sha(p) for p in bindings})
    save(path, plan)


def configure_capture():
    production_capture.load = routed_load
    production_capture.pool_queue = pool_queue
    native.prepare = prepare
    capture_budget.load = routed_load


def geometry(receipt):
    import importlib.util
    import csv
    script = T01 / 'build_2693_context.py'
    spec = importlib.util.spec_from_file_location('geometry_T01', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.admitted_grays = lambda _: {SID: {'image': load(receipt), 'receipt': str(receipt),
                                            'receipt_sha256': sha(receipt)}}
    while True:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
                                          '--format=csv,noheader,nounits'], text=True)
        candidates = [(int(util), -int(free), int(index), gpu) for index, gpu, free, util in
                      csv.reader(output.splitlines(), skipinitialspace=True) if int(free) >= 5500]
        if candidates:
            break
        status('waiting_for_2693_geometry_5500_MiB')
        time.sleep(20)
    util, free, index, gpu = min(candidates)
    status('building_2693_geometry', gpu=index, free_mib=-free)
    module.build(T01 / 'geometry', {'chosen': {'uuid': gpu, 'physical_index': index, 'free_mib': -free}})
    import final_technical_qa
    final_technical_qa.STAGE = T01
    final_technical_qa.make_panels(T01 / 'panels')
    status('waiting_for_actual_2693_technical_review')


def main():
    verify()
    assert not (STAGE / 'final_technical_QA_freeze.json').exists()
    assert not (STAGE / 'final_evaluation').exists()
    assert not (STAGE / 'selected_texture_freeze.json').exists()
    editor()
    verify()
    configure_capture()
    gray = PREVIOUS / 'frozen/neutral127.png'
    request = {'role': 'final_gray', 'sample_id': SID, 'condition': 'neutral_gray',
               'repeat': 1, 'png': str(gray), 'png_sha256': sha(gray)}
    target = T01 / 'gray_2693'
    status('waiting_or_rendering_single_2693_gray')
    native.capture(target, request, {os.getpid()})
    geometry(target / 'production_receipt.json')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        status('T01_stopped_preserve_evidence_no_retry', error=traceback.format_exc())
        raise
