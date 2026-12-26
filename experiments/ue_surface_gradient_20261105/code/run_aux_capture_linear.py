"""Run one budgeted UE auxiliary job or one CPU editor API preflight."""

import argparse
import csv
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from freeze_inputs import STAGE, SHARED, PROFILE, checked, load, sha


BASE = Path('/data/zhurunze/ue-gray-migration')
RUNTIME = BASE / 'runtime/usr/lib/x86_64-linux-gnu'
AUX_CVARS = {'r.EyeAdaptationQuality': 0, 'r.BloomQuality': 0, 'r.MotionBlurQuality': 0,
             'r.DepthOfFieldQuality': 0, 'r.LensFlareQuality': 0, 'r.Fog': 0,
             'r.VolumetricFog': 0, 'r.ScreenPercentage': 100,
             'ShowFlag.PostProcessing': 0, 'ShowFlag.EyeAdaptation': 0,
             'ShowFlag.Atmosphere': 0, 'ShowFlag.Fog': 0}


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def source_job(sid, frozen):
    anchor = frozen['reused_opt_I_anchors'].get(sid)
    if anchor is None:
        source = load(SHARED / 'data/source_review_and_split.json')
        anchor = next(row for group in source['groups'].values() for row in group
                      if row['sample_id'] == sid and row['production_profile_sha256'] == PROFILE
                      and not row['technical_exclusion_reasons'])
    checked(anchor['plan'], anchor['plan_sha256'])
    plan = load(anchor['plan'])
    label = Path(anchor['native_png']).parent.name
    job, = [row for row in plan['jobs'] if row['sample_id'] == sid and row['label'] == label]
    manifest = Path(job['manifest'])
    if not manifest.is_absolute():
        manifest = BASE / 'probe_inputs' / manifest
    checked(manifest, job['manifest_sha256'])
    assert plan['profile_sha256'] == PROFILE
    return plan, job, manifest


def idle_gpu(folder):
    def query(scope, columns):
        data = subprocess.check_output(['nvidia-smi', f'--query-{scope}={columns}',
                                        '--format=csv,noheader,nounits'], text=True)
        return list(csv.reader(data.splitlines()))

    while True:
        indices = {uid.strip(): int(index) for index, uid in query('gpu', 'index,uuid')}
        busy = {indices[uid.strip()] for uid, _ in query('compute-apps', 'gpu_uuid,pid')}
        evidence = folder / 'gpu_preflight.json'
        command = ['python3', str(BASE / 'select_ue_guarded_gpu.py'), '--min-free-mib', '20000',
                   '--stable-seconds', '60', '--exclude-gpus', ','.join(map(str, sorted(busy))),
                   '--output', str(evidence)]
        subprocess.run(command, capture_output=True, check=False)
        data = load(evidence)
        candidate = data.get('chosen')
        if candidate and not candidate['foreign_pids_at_admission']:
            return data
        save(folder / 'status.json', {'status': 'waiting_for_idle_GPU_20000MiB_60s', 'utc': utc()})
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sid', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('nullrhi_preflight', 'capture'), required=True)
    args = parser.parse_args()
    frozen = load(STAGE / 'input_freeze.json')
    assert args.sid in frozen['optimization_ids']
    folder = args.output.resolve()
    if folder.parent != STAGE or not folder.name.replace('_', '').isalnum():
        raise ValueError('Use a unique output folder under the current stage')
    folder.mkdir(exist_ok=False)
    plan, job, manifest = source_job(args.sid, frozen)
    project = Path(plan['project'])
    engine = Path(plan['engine']) / 'Engine/Binaries/Linux/UnrealEditor-Cmd'
    script = Path(__file__).with_name('ue_uv_editor_linear.py')
    canonical = project.parent / 'Saved/MovieRenderPipeline/QueueManifest.utxt'
    canonical.parent.mkdir(parents=True, exist_ok=True)
    request = {'mode': args.mode, 'sample_id': args.sid, 'manifest': str(canonical),
               'manifest_sha256': sha(manifest), 'namespace': '/Game/TACOReplay/SurfaceAux_' + folder.name,
               'materials': job['texture_replay']['materials'], 'output_dir': str(folder / 'outputs'),
               'receipt': str(folder / 'receipt.json'), 'cvars': {**plan['profile']['cvars'], **AUX_CVARS}}
    save(folder / 'request.json', request)
    if args.mode == 'capture':
        admitted = STAGE / 'aux_linear_transport_preflight/receipt.json'
        admission = load(admitted)
        assert admission['status'] == 'aux_graph_and_queue_preflight_passed'
        preflight_launch = load(admitted.parent / 'launch.json')
        assert preflight_launch['editor_sha256'] == sha(script)
        assert load(admitted.parent / 'status.json')['protected_assets_unchanged']
    protected = plan['protected_asset_sha256']
    # Serialize with the original production coordinator while staging its queue path.
    with (BASE / 'guarded_collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        gpu = idle_gpu(folder) if args.mode == 'capture' else None
        if gpu is not None:
            previous_attempts = list(STAGE.glob('*/aux_attempt_reserved.json'))
            if len(previous_attempts) >= 17:
                raise RuntimeError('Auxiliary sub-budget exhausted')
            prior = [load(p) for p in previous_attempts]
            same = [row for row in prior if row['sample_id'] == args.sid]
            if same:
                assert args.sid == '1541' and folder.name == 'aux_linear_witness_1541' and len(same) == 1
                checked(STAGE / 'aux_witness_1541/receipt.json',
                        'b93184ec3493e1b009e6d4bb1ae25af8d867e0d2b09fa35bb9f119d01bcfd597')
                old = load(STAGE / 'workflow/status.json')
                assert old['status'] == 'stopped_preserve_all_evidence'
                assert 'make_1541_witness_review' in old['error']
            save(folder / 'aux_attempt_reserved.json', {'sample_id': args.sid, 'utc': utc(),
                                                        'requested_outputs': 1, 'counts_toward_300': True})
        cmd = [str(engine), str(project), '/Engine/Maps/Entry' if gpu is None else plan['map'].split('.')[0],
               '-editor', '-unattended', '-nosplash', '-nosound', '-ddc=InstalledNoZenLocalFallback',
               '-corelimit=4', '-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities,MovieRenderPipeline',
               '-ScriptErrorsAreFatal', '-ExecutePythonScript=' + str(script), '-abslog=' + str(folder / 'engine.log')]
        env = {**os.environ, 'LD_LIBRARY_PATH': f'{RUNTIME}:{RUNTIME}/pulseaudio',
               'TACO_SURFACE_AUX_REQUEST': str(folder / 'request.json')}
        if gpu is None:
            cmd.append('-NullRHI')
            env['CUDA_VISIBLE_DEVICES'] = ''
        else:
            cmd += ['-vulkan', '-RenderOffscreen', '-nohmd', '-resx=640', '-resy=360', gpu['ue_graphicsadapter_argument']]
            env.update(gpu['launch_environment'])
            env.pop('CUDA_VISIBLE_DEVICES', None)
        for path, digest in protected.items():
            checked(path, digest)
        old = canonical.read_bytes() if canonical.exists() else None
        if old is not None:
            (folder / 'previous_canonical.utxt').write_bytes(old)
        try:
            shutil.copyfile(manifest, canonical)
            with (folder / 'worker.log').open('x') as out:
                process = subprocess.Popen(cmd, env=env, cwd=project.parent, stdin=subprocess.DEVNULL,
                                           stdout=out, stderr=subprocess.STDOUT)
                save(folder / 'launch.json', {'pid': process.pid, 'command': cmd, 'gpu': gpu,
                                               'editor_sha256': sha(script), 'request_sha256': sha(folder / 'request.json')})
                result = process.wait()
        finally:
            if old is None:
                canonical.unlink(missing_ok=True)
            else:
                canonical.write_bytes(old)
        for path, digest in protected.items():
            checked(path, digest)
        outputs = list((folder / 'outputs').rglob('*.*'))
        save(folder / 'status.json', {'status': 'editor_exited', 'return_code': result, 'utc': utc(),
                                      'outputs': [{'path': str(p), 'sha256': sha(p)} for p in outputs],
                                      'protected_assets_unchanged': True})
        if result:
            raise SystemExit(result)


if __name__ == '__main__':
    main()
