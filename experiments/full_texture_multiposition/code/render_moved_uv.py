"""Run a separate UV or geometry auxiliary pass on a moved production sequence."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from native_launch_lock import admitted_native_launch, native_lock


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('native_plan', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pass-kind', choices=('uv', 'geometry'), default='uv')
    parser.add_argument('--preflight-receipt', type=Path,
                        help='Omit for NullRHI API and queue preflight.')
    parser.add_argument('--resume-waiting', action='store_true')
    args = parser.parse_args()
    stage = args.root / 'experiments/ue_surface_gradient_20261105/code'
    sys.path.insert(0, str(stage))
    from freeze_inputs import checked, sha
    from run_aux_capture import AUX_CVARS, BASE, RUNTIME, idle_gpu, save
    from run_aux_capture_linear import AUX_CVARS as LINEAR_UV_CVARS

    plan = read(args.native_plan)
    job, = plan['jobs']
    manifest = Path(job['manifest'])
    checked(manifest, job['manifest_sha256'])
    geometry = args.pass_kind == 'geometry'
    script = Path(__file__).with_name('moved_geometry_editor.py') if geometry else stage / 'ue_uv_editor_linear.py'
    preflight_status = 'geometry_graph_and_queue_preflight_passed' if geometry else 'aux_graph_and_queue_preflight_passed'
    capture_status = 'geometry_capture_pending_QA' if geometry else 'captured_aux_pending_alignment_QA'
    if args.preflight_receipt:
        previous = read(args.preflight_receipt)
        assert previous['status'] == preflight_status
        launch = read(args.preflight_receipt.parent / 'launch.json')
        assert launch['editor_sha256'] == sha(script)
        assert read(args.preflight_receipt.parent / 'status.json')['protected_assets_unchanged']
    out = args.output.resolve()
    if args.resume_waiting:
        assert args.preflight_receipt and out.is_dir()
        assert read(out / 'status.json')['status'] == 'waiting_for_idle_GPU_20000MiB_60s'
        assert not any((out / name).exists() for name in ('launch.json', 'receipt.json', 'outputs'))
    else:
        out.mkdir(exist_ok=False)
    project = Path(plan['project'])
    protected = dict(plan['protected_asset_sha256'])
    if geometry:
        content = project.parent / 'Content'
        plugin = project.parent / 'Plugins/MatrixCityPlugin'
        for asset in (content / 'Pending_MoviePipelinePrimaryConfig.uasset', content / 'Material/Mask.uasset',
                      plugin / 'Content/Materials/PPM_DepthMap_Parent.uasset',
                      plugin / 'Binaries/Linux/libUnrealEditor-MatrixCityPlugin.so'):
            protected[str(asset)] = sha(asset)
    if args.resume_waiting:
        assert read(out / 'protected_assets.json') == protected
    else:
        save(out / 'protected_assets.json', protected)
    engine = Path(plan['engine']) / 'Engine/Binaries/Linux/UnrealEditor-Cmd'
    canonical = project.parent / 'Saved/MovieRenderPipeline/QueueManifest.utxt'
    canonical.parent.mkdir(parents=True, exist_ok=True)
    request = {
        'mode': 'capture' if args.preflight_receipt else 'nullrhi_preflight',
        'sample_id': job['sample_id'], 'manifest': str(canonical),
        'manifest_sha256': sha(manifest), 'namespace': '/Game/TACOReplay/SurfaceAux_Moved_' + out.name,
        'materials': job['texture_replay']['materials'], 'output_dir': str(out / 'outputs'),
        'receipt': str(out / 'receipt.json'),
        'cvars': {**plan['profile']['cvars'], **(AUX_CVARS if geometry else LINEAR_UV_CVARS)},
    }
    if args.resume_waiting:
        assert read(out / 'request.json') == request
    else:
        save(out / 'request.json', request)
    lock_path = BASE / 'guarded_collection.lock'
    launch = admitted_native_launch(out, lock_path, idle_gpu) if args.preflight_receipt else native_lock(lock_path)
    with launch as gpu:
        cmd = [str(engine), str(project), plan['map'].split('.')[0] if gpu else '/Engine/Maps/Entry',
               '-editor', '-unattended', '-nosplash', '-nosound', '-NoCrashReporter',
               '-ddc=InstalledNoZenLocalFallback', '-corelimit=4',
               '-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities,MovieRenderPipeline',
               '-ExecutePythonScript=' + str(script), '-abslog=' + str(out / 'engine.log')]
        env = {**os.environ, 'LD_LIBRARY_PATH': f'{RUNTIME}:{RUNTIME}/pulseaudio',
               'TACO_SURFACE_AUX_REQUEST': str(out / 'request.json')}
        if gpu:
            cmd += ['-vulkan', '-RenderOffscreen', '-nohmd', '-resx=640', '-resy=360',
                    gpu['ue_graphicsadapter_argument']]
            env.update(gpu['launch_environment'])
            env.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            cmd.append('-NullRHI')
            env['CUDA_VISIBLE_DEVICES'] = ''
        for path, digest in protected.items():
            checked(path, digest)
        previous = canonical.read_bytes() if canonical.exists() else None
        try:
            shutil.copyfile(manifest, canonical)
            with (out / 'worker.log').open('x') as log:
                process = subprocess.Popen(cmd, cwd=project.parent, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT)
                save(out / 'launch.json', {'pid': process.pid, 'gpu': gpu, 'command': cmd,
                                            'editor_sha256': sha(script), 'request_sha256': sha(out / 'request.json')})
                rc = process.wait()
        finally:
            if previous is None:
                canonical.unlink(missing_ok=True)
            else:
                canonical.write_bytes(previous)
        for path, digest in protected.items():
            checked(path, digest)
    receipt = read(out / 'receipt.json') if (out / 'receipt.json').is_file() else {}
    expected = capture_status if gpu else preflight_status
    passed = rc == 0 and receipt.get('status') == expected
    save(out / 'status.json', {'status': 'passed' if passed else 'failed', 'return_code': rc,
                               'protected_assets_unchanged': True, 'new_native_images': len(
                                   list((out / 'outputs').rglob('*.jpeg' if geometry else '*.exr')))})
    if not passed:
        raise RuntimeError(f'UE moved UV pass did not complete: {out}')


if __name__ == '__main__':
    main()
