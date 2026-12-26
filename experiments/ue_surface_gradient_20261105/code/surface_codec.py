"""Use the unchanged UE Oodle worker with a bounded, stage-owned session."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from freeze_inputs import PREVIOUS, R, checked, load, sha
from run_aux_capture import BASE, RUNTIME, save

sys.path.insert(0, str(R / 'code'))
from ue_codec_client import UECodecClient


class CodecSession:
    def __init__(self, folder, limit, *, gpu=None):
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=False)
        self.limit = limit
        for name in ('requests', 'responses', 'payloads', 'client_pngs'):
            (self.folder / name).mkdir()
        self.editor = PREVIOUS / 'code/codec_editor.py'
        original = load(PREVIOUS / 'execution_source_freeze.json')['bindings']
        checked(self.editor, original[str(self.editor)])
        project = BASE / 'codec_bridge/20261028_160425_UTC/CodecProbe.uproject'
        build = load(project.parent / 'build_report.json')
        binary = project.parent / 'Binaries/Linux/libUnrealEditor-CodecProbe.so'
        assert build['exit_code'] == 0
        checked(binary, build['binary_sha256'])
        mode = 'NullRHI' if gpu is None else 'Vulkan'
        save(self.folder / 'session.json', {'max_requests': limit, 'editor_sha256': sha(self.editor),
                                            'transport': mode, 'original_build_sha256': sha(project.parent / 'build_report.json')})
        engine = BASE / 'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'
        command = [str(engine), str(project), '/Engine/Maps/Entry', '-editor', '-ddc=InstalledNoZenLocalFallback',
                   '-unattended', '-nosplash', '-nosound', '-nohmd', '-corelimit=4', '-ScriptErrorsAreFatal',
                   '-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities', '-ExecutePythonScript=' + str(self.editor),
                   '-abslog=' + str(self.folder / 'engine.log')]
        env = {**os.environ, 'TACO_CODEC_ONLINE_SESSION': str(self.folder),
               'LD_LIBRARY_PATH': f'{RUNTIME}:{RUNTIME}/pulseaudio'}
        if gpu is None:
            command.append('-NullRHI')
            env['CUDA_VISIBLE_DEVICES'] = ''
        else:
            command += ['-vulkan', '-RenderOffscreen', gpu['ue_graphicsadapter_argument']]
            env.update(gpu['launch_environment'])
            env.pop('CUDA_VISIBLE_DEVICES', None)
        self.stream = (self.folder / 'stdout.log').open('x')
        self.process = subprocess.Popen(command, cwd=project.parent, env=env, stdin=subprocess.DEVNULL,
                                        stdout=self.stream, stderr=subprocess.STDOUT, start_new_session=True)
        save(self.folder / 'launch.json', {'pid': self.process.pid, 'command': command, 'transport': mode})
        start = time.monotonic()
        try:
            while not (self.folder / 'ready.json').is_file():
                if self.process.poll() is not None or time.monotonic() - start > 600:
                    raise RuntimeError('Oodle worker did not become ready. Inspect its actual handle and logs.')
                time.sleep(0.2)
            self.client = UECodecClient(self.folder, timeout=600)
        except BaseException:
            self.abort()
            raise

    def encode(self, png, entry):
        if self.client.next_id >= self.limit or self.process.poll() is not None:
            raise RuntimeError('Bounded codec worker unavailable')
        self.client.encode_png(png)
        number = self.client.next_id - 1
        response = self.client.last_response
        metadata = response['metadata']
        assert metadata['encoder'] == 'UE5 Oodle Texture' and metadata['pixel_format'] == 'PF_DXT1'
        assert metadata['srgb'] and metadata['oodle_effort'] == 20 and metadata['oodle_rdo'] == 0
        assert not response['assets_saved'] and len(metadata['mips']) == 10
        response_file = self.folder / 'responses' / f'{number:06d}.json'
        record = {'png': str(png), 'png_sha256': sha(png), 'response': str(response_file),
                  'response_sha256': sha(response_file), 'mips': [{**row, 'sha256': sha(row['file'])}
                                                               for row in metadata['mips']],
                  'cache_hit': response['cache_hit'], 'logical_request_id': number}
        with Path(entry).open('x') as out:
            json.dump(record, out, indent=2)
        return record

    def completed(self):
        assert self.client.next_id == self.limit and self.process.wait(timeout=120) == 0
        assert load(self.folder / 'worker_completed.json')['requests'] == self.limit
        self.stream.close()

    def abort(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.stream.close()
