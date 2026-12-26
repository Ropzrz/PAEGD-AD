"""Generate UE Oodle mip chains using the authorized GPU and shared UE lock."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from native_launch_lock import admitted_native_launch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('queue', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root, queue_path, output = args.root.resolve(), args.queue.resolve(), args.output.resolve()
    sys.path.insert(0, str(root / 'experiments/ue_surface_gradient_20261105/code'))
    from freeze_inputs import sha
    from surface_codec import CodecSession
    from run_aux_capture import BASE
    queue = json.loads(queue_path.read_bytes())
    assert queue['kind'] == 'paired_retrain_capture' and len(queue['selected_textures']) == 7
    assert not output.exists()
    output.mkdir(parents=True)
    textures = queue['selected_textures']
    assert all(sha(t['png']) == t['png_sha256'] for t in textures.values())
    selector = root / 'experiments/full_texture_multiposition/execution_main/launch_logs/long_gpu54_admission_probe.py'
    def idle(folder):
        while True:
            evidence = folder / f'admission_{time.time_ns()}.json'
            try:
                proc = subprocess.run(['python3', str(selector), '--min-free-mib', '20000', '--stable-seconds', '60',
                    '--exclude-gpus', '0,1', '--output', str(evidence)], timeout=420)
                if proc.returncode == 0 and evidence.exists():
                    data = json.loads(evidence.read_bytes())
                    if data.get('chosen') and data['chosen']['physical_index'] == 2 and not data['chosen']['foreign_pids_at_admission']:
                        return data
            except subprocess.TimeoutExpired:
                pass
            time.sleep(30)
    rows = {}
    with admitted_native_launch(output, BASE / 'guarded_collection.lock', idle) as gpu:
        worker = CodecSession(output / 'session', len(textures), gpu=gpu)
        try:
            for name, texture in textures.items():
                entry = output / (name + '.json')
                result = worker.encode(Path(texture['png']), entry)
                assert result['png_sha256'] == texture['png_sha256']
                rows[name] = {'entry': str(entry), 'entry_sha256': sha(entry)}
            worker.completed()
        finally:
            worker.abort()
    with (output / 'manifest.json').open('x', encoding='utf-8') as f:
        json.dump({'status': 'complete', 'queue_sha256': sha(queue_path), 'textures': rows}, f, indent=2)

if __name__ == '__main__':
    main()
