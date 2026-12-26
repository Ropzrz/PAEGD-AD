"""Render reserved first-round observations on .56 and hand back their evidence."""
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    root, stage = (Path(arg).resolve() for arg in sys.argv[1:])
    series = root / 'experiments/full_texture_multiposition'
    relative_adapter = Path('TACO_Reproduction/experiments/prn_ue_loop_20261103/code/native_adapter')
    sys.path[:0] = [str(stage / 'staged' / relative_adapter), str(series / 'code'),
                    str(root / 'experiments/ue_surface_gradient_20261105/code')]
    import draw_capture_core as driver
    import native_admission_P02 as p02
    from plan_final_production import read, sha, write
    from render_gray_witnesses import inspect
    from render_moved_gray_batch import is_no_output_oom
    from run_aux_capture import BASE
    from shared_production_gate import SharedProductionGate

    remote_run = series / 'execution_main'
    remote_queue = remote_run / 'final_ue'
    peer = '10.8.176.54'
    ssh = ['ssh', '-i', str(Path.home() / '.ssh/taco_migrate_54_ed25519'), '-o', 'IdentitiesOnly=yes',
           '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-p', '51666']

    def remote(*command):
        return subprocess.check_output([*ssh, '-n', peer, shlex.join(map(str, command))], text=True)

    source_dir = stage / 'batch_source'
    source_queue = source_dir / 'queue.json'
    queue = read(source_queue)
    records = queue['queue']
    labels = [Path(row['plan']).parent.name for row in records]
    assert len(labels) == len(set(labels)) == 144
    assert remote('sha256sum', remote_queue / 'queue.json').split()[0] == sha(source_queue)
    output = stage / 'batch_render'
    output.mkdir(exist_ok=True)
    p02.ORIGINAL_RENDER = driver.render

    with (output / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gate = SharedProductionGate(root, output, BASE / 'guarded_collection.lock')
        for index in range(71, 35, -1):
            label = labels[index]
            source = source_dir / label / 'plan.json'
            target = remote_queue / label / 'production_receipt.json'
            status = remote_queue / label / 'status.json'
            state = remote_queue / 'production_worker.json'
            command = ('import json,pathlib,sys; state,receipt,status=map(pathlib.Path,sys.argv[1:]); '
                       'd=json.loads(state.read_text()); print(json.dumps([d.get("active_frame"), '
                       'receipt.exists(), status.exists()]))')
            active, has_receipt, started = json.loads(remote('python3', '-c', command, state, target, status))
            if has_receipt:
                continue
            if active not in labels or index - labels.index(active) < 12 or started:
                print(f'Leaving {label} and remaining work to the .54 queue', flush=True)
                break
            source_sha = sha(source)
            assert source_sha == records[index]['plan_sha256']
            original = read(source)
            folder = output / label
            folder.mkdir(exist_ok=True)
            remaps, bindings = {}, {}
            for name, digest in original['bound_dependencies'].items():
                path = Path(name)
                if path.is_relative_to(root.parent):
                    staged = stage / 'staged' / path.relative_to(root.parent)
                    if staged.is_file():
                        remaps[name] = str(staged)
                        path = staged
                bindings[str(path)] = digest
            assert len(bindings) == len(original['bound_dependencies'])
            plan = {**original, 'bound_dependencies': bindings}
            candidate = folder / 'plan.json'
            if not candidate.exists():
                write(candidate, plan)
            assert read(candidate) == plan
            mapping = folder / 'candidate_path_audit.json'
            proof = {'source_plan_sha256': source_sha, 'candidate_plan_sha256': sha(candidate),
                     'verified_bindings': len(bindings), 'path_remaps': remaps}
            if not mapping.exists():
                write(mapping, proof)
            assert read(mapping) == proof
            receipt = folder / 'fallback_receipt.json'
            attempt = folder
            if not receipt.exists():
                try:
                    if not (folder / 'status.json').exists():
                        gate.render(folder, plan, lambda: None)
                except RuntimeError:
                    if not is_no_output_oom(folder, plan):
                        raise
                if is_no_output_oom(folder, plan):
                    attempt = folder / 'recovery01'
                    attempt.mkdir(exist_ok=True)
                    retry_plan = attempt / 'plan.json'
                    if not retry_plan.exists():
                        write(retry_plan, plan)
                    assert sha(retry_plan) == sha(candidate)
                    if not (attempt / 'status.json').exists():
                        gate.render(attempt, plan, lambda: None)
                result = inspect(attempt, plan, sha)
                write(receipt, {**result, 'candidate_plan_sha256': sha(candidate),
                                'source_plan_sha256': source_sha, 'host': '3090-1',
                                'attempt': str(attempt)})
            attempt = Path(read(receipt).get('attempt', str(folder)))
            runtime = attempt / 'shared_runtime_P02.json'
            if not runtime.exists():
                admission = read(attempt / 'gpu_preflight.json')
                assert admission['a02_mode'] == 'original'
                assert admission['chosen']['free_mib'] >= 20000
                assert not admission['chosen']['foreign_pids_at_admission']
                observations = attempt / f'{label}_memory.jsonl'
                samples = [json.loads(line) for line in observations.read_text().splitlines()]
                assert samples
                runtime = attempt / 'original_runtime.json'
                if not runtime.exists():
                    write(runtime, {'passed': True, 'mode': 'original_admission', 'admission': admission,
                                    'native_receipt_sha256': sha(receipt), 'samples': samples})
            if not read(runtime)['passed']:
                raise RuntimeError(f'Shared runtime evidence failed for {label}')
            image = Path(read(receipt)['png'])
            incoming = remote_run / 'fallback_56_incoming' / label
            remote('mkdir', '-p', incoming)
            copy = ['rsync', '-a', '-e', shlex.join(ssh)]
            subprocess.run([*copy, mapping, candidate, receipt, f'{peer}:{incoming}/'], check=True)
            subprocess.run([*copy, runtime, f'{peer}:{incoming}/shared_runtime_P02.json'], check=True)
            subprocess.run([*copy, image, f'{peer}:{incoming}/frame.png'], check=True)
            remote('python3', series / 'code/adopt_fallback_frame.py', remote_queue / 'queue.json', incoming, label)
            print(f'Adopted {label}', flush=True)


if __name__ == '__main__':
    main()
