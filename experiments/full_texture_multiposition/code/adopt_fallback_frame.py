"""Verify a cross-host render before registering it in the frozen final queue."""
import argparse
from pathlib import Path
import shutil

from plan_final_production import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    parser.add_argument('evidence', type=Path, help='Transferred fallback evidence directory')
    parser.add_argument('frame', help='Frozen frame directory name')
    args = parser.parse_args()
    queue = read(args.queue)
    request, = [row for row in queue['queue'] if Path(row['plan']).parent.name == args.frame]
    source = Path(request['plan'])
    birth = args.evidence / 'candidate_path_audit.json'
    candidate = args.evidence / 'plan.json'
    receipt = args.evidence / 'fallback_receipt.json'
    png = args.evidence / 'frame.png'
    runtime = args.evidence / 'shared_runtime_P02.json'
    mapping, original, alternate, rendered, admission = map(read, (birth, source, candidate, receipt, runtime))
    if sha(source) != request['plan_sha256'] or sha(source) != mapping['source_plan_sha256']:
        parser.error('Frozen source plan mismatch')
    if sha(candidate) != mapping['candidate_plan_sha256'] or sha(candidate) != rendered['candidate_plan_sha256']:
        parser.error('Fallback candidate plan mismatch')
    bindings = original['bound_dependencies']
    remapped = {mapping['path_remaps'].get(path, path): digest for path, digest in bindings.items()}
    if len(remapped) != len(bindings) or alternate != {**original, 'bound_dependencies': remapped}:
        parser.error('Fallback differences extend beyond dependency paths')
    texture = queue['selected_textures'][request['condition']]
    if (rendered['source_plan_sha256'] != sha(source) or rendered['view_id'] != request['view_id']
            or original['jobs'][0]['texture_replay']['png_sha256'] != texture['png_sha256']
            or rendered['sha256'] != sha(png) or not admission['passed']):
        parser.error('Fallback receipt, image or shared lifecycle verification failed')
    destination = source.parent / 'fallback_56'
    target = source.parent / 'production_receipt.json'
    if target.exists() or (source.parent / 'status.json').exists():
        parser.error('Original renderer already started or completed this observation')
    destination.mkdir()
    artifact = destination / 'frame.png'
    shutil.copyfile(png, artifact)
    if sha(artifact) != rendered['sha256']:
        raise RuntimeError('Copied fallback image hash mismatch')
    write(target, {**rendered, 'png': str(artifact.resolve()), 'queue_sha256': sha(args.queue),
                   'plan_sha256': request['plan_sha256'], 'texture_sha256': texture['png_sha256'],
                   'condition': request['condition'], 'domain': f"UE{request['repeat']}",
                   'fallback_source_hashes': {str(path.resolve()): sha(path)
                                              for path in (birth, candidate, receipt, runtime)}})


if __name__ == '__main__':
    main()
