"""Build incremental technical QA panels from admitted grays and precomputed geometry."""

import argparse
import json
from pathlib import Path

from freeze_inputs import STAGE, checked, load, sha
from build_final_context import admitted_grays
import final_technical_qa


def generate(output):
    frozen_path = STAGE / 'input_freeze.json'
    frozen = load(frozen_path)
    cached_path = STAGE / 'final_geometry_precompute_A03/manifest.json'
    cached = load(cached_path)
    for filename, digest in cached['source_bindings'].items():
        checked(filename, digest)
    assert cached['source_bindings'][str(frozen_path)] == sha(frozen_path)
    grays = admitted_grays(frozen)
    assert grays
    from sys import path
    from freeze_inputs import R
    path.insert(0, str(R / 'code'))
    from dataset import TACODataset

    reader = TACODataset.__new__(TACODataset)
    rows = {}
    pool = frozen['final_pool']
    for view in pool:
        sid = view['sample_id']
        if sid not in grays:
            continue
        source, geometry = grays[sid], cached['rows'][sid]
        checked(geometry['geometry'], geometry['geometry_sha256'])
        meta, mask = (Path(view[key]) for key in ('metadata', 'mask'))
        for file, key in ((meta, 'metadata_sha256'), (mask, 'mask_sha256')):
            assert geometry[key] == view[key]
            checked(file, view[key])
        files = {'metadata': meta, 'target_mask': mask,
                 'reference': reader._resolve_pass_file(meta.parent, 'rgb', sid),
                 'depth': reader._resolve_pass_file(meta.parent, 'Depth', sid),
                 'gray': Path(source['image']['png'])}
        rows[sid] = {**geometry,
                     'inputs': {name: {'path': str(file), 'sha256': sha(file)} for name, file in files.items()},
                     'gray_receipt': source['receipt'], 'gray_receipt_sha256': source['receipt_sha256']}
        assert rows[sid]['inputs']['gray']['sha256'] == source['image']['png_sha256']
    output.mkdir(exist_ok=False)
    with (output / 'pool_context_manifest.json').open('x') as stream:
        json.dump({'status': 'incremental_technical_only_not_a_final_gate',
                   'pool_ids': [r['sample_id'] for r in pool], 'rows': rows,
                   'source_sha256': sha(__file__), 'geometry_cache_sha256': sha(cached_path)}, stream, indent=2)
    final_technical_qa.STAGE = output
    final_technical_qa.make_panels(output / 'panels')
    print('Technical panel views:', ', '.join(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.output.parent == STAGE and args.output.name.startswith('incremental_technical_A03_')
    generate(args.output)
