"""Render and evaluate one fixed checkpoint with the optimizer already exited."""

import argparse
from pathlib import Path

from freeze_inputs import STAGE, checked, load, sha
from objectives import rank_checkpoint
from optimization_capture_vulkan import capture_fixed
from run_aux_capture import save
from runtime_inputs import historical_development
from surface_metrics import evaluator


def finish(step):
    revision = STAGE / 'runtime_R01_4834'
    for filename, digest in load(revision / 'remaining_sources.json')['bindings'].items():
        checked(filename, digest)
    checkpoint = STAGE / f'run/checkpoint_{step:04d}'
    texture = load(checkpoint / 'texture_freeze.json')
    checked(texture['png'], texture['png_sha256'])
    inputs = load(STAGE / 'input_freeze.json')
    formal = evaluator()
    proxy, native = {}, {}
    for sid in inputs['development_ids']:
        request = {'role': 'development_checkpoints', 'sample_id': sid,
                   'condition': f'C{step:04d}', 'repeat': 1, 'step': step,
                   'png': texture['png'], 'png_sha256': texture['png_sha256']}
        row = capture_fixed(STAGE / f'development_checkpoints_{sid}_C{step:04d}', request, set())
        proxy[sid] = {**formal.measure(checkpoint / f'{sid}_PRN.png', sid),
                      'texture_sha256': texture['png_sha256']}
        native[sid] = {**row, **formal.measure(row['png'], sid)}
    rank, outcomes = rank_checkpoint(inputs['development_ids'], historical_development(inputs), proxy, native, step)
    assert not (checkpoint / 'development_result.json').exists()
    save(checkpoint / 'development_result.json',
         {**texture, 'rank': list(rank), 'development': outcomes, 'proxy': proxy, 'native': native})
    if step == 640:
        rows = {}
        for sid in inputs['optimization_ids']:
            request = {'role': 'anchor_refresh', 'sample_id': sid,
                       'condition': 'C0640', 'repeat': 1, 'step': 640,
                       'png': texture['png'], 'png_sha256': texture['png_sha256']}
            rows[sid] = capture_fixed(STAGE / f'anchor_refresh_{sid}_C0640', request, set())
        save(checkpoint / 'anchor_refresh.json',
             {'anchor_rows': rows, 'same_texture_sha256': texture['png_sha256']})
    else:
        candidates = [load(STAGE / f'run/checkpoint_{number:04d}/development_result.json')
                      for number in (320, 640, 960)]
        chosen = min(candidates, key=lambda item: item['rank'])
        choice = {key: chosen[key] for key in ('step', 'png', 'png_sha256', 'codec_entry', 'codec_entry_sha256')}
        choice.update(steps_completed=960, source_freeze_sha256=sha(STAGE / 'execution_source_freeze.json'),
                      method_frozen=True, checkpoint_ranks={str(item['step']): item['rank'] for item in candidates})
        assert not (STAGE / 'run/choice.json').exists()
        save(STAGE / 'run/choice.json', choice)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, choices=(640, 960), required=True)
    finish(parser.parse_args().step)
