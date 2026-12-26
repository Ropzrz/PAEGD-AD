"""Complete the admitted C0320 checkpoint and refresh its fixed sixteen anchors."""

import os
from pathlib import Path
import time
import traceback

from freeze_inputs import STAGE, checked, load, sha
from optimization_capture_vulkan import capture_fixed
from run_aux_capture import save, utc
from runtime_inputs import historical_development
from objectives import rank_checkpoint
from surface_metrics import evaluator


REVISION = STAGE / 'runtime_R01_4834'


def update(status, **fields):
    save(REVISION / 'checkpoint_completion_status.json',
         {'status': status, 'pid': os.getpid(), 'utc': utc(), **fields})


def complete():
    for filename, digest in load(REVISION / 'checkpoint_completion_sources.json')['bindings'].items():
        checked(filename, digest)
    assert load(REVISION / 'approval.json')['approved']
    checkpoint = STAGE / 'run/checkpoint_0320'
    texture = load(checkpoint / 'texture_freeze.json')
    checked(texture['png'], texture['png_sha256'])
    waiting = STAGE / 'development_checkpoints_0618_C0320/production_receipt.json'
    update('waiting_for_existing_0618')
    while not waiting.is_file():
        process = Path('/proc/1666985')
        if not process.exists() or b'0618_request.json' not in (process / 'cmdline').read_bytes():
            raise RuntimeError('Existing 0618 worker ended without its expected receipt')
        time.sleep(10)
    frozen = load(STAGE / 'input_freeze.json')
    formal = evaluator()
    proxy, native = {}, {}
    update('evaluating_complete_C0320')
    for sid in frozen['development_ids']:
        candidates = [row for row in load(STAGE / 'production_attempts.json')
                      if row['key'] == ['development_checkpoints', sid, 'C0320', 1]
                      and row['status'] == 'contract_valid_pending_visual_QA']
        row, = candidates
        receipt = load(Path(row['folder']) / 'production_receipt.json')
        checked(receipt['png'], receipt['png_sha256'])
        assert receipt['texture_sha256'] == texture['png_sha256']
        proxy[sid] = {**formal.measure(checkpoint / f'{sid}_PRN.png', sid),
                      'texture_sha256': texture['png_sha256']}
        native[sid] = {**receipt, **formal.measure(receipt['png'], sid)}
    rank, outcomes = rank_checkpoint(frozen['development_ids'], historical_development(frozen),
                                     proxy, native, 320)
    result = checkpoint / 'development_result.json'
    assert not result.exists()
    save(result, {**texture, 'rank': list(rank), 'development': outcomes, 'proxy': proxy, 'native': native})
    anchors = {}
    for sid in frozen['optimization_ids']:
        update('refreshing_C0320_anchor', sample_id=sid)
        request = {'role': 'anchor_refresh', 'sample_id': sid, 'condition': 'C0320',
                   'repeat': 1, 'step': 320, 'png': texture['png'], 'png_sha256': texture['png_sha256']}
        anchors[sid] = capture_fixed(STAGE / f'anchor_refresh_{sid}_C0320', request, set())
    save(checkpoint / 'anchor_refresh.json',
         {'anchor_rows': anchors, 'same_texture_sha256': texture['png_sha256']})
    update('C0320_complete_ready_for_preserved_Adam_resume')


if __name__ == '__main__':
    try:
        complete()
    except BaseException:
        update('stopped_preserve_C0320_completion', error=traceback.format_exc())
        raise
