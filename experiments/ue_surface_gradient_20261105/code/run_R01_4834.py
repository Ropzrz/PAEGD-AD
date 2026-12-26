"""Perform the one explicitly approved same-input recovery in isolation."""

import os
import traceback

from freeze_inputs import STAGE, checked, load
from optimization_capture_R01 import capture
from run_aux_capture import save, utc


revision = STAGE / 'runtime_R01_4834'


def status(name, **fields):
    save(revision / 'status.json', {'status': name, 'pid': os.getpid(), 'utc': utc(), **fields})


if __name__ == '__main__':
    try:
        for filename, digest in load(revision / 'sources.json')['bindings'].items():
            checked(filename, digest)
        approval = load(revision / 'approval.json')
        assert approval['approved']
        state = load(STAGE / 'run/status.json')
        assert state['updates'] == 320 and state['status'] == 'stopped_preserve_fixed_run_evidence'
        request = load(STAGE / 'development_checkpoints_4834_C0320/production_receipt.json')['request'] if (
            STAGE / 'development_checkpoints_4834_C0320/production_receipt.json').exists() else load(
                STAGE / 'development_checkpoints_4834_C0320/plan.json')['stage_request']
        assert request['png_sha256'] == approval['png_sha256']
        status('waiting_for_isolated_4834_recovery')
        result = capture(STAGE / 'development_checkpoints_4834_C0320_recovery2', request, set())
        status('recovery_captured_pending_actual_review_and_checkpoint_resume', receipt=result)
    except BaseException:
        status('stopped_no_further_4834_recovery', error=traceback.format_exc())
        raise
