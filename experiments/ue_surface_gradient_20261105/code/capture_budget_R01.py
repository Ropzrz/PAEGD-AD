"""Account for auxiliary and production work under one 300-output cap."""

from pathlib import Path

from freeze_inputs import STAGE, load
from run_aux_capture import save, utc


def charged_outputs(folder):
    candidates = [folder / 'outputs', folder / 'images']
    suffixes = {'.png', '.exr', '.jpg', '.jpeg', '.tif', '.tiff'}
    return sum(p.is_file() and p.suffix.lower() in suffixes for path in candidates
               for p in path.rglob('*'))


def reserve(folder, request, *, stage=STAGE):
    """Reserve while holding the production collection lock. Count failed starts."""
    frozen = load(stage / 'input_freeze.json')
    quotas = frozen['new_outputs_upper_bounds']
    ledger = stage / 'production_attempts.json'
    records = load(ledger) if ledger.exists() else []
    auxiliary = list(stage.glob('*/aux_attempt_reserved.json'))
    auxiliary_charge = sum(max(1, charged_outputs(p.parent)) for p in auxiliary)
    role = request['role']
    if role not in quotas or role == 'opt_uv_aux':
        raise ValueError(f'Unknown production role: {role}')
    key = tuple(request[k] for k in ('role', 'sample_id', 'condition', 'repeat'))
    same = [row for row in records if tuple(row['key']) == key]
    if len(same) == 2:
        approval_path = stage / 'runtime_R01_4834/approval.json'
        approval = load(approval_path)
        assert approval['approved'] is True
        assert key == ('development_checkpoints', '4834', 'C0320', 1)
        assert folder == stage / 'development_checkpoints_4834_C0320_recovery2'
        assert all(row['request'] == request and row['status'] == 'failed_Vulkan_OOM_without_output'
                   and charged_outputs(Path(row['folder'])) == 0 for row in same)
        assert request['png_sha256'] == approval['png_sha256']
    elif same:
        if len(same) != 1 or same[0]['request'] != request:
            raise ValueError('Duplicate recovery or changed capture identity')
        old = same[0]
        if old.get('status') != 'failed_Vulkan_OOM_without_output' or charged_outputs(Path(old['folder'])):
            raise ValueError('Only one recovery of a confirmed no-output Vulkan OOM is allowed')
    normals = {tuple(row['key']) for row in records}
    normals.add(key)
    counts = {k: sum(item[0] == k for item in normals) for k in quotas if k != 'opt_uv_aux'}
    if any(counts[k] > quotas[k] for k in counts):
        raise ValueError('Normal output role limit exceeded')
    reserved = sum(max(1, charged_outputs(Path(row['folder']))) for row in records)
    remaining = max(0, quotas['opt_uv_aux'] - len(auxiliary))
    remaining += sum(quotas[k] - counts[k] for k in counts)
    if auxiliary_charge + reserved + 1 + remaining > frozen['all_output_cap']:
        raise ValueError('Capture would consume remaining fixed-plan budget')
    records.append({'key': list(key), 'request': request, 'folder': str(folder),
                    'recovery': bool(same), 'utc': utc(), 'status': 'reserved'})
    save(ledger, records)
    return len(records) - 1


def finish(index, status, *, stage=STAGE):
    ledger = stage / 'production_attempts.json'
    records = load(ledger)
    row = records[index]
    if row['status'] != 'reserved':
        raise ValueError('Capture already settled')
    row.update(status=status, ended_utc=utc(), actual_outputs=charged_outputs(Path(row['folder'])))
    save(ledger, records)
