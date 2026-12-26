"""Bind final rendered and visually reviewed observations before detector access."""
import argparse
from pathlib import Path
import socket

from plan_final_production import read, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('holdout', type=Path)
    parser.add_argument('selection', type=Path)
    parser.add_argument('production_queue', type=Path)
    parser.add_argument('proxy_frames', type=Path)
    parser.add_argument('visual_review', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    holdout, selection, queue, proxy, review = map(
        read, (args.holdout, args.selection, args.production_queue, args.proxy_frames, args.visual_review))
    assert holdout['frozen_before_optimization'] and holdout['final_attack_results_read'] == 0
    assert selection['mode'] == 'final_texture_selection' and review['actual_visual_QA_complete']
    assert review['final_attack_results_read'] == 0
    assert queue['holdout_freeze_sha256'] == sha(args.holdout)
    assert queue['development_choice_sha256'] == sha(args.selection)
    queue_sha = sha(args.production_queue)
    assert review['production_queue_sha256'] == queue_sha
    assert review['proxy_frames_sha256'] == sha(args.proxy_frames)
    state_path = args.production_queue.parent / 'production_worker.json'
    state = read(state_path)
    assert state['status'] == 'finished_pending_final_visual_QA' and state['queue_sha256'] == queue_sha
    textures = queue['selected_textures']
    assert textures['F']['png_sha256'] == selection['F_png_sha256']
    assert all(sha(row['png']) == row['png_sha256'] for row in textures.values())
    ids = set(holdout['views'])
    expected_native = {f"{row['view_id']}_{row['condition']}_r{row['repeat']}" for row in queue['queue']}
    assert set(state['frames']) == expected_native
    views = {sid: {k: row[k] for k in ('position', 'mask', 'visual_and_numeric_QA_passed')}
             for sid, row in holdout['views'].items()}
    assert all(row['visual_and_numeric_QA_passed'] and sha(row['mask']['path']) == row['mask']['sha256']
               for row in views.values())
    candidates = {}
    missing = {}
    for row in proxy['frames']:
        sid, condition = row['view_id'], row['condition']
        key = f'{sid}_{condition}_PRN'
        assert key not in candidates and sid in ids and row['domain'] == 'PRN'
        assert row['texture_sha256'] == textures[condition]['png_sha256']
        candidates[key] = row
    assert set(candidates) == {f'{sid}_{condition}_PRN' for sid in ids for condition in ('BF', 'I', 'F')}
    for label, state_row in state['frames'].items():
        if state_row['status'] == 'missing_after_OOM_recovery':
            missing[label] = state_row['status']
            continue
        assert state_row['status'] == 'rendered_pending_visual_QA'
        path = Path(state_row['receipt'])
        assert sha(path) == state_row['receipt_sha256']
        receipt = read(path)
        assert receipt['queue_sha256'] == queue_sha and receipt['view_id'] in ids
        assert receipt['texture_sha256'] == textures[receipt['condition']]['png_sha256']
        assert receipt['plan_sha256'] == state_row['plan_sha256']
        candidates[label] = {**receipt, 'image': {'path': receipt['png'], 'sha256': receipt['sha256']},
                             'native_host': receipt.get('host', socket.gethostname()),
                             'native_receipt_sha256': state_row['receipt_sha256']}
    assert set(review['observations']) == set(candidates)
    frames, proxy_levels = [], {}
    for key, frame in candidates.items():
        decision = review['observations'][key]
        assert decision['image_sha256'] == frame['image']['sha256'] == sha(frame['image']['path'])
        if not decision['passed']:
            assert decision['technical_reason']
            missing[key] = decision['technical_reason']
            continue
        frames.append({k: frame[k] for k in ('view_id', 'condition', 'domain', 'texture_sha256',
                                             'image', 'resident_level')})
        if frame['domain'] != 'PRN':
            frames[-1].update(native_host=frame['native_host'],
                              native_receipt_sha256=frame['native_receipt_sha256'])
        if frame['domain'] == 'PRN':
            proxy_levels[frame['view_id'], frame['condition']] = frame['resident_level']
    residency = []
    for frame in frames:
        expected = proxy_levels.get((frame['view_id'], frame['condition']))
        if frame['domain'] != 'PRN' and expected is not None and frame['resident_level'] != expected:
            residency.append({k: frame[k] for k in ('view_id', 'condition', 'domain', 'resident_level')}
                             | {'PRN_resident_level': expected})
    weights = args.root.resolve() / 'yolov8x.pt'
    write(args.output, {'role': 'final_heldout_only', 'independent_QA_frozen_before_attack_access': True,
                        'selection_frozen': True, 'selection_receipt': {
                            'path': str(args.selection.resolve()), 'sha256': sha(args.selection)},
                        'textures': {key: {'path': row['png'], 'sha256': row['png_sha256']}
                                     for key, row in textures.items()},
                        'detector': {'path': str(weights), 'sha256': sha(weights)}, 'views': views,
                        'frames': frames, 'missing_observations': missing, 'mip_differences': residency,
                        'source_hashes': {str(p.resolve()): sha(p) for p in
                                          (args.holdout, args.selection, args.production_queue, args.proxy_frames,
                                           args.visual_review, state_path, Path(__file__))}})


if __name__ == '__main__':
    main()
