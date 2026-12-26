"""Bind reviewed training RGB renders to the I scoring or B continuation input."""
import argparse
from pathlib import Path

from plan_final_production import read, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('queue', type=Path)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('visual_review', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--initial-anchors', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    queue = read(args.queue)
    step = queue['step']
    assert queue['kind'] == 'training_anchors' and queue['inputs_sha256'] == sha(args.inputs)
    review = read(args.visual_review)
    assert review['actual_visual_QA_complete'] and review['queue_sha256'] == sha(args.queue)
    views = {row['view_id']: row for row in queue['queue']}
    assert set(review['views']) == set(views)
    texture, = queue['selected_textures'].values()
    sources = {}
    for sid, row in views.items():
        decision = review['views'][sid]
        assert decision['passed']
        receipt_path = Path(row['plan']).parent / 'production_receipt.json'
        assert sha(receipt_path) == decision['receipt_sha256']
        receipt = read(receipt_path)
        assert receipt['plan_sha256'] == row['plan_sha256'] and receipt['queue_sha256'] == sha(args.queue)
        assert receipt['view_id'] == sid and receipt['texture_sha256'] == texture['png_sha256']
        assert receipt['domain'] == 'UE' and sha(receipt['png']) == receipt['sha256']
        sources[sid] = {'png': receipt['png'], 'png_sha256': receipt['sha256'],
                        'texture_sha256': receipt['texture_sha256'], 'resident_level': receipt['resident_level'],
                        'camera_location_cm': receipt['camera_location_cm'], 'receipt_sha256': sha(receipt_path)}
    inputs = read(args.inputs)
    provenance = {'visual_review_sha256': sha(args.visual_review), 'queue_sha256': sha(args.queue)}
    if step == 0:
        assert args.initial_anchors is None and args.checkpoint is None
        assert set(sources) == set(inputs['admitted'])
        output = {**inputs, **provenance,
                  'admitted': {sid: {**row, 'anchor_source': sources[sid]}
                               for sid, row in inputs['admitted'].items()}}
    else:
        assert sha(args.checkpoint) == queue['checkpoint_sha256']
        checkpoint = read(args.checkpoint)
        assert checkpoint['route'] == 'B' and checkpoint['step'] == step
        assert checkpoint['execution_sha256'] == sha(args.inputs)
        assert checkpoint['png_sha256'] == texture['png_sha256']
        assert sha(checkpoint['codec_entry']) == checkpoint['codec_entry_sha256']
        previous = read(args.initial_anchors)
        assert previous['step'] == 0 and previous['execution_sha256'] == sha(args.inputs)
        assert set(previous['surfaces']) == set(sources) == set(inputs['anchor_ids'])
        for sid, surface in previous['surfaces'].items():
            assert sha(surface['path']) == surface['sha256']
        output = {'execution_sha256': sha(args.inputs), 'step': step, 'technical_QA_passed': True,
                  'sources': sources, 'surfaces': previous['surfaces'],
                  'codec_entry': checkpoint['codec_entry'], 'codec_entry_sha256': checkpoint['codec_entry_sha256'],
                  'initial_anchors_sha256': sha(args.initial_anchors), **provenance}
    write(args.output, output)


if __name__ == '__main__':
    main()
