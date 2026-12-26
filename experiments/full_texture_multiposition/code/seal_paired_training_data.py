"""Seal only reviewed native training pairs, their geometry, and actual coded mips."""
import argparse
import hashlib
import json
from pathlib import Path

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def checked(p, digest):
    assert sha(p) == digest, str(p)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('queue', type=Path)
    parser.add_argument('codec_manifest', type=Path)
    parser.add_argument('visual_reviews', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root, queue_path = args.root.resolve(), args.queue.resolve()
    stage = root / 'experiments/full_texture_multiposition'
    technical = stage / 'moved_training_gap_sightlines/training_technical_review_complete.json'
    holdout = stage / 'next_holdout_gray_QA/holdout_reserve24_frozen.json'
    review, q, codec, visual, held = map(read, (technical, queue_path, args.codec_manifest, args.visual_reviews, holdout))
    assert review['technical_QA_complete'] and q['training_technical_sha256'] == sha(technical)
    assert q['holdout_sha256'] == sha(holdout) and codec['queue_sha256'] == sha(queue_path)
    assert codec['status'] == 'complete' and visual['queue_sha256'] == sha(queue_path)
    assert visual['actual_visual_QA_complete'] and visual['detector_results_read'] == 0
    assert len(q['queue']) == q['planned_native_frames'] == 35 and len(visual['frames']) == 35
    assert set(q['views']) == set(review['admitted'])
    assert not ({sid[-4:] for sid in q['views']} & {str(x['source_camera_id']).zfill(4) for x in held['views'].values()})
    rows = []
    for item in q['queue']:
        sid, variant = item['view_id'], item['condition']
        plan_path = Path(item['plan'])
        checked(plan_path, item['plan_sha256'])
        plan = read(plan_path)
        job, = plan['jobs']
        assert job['sample_id'] == sid and job['variant'] == variant and plan['stage_request']['role'] == 'train_new'
        receipt_path = plan_path.parent / 'production_receipt.json'
        receipt = read(receipt_path)
        assert receipt['queue_sha256'] == sha(queue_path) and receipt['plan_sha256'] == item['plan_sha256']
        assert receipt['view_id'] == sid and receipt['condition'] == variant
        checked(receipt['png'], receipt['sha256'])
        decision = visual['frames'][job['label']]
        assert decision['passed'] and decision['reviewed_full_frame_and_vehicle']
        assert decision['png_sha256'] == receipt['sha256'] and decision['receipt_sha256'] == sha(receipt_path)
        assert receipt['texture_sha256'] == job['texture_replay']['png_sha256']
        checked(job['texture_replay']['png'], receipt['texture_sha256'])
        context_path = Path(review['admitted'][sid]['context'])
        checked(context_path, review['admitted'][sid]['context_sha256'])
        context = read(context_path)
        assert context['role'] == 'train_new' and context['numeric_QA_passed']
        assert receipt['camera_location_cm'] == context['camera_location_cm']
        checked(context['geometry'], context['geometry_sha256'])
        for data in context['inputs'].values():
            checked(data['path'], data['sha256'])
        enc = codec['textures'][variant]
        checked(enc['entry'], enc['entry_sha256'])
        chain = read(enc['entry'])
        assert chain['png_sha256'] == receipt['texture_sha256']
        checked(chain['response'], chain['response_sha256'])
        level = receipt['resident_level']
        assert 0 <= level < len(chain['mips']) == 10
        checked(chain['mips'][level]['file'], chain['mips'][level]['sha256'])
        rows.append({'view_id': sid, 'condition': variant, 'context': str(context_path),
                     'context_sha256': sha(context_path), 'native_png': receipt['png'],
                     'native_png_sha256': receipt['sha256'], 'receipt': str(receipt_path),
                     'receipt_sha256': sha(receipt_path), 'resident_level': level,
                     'codec_entry': enc['entry'], 'codec_entry_sha256': enc['entry_sha256']})
    assert len({(r['view_id'], r['condition']) for r in rows}) == 35
    with args.output.open('x', encoding='utf-8') as f:
        json.dump({'status': 'training_pairs_verified', 'rows': rows,
                   'queue_sha256': sha(queue_path), 'visual_sha256': sha(args.visual_reviews),
                   'codec_manifest_sha256': sha(args.codec_manifest), 'holdout_sha256': sha(holdout)}, f, indent=2)

if __name__ == '__main__':
    main()
