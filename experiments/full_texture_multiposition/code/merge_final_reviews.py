"""Combine completed technical reviews without opening detection results."""
import argparse
from pathlib import Path

from plan_final_production import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    parser.add_argument('proxy_frames', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('reviews', type=Path, nargs='+')
    args = parser.parse_args()
    queue_sha = sha(args.queue)
    proxy_sha = sha(args.proxy_frames)
    state_path = args.queue.parent / 'production_worker.json'
    state = read(state_path)
    if state['queue_sha256'] != queue_sha or state['status'] != 'finished_pending_final_visual_QA':
        parser.error('Production must finish before final review can be sealed')

    expected = {f"{row['view_id']}_{row['condition']}_PRN": row['image']['sha256']
                for row in read(args.proxy_frames)['frames']}
    for key, row in state['frames'].items():
        if row['status'] == 'missing_after_OOM_recovery':
            continue
        receipt = Path(row['receipt'])
        if sha(receipt) != row['receipt_sha256']:
            parser.error(f'Changed receipt for {key}')
        expected[key] = read(receipt)['sha256']

    observations = {}
    sources = {}
    for path in args.reviews:
        review = read(path)
        if (review['production_queue_sha256'] != queue_sha or review['final_attack_results_read'] != 0
                or review.get('proxy_frames_sha256', proxy_sha) != proxy_sha):
            parser.error(f'Unexpected review source {path}')
        for key, decision in review['observations'].items():
            if key in observations or expected.get(key) != decision['image_sha256']:
                parser.error(f'Duplicate review or image mismatch for {key}')
            if type(decision['passed']) is not bool or not (decision['passed'] or decision['technical_reason']):
                parser.error(f'Incomplete decision for {key}')
            observations[key] = decision
        sources[str(path.resolve())] = sha(path)
    missing = expected.keys() - observations.keys()
    if missing:
        parser.error(f'{len(missing)} observations still need review: {", ".join(sorted(missing))}')
    if args.output.exists():
        parser.error('Final review output already exists')
    write(args.output, {'actual_visual_QA_complete': True, 'final_attack_results_read': 0,
                        'production_queue_sha256': queue_sha, 'proxy_frames_sha256': proxy_sha,
                        'review_sources': sources, 'observations': observations})


if __name__ == '__main__':
    main()
