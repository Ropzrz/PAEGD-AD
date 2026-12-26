"""Attach an explicit visual review decision to a verified production receipt."""
import argparse
from pathlib import Path

from plan_final_production import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    parser.add_argument('frame')
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--image-sha256', required=True, help='Full image hash from the reviewed panel source')
    decision = parser.add_mutually_exclusive_group(required=True)
    decision.add_argument('--pass-note')
    decision.add_argument('--technical-failure')
    args = parser.parse_args()
    row, = [row for row in read(args.queue)['queue'] if Path(row['plan']).parent.name == args.frame]
    plan = Path(row['plan'])
    receipt_path = plan.parent / 'production_receipt.json'
    receipt = read(receipt_path)
    queue_hash = sha(args.queue)
    if (receipt['queue_sha256'] != queue_hash or receipt['plan_sha256'] != row['plan_sha256']
            or sha(plan) != row['plan_sha256']):
        parser.error('Receipt does not bind the frozen queue and plan')
    if (receipt['view_id'], receipt['condition'], receipt['domain']) != (
            row['view_id'], row['condition'], f"UE{row['repeat']}"):
        parser.error('Receipt identity does not match the requested frame')
    if args.image_sha256 != receipt['sha256'] or sha(receipt['png']) != receipt['sha256']:
        parser.error('Reviewed image does not match the production receipt')
    write(args.output, {
        'actual_visual_QA_complete': False, 'final_attack_results_read': 0,
        'production_queue_sha256': queue_hash, 'receipt_sha256': sha(receipt_path),
        'panel_sha256': sha(args.panel),
        'observations': {args.frame: {
            'image_sha256': receipt['sha256'], 'passed': args.technical_failure is None,
            'technical_reason': args.technical_failure, 'review_note': args.pass_note,
        }},
    })


if __name__ == '__main__':
    main()
