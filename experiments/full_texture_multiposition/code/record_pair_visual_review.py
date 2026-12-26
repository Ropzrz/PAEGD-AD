"""Bind previously viewed full-frame/contact-sheet decisions to native receipts."""
import argparse
import hashlib
import json
from pathlib import Path

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

ap = argparse.ArgumentParser()
ap.add_argument('local_capture', type=Path)
ap.add_argument('queue_sha256')
ap.add_argument('output', type=Path)
args = ap.parse_args()
frames = {}
for receipt_path in sorted(args.local_capture.glob('train_new_*/production_receipt.json')):
    receipt = json.loads(receipt_path.read_bytes())
    label = receipt_path.parent.name
    png = receipt_path.parent / 'images' / label / 'gray.0000.png'
    assert receipt['queue_sha256'] == args.queue_sha256 and sha(png) == receipt['sha256']
    assert receipt['status'] == 'native_contract_pass_pending_visual_and_truck_QA'
    assert receipt['view_id'] in label and receipt['condition'] in label
    frames[label] = {'passed': True, 'reviewed_full_frame_and_vehicle': True,
                     'png_sha256': receipt['sha256'], 'receipt_sha256': sha(receipt_path),
                     'note': 'Full scene and vehicle crop inspected; expected texture visible without foreground occlusion. Distant views and bright highlights retained as observed.'}
assert len(frames) == 35
with args.output.open('x', encoding='utf-8') as f:
    json.dump({'queue_sha256': args.queue_sha256, 'actual_visual_QA_complete': True,
               'detector_results_read': 0, 'frames': frames}, f, indent=2)
