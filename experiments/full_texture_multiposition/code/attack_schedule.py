"""Freeze the same 4,000 two-view updates for both attack routes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random


STEPS = 4000


def plan(rows, hard_scores, seed):
    """Prefer sparse geometry cells, rare visible UVs and strong I detections."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    histograms = {}
    for sid, row in sorted(rows.items()):
        role = row['role']
        if role not in ('train', 'train_new'):
            raise ValueError(f'Non-training role for {sid}: {role}')
        groups[role].append(sid)
        bins = row['editable_uv_histogram_8x8']
        score = hard_scores[sid]
        if len(bins) != 64 or any(value < 0 for value in bins) or not sum(bins):
            raise ValueError(f'Invalid editable UV coverage: {sid}')
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f'Invalid I detector confidence: {sid}')
        histograms[sid] = [n / sum(bins) for n in bins]
    if set(groups) != {'train', 'train_new'} or len(groups['train']) < 2:
        raise ValueError('Original and moved training coverage are required')

    def cell(sid):
        return rows[sid]['azimuth_bin'], rows[sid]['distance_bin']

    weights = {}
    for ids in groups.values():
        counts = Counter(map(cell, ids))
        mean_uv = [sum(histograms[sid][i] for sid in ids) / len(ids) for i in range(64)]
        for sid in ids:
            rarity = sum(p / math.sqrt(max(q, 1 / 64)) for p, q in zip(histograms[sid], mean_uv))
            weights[sid] = math.sqrt(rarity) * (1 + hard_scores[sid]) / math.sqrt(counts[cell(sid)])

    exposure = Counter()
    permutation = {}
    for role, ids in sorted(groups.items()):
        permutation[role] = rng.sample(ids, len(ids))

    def sample(role, other=None):
        unused = permutation[role]
        for index, sid in enumerate(unused):
            if sid != other:
                unused.pop(index)
                exposure[sid] += 1
                return sid
        ids = [sid for sid in groups[role] if sid != other]
        weight = [weights[sid] / math.sqrt(1 + exposure[sid])
                  * (0.65 if other is not None and cell(sid) == cell(other) else 1.0)
                  for sid in ids]
        sid, = rng.choices(ids, weights=weight)
        exposure[sid] += 1
        return sid

    schedule = []
    for step in range(1, STEPS + 1):
        a = sample('train')
        b = sample('train_new' if step % 4 == 0 else 'train', other=a)
        schedule.append({'step': step, 'views': [a, b]})
    if set(exposure) != set(rows):
        raise ValueError('Some admitted views received no exposure')
    return schedule, dict(exposure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', type=Path, help='Frozen eligible rows and strongest I scores')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    payload = args.inputs.read_bytes()
    data = json.loads(payload)
    seed = 20261111
    schedule, exposure = plan(data['rows'], data['initial_max_confidence'], seed)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump({'input_sha256': hashlib.sha256(payload).hexdigest(), 'seed': seed,
                   'schedule': schedule, 'exposures': exposure}, output, indent=2)


if __name__ == '__main__':
    main()
