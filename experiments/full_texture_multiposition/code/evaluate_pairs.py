"""Aggregate one frozen BF/I/F evaluation, including threshold-separated AP and ADR."""
import argparse
import hashlib
import json
import math
from pathlib import Path


LOW_CONF = .001
ADR_CONF = .25
NMS_IOU = .45
MATCH_IOU = .5
VEHICLES = {'car', 'bus', 'truck'}
DOMAINS = ('PRN', 'UE1', 'UE2')
CONDITIONS = ('BF', 'I', 'F')


def overlaps(prediction, target):
    x1, y1, x2, y2 = map(float, prediction)
    a1, b1, a2, b2 = map(float, target)
    if not all(map(math.isfinite, (x1, y1, x2, y2, a1, b1, a2, b2))):
        raise ValueError('Nonfinite box coordinates')
    area = (x2 - x1) * (y2 - y1)
    truth = (a2 - a1) * (b2 - b1)
    if x2 <= x1 or y2 <= y1 or a2 <= a1 or b2 <= b1:
        raise ValueError('Degenerate prediction or target box')
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    return intersection / (area + truth - intersection), intersection / area


def present(row, endpoint):
    for det in row['official_detections']:
        iou, iop = overlaps(det['xyxy'], row['target_box'])
        if endpoint == 'vehicle' and det['class_name'] in VEHICLES and iou >= MATCH_IOU:
            return True
        if endpoint == 'region' and iop > .6:
            return True
    return False


def detection_metrics(rows, *, target_only):
    """One annotated vehicle per frame, with tied confidences handled as a group."""
    ranked = []
    for image, row in enumerate(rows):
        for det in row['low_conf_detections']:
            if det['class_name'] not in VEHICLES:
                continue
            iou, iop = overlaps(det['xyxy'], row['target_box'])
            confidence = float(det['confidence'])
            if not LOW_CONF - 1e-7 <= confidence <= 1:
                raise ValueError('Invalid low-confidence detection')
            if target_only and iou < MATCH_IOU and iop <= .6:
                continue
            ranked.append((confidence, image, iou >= MATCH_IOU))
    ranked.sort(reverse=True)
    seen, points = set(), []
    for index, (confidence, image, matched) in enumerate(ranked):
        if matched:
            seen.add(image)
        if index == len(ranked) - 1 or ranked[index + 1][0] != confidence:
            points.append((len(seen) / len(rows), len(seen) / (index + 1)))
    max_precision = 0.
    ap = 0.
    for index in range(len(points) - 1, -1, -1):
        recall, precision = points[index]
        max_precision = max(max_precision, precision)
        previous = points[index - 1][0] if index else 0.
        ap += (recall - previous) * max_precision
    hits = sum(present(row, 'vehicle') for row in rows)
    return {'AP50': ap, 'ADR': hits / len(rows), 'ADR_hits': hits, 'images': len(rows)}


def cohort(views, rows):
    endpoints = {}
    for endpoint in ('vehicle', 'region'):
        def detected(sid, condition, domain):
            return present(rows[sid, condition, domain], endpoint)

        def common(start):
            return [sid for sid in views if all(detected(sid, start, d) for d in DOMAINS)]

        def cleared(sid, texture):
            return all(not detected(sid, texture, d) for d in DOMAINS)

        bf, init = common('BF'), common('I')
        ic = {sid for sid in bf if cleared(sid, 'I')}
        fc = {sid for sid in bf if cleared(sid, 'F')}
        gains, losses = sorted(fc - ic), sorted(ic - fc)
        endpoints[endpoint] = {
            'BF_dual_denominator': bf, 'BF_to_F_dual_success': sorted(fc),
            'BF_to_F_dual_rate': len(fc) / len(bf) if bf else None,
            'I_dual_denominator': init, 'I_to_F_dual_success': [sid for sid in init if cleared(sid, 'F')],
            'added_vs_I_on_BF_cohort': gains, 'lost_vs_I_on_BF_cohort': losses,
            'retained_vs_I_on_BF_cohort': sorted(ic & fc), 'net_vs_I': len(gains) - len(losses),
        }
        for name, domains in (('PRN', ('PRN',)), ('UE_confirmed', ('UE1', 'UE2'))):
            for start in ('BF', 'I'):
                denominator = [sid for sid in views if all(detected(sid, start, d) for d in domains)]
                successes = [sid for sid in denominator if all(not detected(sid, 'F', d) for d in domains)]
                endpoints[endpoint][f'{name}_{start}_to_F'] = {'denominator': denominator,
                                                              'successes': successes}
    metrics = {}
    for texture in CONDITIONS:
        metrics[texture] = {}
        for domain in (*DOMAINS, 'UE_pooled'):
            domains = ('UE1', 'UE2') if domain == 'UE_pooled' else (domain,)
            images = [rows[sid, texture, d] for sid in views for d in domains]
            metrics[texture][domain] = detection_metrics(images, target_only=True)
            metrics[texture][domain]['AP50_all_vehicle_boxes_sensitivity'] = detection_metrics(
                images, target_only=False)['AP50']
    return {'views': len(views), 'endpoints': endpoints, 'metrics': metrics}


def evaluate(data):
    assert data['confidence_contract'] == {'formal_conf': ADR_CONF, 'low_conf': LOW_CONF, 'nms_iou': NMS_IOU}
    views = data['frozen_views']
    groups = sorted(set(views.values()))
    assert len(groups) >= 2 and views
    rows = {}
    for row in data['rows']:
        key = row['view_id'], row['condition'], row['domain']
        assert key not in rows and key[0] in views and key[1] in CONDITIONS and key[2] in DOMAINS
        assert all(ADR_CONF - 1e-7 <= det['confidence'] <= 1 for det in row['official_detections'])
        overlaps(row['target_box'], row['target_box'])
        rows[key] = row
    complete = [sid for sid in views if all((sid, texture, domain) in rows
                                           for texture in CONDITIONS for domain in DOMAINS)]
    for sid in complete:
        target, = {tuple(rows[sid, texture, domain]['target_box'])
                   for texture in CONDITIONS for domain in DOMAINS}
        assert len(target) == 4
    combined = cohort(complete, rows) if complete else None
    missing = sorted(set(views) - set(complete))
    gates = {}
    if combined:
        for endpoint, threshold in (('vehicle', .8), ('region', .5)):
            rate = combined['endpoints'][endpoint]['BF_to_F_dual_rate']
            gates[endpoint] = rate is not None and rate >= threshold
        for metric in ('AP50', 'ADR'):
            gates['UE_F_' + metric] = combined['metrics']['F']['UE_pooled'][metric] <= .15
    positions = {}
    for group in groups:
        admitted = [sid for sid in complete if views[sid] == group]
        positions[group] = {'frozen_views': sum(position == group for position in views.values()),
                            'complete': cohort(admitted, rows) if admitted else None}
    return {'combined': combined, 'per_position': positions, 'incomplete_view_ids': missing,
            'gate_checks': gates, 'engineering_accepted': bool(
                gates and not missing and len(complete) >= 24 and all(gates.values())),
            'metrics_contract': {**data['confidence_contract'], 'vehicle_iou': MATCH_IOU,
                                 'region_iop_strict': .6, 'vehicle_classes': sorted(VEHICLES),
                                 'AP50': 'precision envelope, grouped ties, one GT vehicle per image',
                                 'AP_scope': 'target-area vehicles; all-boxes sensitivity also reported',
                                 'ADR': 'any formal vehicle match per image', 'UE_gate': 'pooled UE1 and UE2'}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = args.input.read_bytes()
    result = evaluate(json.loads(source))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump({**result, 'input_sha256': hashlib.sha256(source).hexdigest()}, stream, indent=2)


if __name__ == '__main__':
    main()
