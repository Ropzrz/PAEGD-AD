"""Recompute published MVSC metrics from saved detections, without inference."""

import csv
import gzip
import json
from itertools import product
from pathlib import Path

from evaluate_pairs import detection_metrics, present


RESULTS = Path(__file__).resolve().parents[1] / "results" / "mvsc"
LABELS = {"BF": "Original", "prior": "Previous", "new": "MVSC"}
RENDERS = tuple(product(("UE", "PRN"), (1, 2)))


def key(row):
    return row["view_id"], row["condition"], row["domain"], row["repeat"]


def load_records():
    with gzip.open(RESULTS / "observations.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    views = data["frozen_views"]
    rows = {key(row): row for row in data["rows"]}
    expected = set(product(views, LABELS, ("UE", "PRN"), (1, 2)))
    if len(views) != 25 or len(data["rows"]) != 300 or rows.keys() != expected:
        raise ValueError("Incomplete or duplicate MVSC observations")
    if data["confidence_contract"] != dict(formal_conf=0.25, low_conf=0.001, nms_iou=0.45):
        raise ValueError("Unexpected detection thresholds")
    with (RESULTS / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
        scores = list(csv.DictReader(f))
    checked = set()
    for score in scores:
        ref = score["view"], score["condition"], score["domain"], int(score["repeat"])
        for field in ("vehicle", "region"):
            if present(rows[ref], field) != int(score["official_" + field]):
                raise ValueError(f"CSV mismatch: {ref}, {field}")
        checked.add(ref)
    if checked != expected or len(scores) != len(rows):
        raise ValueError("Missing or duplicate CSV observations")
    return views, rows


def summarize(name, views, rows):
    print(f"\n{name}: {len(views)} views")
    for domain, repeats in (("UE", (1, 2)), ("PRN", (1,)), ("PRN", (2,))):
        for condition, label in LABELS.items():
            frames = [rows[v, condition, domain, r] for v in views for r in repeats]
            m = detection_metrics(frames, target_only=True)
            print(f"{domain}{repeats} {label:8} AP50={m['AP50']:.4f} "
                  f"ADR={m['ADR']:.2%} ({m['ADR_hits']}/{m['images']})")
    for field in ("vehicle", "region"):
        eligible = [v for v in views if all(
            present(rows[v, "BF", d, r], field) for d, r in RENDERS)]
        for c in ("prior", "new"):
            count = sum(all(not present(rows[v, c, d, r], field)
                            for d, r in RENDERS) for v in eligible)
            print(f"{field} cleared in all four frames: {LABELS[c]} {count}/{len(eligible)}")


if __name__ == "__main__":
    positions, records = load_records()
    summarize("All", list(positions), records)
    for location in sorted(set(positions.values())):
        summarize(location, [v for v, loc in positions.items() if loc == location], records)
