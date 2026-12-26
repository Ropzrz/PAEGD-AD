"""Recompute the published T02 summary from the 144 archived observations."""

import csv
from pathlib import Path
from statistics import mean


TABLE = (Path(__file__).resolve().parents[1] / "independent_T02" / "attempt_01"
         / "final_evaluation" / "per_observation.tsv")
CONDITIONS = ("BF", "I", "F")
UE = ("UE1", "UE2")
DOMAINS = ("PRN", *UE)


def read_table(path):
    records = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["view"], row["condition"], row["domain"]
            if key in records:
                raise ValueError(f"Duplicate observation: {key}")
            records[key] = row
    views = sorted({key[0] for key in records})
    expected = {(v, c, d) for v in views for c in CONDITIONS for d in DOMAINS}
    if len(views) != 16 or records.keys() != expected:
        raise ValueError("Expected 16 views x 3 textures x 3 observations")
    for c in CONDITIONS:
        if len({row["texture_sha256"] for (v, t, d), row in records.items() if t == c}) != 1:
            raise ValueError(f"Texture changes between views for {c}")
    return views, records


def main():
    views, records = read_table(TABLE)
    print(f"{len(views)} views, {len(records)} observations")
    print("UE mean of max_vehicle_candidate (both rounds per view)")
    scores = {
        c: [mean(float(records[v, c, d]["max_vehicle_candidate"]) for d in UE)
            for v in views] for c in CONDITIONS
    }
    for c, values in scores.items():
        print(f"  {c}: {mean(values):.4f}")
    for start in ("BF", "I"):
        drop = 1 - mean(scores["F"]) / mean(scores[start])
        lower = sum(f < b for f, b in zip(scores["F"], scores[start]))
        print(f"  {start} -> F: {drop:.1%} lower mean, {lower}/{len(views)} views lower")

    # Use the recorded post-matching outcomes, not the raw candidate score.
    for field in ("vehicle_match_confidence", "region_count"):
        def detected(v, c, d):
            return float(records[v, c, d][field]) > 0

        same = sum(detected(v, c, "UE1") == detected(v, c, "UE2")
                   for v in views for c in CONDITIONS)
        print(f"{field}: UE repeat agreement {same}/{len(views) * len(CONDITIONS)}")
        for name, domains in (("UE", UE), ("PRN + UE", DOMAINS)):
            eligible = [v for v in views if all(detected(v, "BF", d) for d in domains)]
            cleared = {
                c: {v for v in eligible if all(not detected(v, c, d) for d in domains)}
                for c in ("I", "F")
            }
            print(f"  {name}, BF eligible: I {len(cleared['I'])}/{len(eligible)}, "
                  f"F {len(cleared['F'])}/{len(eligible)}")
            print("    gained:", sorted(cleared["F"] - cleared["I"]),
                  "lost:", sorted(cleared["I"] - cleared["F"]))


if __name__ == "__main__":
    main()
