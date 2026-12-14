"""Character-cluster paired bootstrap for the local RepairNet evaluation."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
folder = ROOT / "runs/stroke_repair/eval_local_csv"
metrics = ("endpoints", "branches", "fragments", "spur_proxy", "short_gap_pairs", "missing_skeleton_1px",
           "extra_ink_ratio", "ink_mass", "width_p50")
rng = np.random.default_rng(20261214)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {(row["method"], row["seed"], int(row["index"])): row for row in rows}


v1, v2 = read(folder / "V1.csv"), read(folder / "V2.csv")
characters = sorted({index for _, _, index in v1})
assert len(characters) == 200


def cluster_delta(rows, metric):
    by_char = []
    for index in characters:
        values = [float(rows[("candidate", seed, index)][metric]) -
                  float(rows[("parent", seed, index)][metric]) for seed in ("11", "29")]
        by_char.append(np.mean(values))
    return np.asarray(by_char)


def report(name, values):
    boot = np.asarray([values[rng.integers(0, len(values), len(values))].mean() for _ in range(5000)])
    low, high = np.percentile(boot, (2.5, 97.5))
    return f"{name:24s} {values.mean():+.5f}  CI [{low:+.5f}, {high:+.5f}]  better {np.mean(values < 0):.1%}"


for arm, rows in (("V1 vs parent", v1), ("V2 vs parent", v2)):
    print("==", arm, "paired character n=200")
    for metric in metrics:
        print(report(metric, cluster_delta(rows, metric)))

print("== V2 minus V1 candidate")
for metric in metrics:
    delta = np.asarray([np.mean([float(v2[("candidate", seed, index)][metric]) -
                                 float(v1[("candidate", seed, index)][metric]) for seed in ("11", "29")])
                        for index in characters])
    print(report(metric, delta))
