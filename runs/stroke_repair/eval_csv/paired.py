"""Paired per-sample comparison of repair arms against the shared parent."""
import csv
from pathlib import Path

import numpy as np

here = Path(__file__).parent
rng = np.random.default_rng(0)
metrics = ("endpoints", "branches", "fragments", "spur_proxy", "short_gap_pairs", "ink_mass", "width_p50",
           "missing_skeleton_1px", "extra_ink_ratio", "adhesion_bridge_ratio")
arms = ("R0", "R1", "R2", "repair_parent")


def load(arm):
    rows = {}
    for r in csv.DictReader((here / f"{arm}.csv").open(encoding="utf-8-sig")):
        rows[(r["method"], r["seed"], r["index"])] = r
    return rows


def ci(values):
    boots = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(2000)])
    return np.percentile(boots, [2.5, 97.5])


data = {arm: load(arm) for arm in arms}
keys = sorted({(seed, index) for _, seed, index in data["R0"]})
for arm, rows in data.items():
    print(f"== {arm} vs parent (paired n={len(keys)})")
    for metric in metrics:
        delta = np.array([float(rows[("candidate", *k)][metric]) - float(rows[("parent", *k)][metric]) for k in keys])
        lo, hi = ci(delta)
        print(f"{metric:22s} mean {delta.mean():+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]  better {np.mean(delta < 0):.1%}")
print("== paired arm differences (candidate values)")
for arm, other in (("R1", "R0"), ("R2", "R1"), ("R2", "R0")):
    print(f"-- {arm} minus {other}")
    for metric in metrics:
        delta = np.array([float(data[arm][("candidate", *k)][metric]) - float(data[other][("candidate", *k)][metric]) for k in keys])
        lo, hi = ci(delta)
        print(f"{metric:22s} mean {delta.mean():+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]  better {np.mean(delta < 0):.1%}")
