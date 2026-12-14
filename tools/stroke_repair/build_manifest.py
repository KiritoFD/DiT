#!/usr/bin/env python3
"""Build an automatic high-confidence clean7 stroke-repair manifest."""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, distance_transform_edt, label
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = "assets/clean7/train.csv"
DEFAULT_OUTPUT = "runs/stroke_repair"


def resolve_path(row):
    path = Path(row["image_path"])
    if path.is_absolute():
        return path
    path = ROOT / path
    if path.exists():
        return path
    image_id = int(row["img_id"])
    return ROOT / "assets/clean7/images" / f"{image_id // 1000:03d}" / f"{image_id}.png"


def measure(task):
    index, image_id, path = task
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if gray.shape != (256, 256):
        gray = np.asarray(Image.fromarray(gray).resize((256, 256), Image.Resampling.LANCZOS), dtype=np.uint8)
    ink = gray < 128
    ink_pixels = int(ink.sum())
    skel = skeletonize(ink)
    skel_pixels = int(skel.sum())
    degree = convolve(skel.astype(np.int16), np.ones((3, 3), np.int16), mode="constant", cval=0) - skel
    endpoints = int((skel & (degree == 1)).sum())
    branches = int((skel & (degree >= 3)).sum())
    distance = distance_transform_edt(ink)
    widths = 2.0 * distance[skel]
    if len(widths):
        width_p10, width_p50, width_p90 = np.percentile(widths, (10, 50, 90)).tolist()
        width_cv = float(widths.std() / max(float(widths.mean()), 1e-6))
        thin_fraction = float((widths <= 4.0).mean())
    else:
        width_p10 = width_p50 = width_p90 = width_cv = thin_fraction = 0.0
    components, component_count = label(ink)
    sizes = np.bincount(components.ravel())[1:]
    speck_pixels = int(sizes[sizes <= 6].sum())
    border = np.zeros_like(ink)
    border[:4] = border[-4:] = True
    border[:, :4] = border[:, -4:] = True
    border_ink = float((ink & border).sum() / max(1, ink_pixels))
    speck_fraction = float(speck_pixels / max(1, ink_pixels))
    ratios = [float((gray < threshold * 255).mean()) for threshold in (0.15, 0.3, 0.5, 0.7)]
    sensitivity = float(np.std(ratios))
    uncertainty = float(np.clip(
        0.45 * speck_fraction + 0.25 * border_ink + 0.15 * min(width_cv, 2.0) / 2.0
        + 0.15 * min(component_count, 20) / 20.0, 0.0, 1.0))
    if ink_pixels < 32 or skel_pixels < 8:
        uncertainty = 1.0
    confidence = 1.0 - uncertainty
    edge_score = float(np.clip(0.6 * sensitivity / 0.05 + 0.4 * border_ink / 0.02, 0.0, 1.0))
    return dict(
        index=index, img_id=image_id, ink_ratio=float(ink.mean()), skel_pixels=skel_pixels,
        endpoint_density=float(endpoints / max(1, skel_pixels)),
        branch_density=float(branches / max(1, skel_pixels)),
        endpoints=endpoints, branches=branches, components=int(component_count),
        width_p10=float(width_p10), width_p50=float(width_p50), width_p90=float(width_p90),
        width_cv=width_cv, thin_fraction=thin_fraction, speck_fraction=speck_fraction,
        border_ink=border_ink, threshold_sensitivity=sensitivity, edge_score=edge_score,
        uncertainty=uncertainty, confidence=confidence,
    )


def allocate(groups, target):
    total = sum(len(v) for v in groups.values())
    raw = {key: target * len(value) / total for key, value in groups.items()}
    counts = {key: int(math.floor(value)) for key, value in raw.items()}
    for key in sorted(groups, key=lambda k: raw[k] - counts[k], reverse=True)[:target - sum(counts.values())]:
        counts[key] += 1
    return counts


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", default=DEFAULT_CSV)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--target", type=int, default=7500)
    parser.add_argument("--min-confidence", type=float, default=0.72)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if not 5000 <= args.target <= 10000:
        raise ValueError("--target must be in [5000, 10000]")
    with Path(args.train_csv).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    tasks = [(i, int(r["img_id"]), str(resolve_path(r))) for i, r in enumerate(rows)]
    measured = []
    with Pool(args.workers) as pool:
        for result in pool.imap(measure, tasks, chunksize=32):
            measured.append(result)
            if len(measured) % 5000 == 0:
                print(f"measured {len(measured)}/{len(tasks)}", flush=True)
    if len(measured) != len(rows):
        raise ValueError("Measurement count mismatch")
    for row, values in zip(rows, measured, strict=True):
        row.update(values)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", measured)
    candidates = [r for r in rows if r["confidence"] >= args.min_confidence]
    if len(candidates) < args.target:
        raise ValueError(f"Only {len(candidates)} rows meet confidence >= {args.min_confidence}")
    groups = defaultdict(list)
    for row in candidates:
        groups[row["slot_name"]].append(row)
    counts = allocate(groups, args.target)
    selected = []
    for slot, count in counts.items():
        ordered = sorted(groups[slot], key=lambda r: (-r["confidence"], r["uncertainty"], int(r["img_id"])))
        thin_pool = sorted(ordered, key=lambda r: r["width_p50"])[:round(count / 3)]
        thin_ids = {r["img_id"] for r in thin_pool}
        edge_pool = sorted((r for r in ordered if r["img_id"] not in thin_ids), key=lambda r: -r["edge_score"])[:round(count * 0.4)]
        edge_ids = {r["img_id"] for r in edge_pool}
        core_pool = [r for r in ordered if r["img_id"] not in thin_ids and r["img_id"] not in edge_ids]
        for r in thin_pool:
            r["_quota_subset"] = "thin"
        for r in edge_pool:
            r["_quota_subset"] = "edge"
        for r in core_pool:
            r["_quota_subset"] = "core"
        chosen = thin_pool + edge_pool + core_pool
        chosen_ids = {r["img_id"] for r in chosen}
        chosen.extend(r for r in ordered if r["img_id"] not in chosen_ids)
        selected.extend(chosen[:count])
    selected.sort(key=lambda r: r["index"])
    for row in selected:
        row["selection_method"] = "auto_heuristic"
        row["manual_verified"] = False
        row["gt_modified"] = False
        row["gt_broken_strokes_repaired"] = False
        row["subset"] = row["_quota_subset"]
        row["thin_rule"] = "relative_width_rank_within_slot" if row["subset"] == "thin" else ""
    manifest = []
    for row in selected:
        manifest.append({k: v for k, v in row.items() if k not in ("index", "_quota_subset")})
    thin = [r for r in manifest if r["subset"] == "thin"]
    edge = [r for r in manifest if r["subset"] == "edge"]
    write_csv(output / "manifest.csv", manifest)
    write_csv(output / "thin.csv", thin)
    write_csv(output / "edge.csv", edge)
    summary = dict(
        source_rows=len(rows), source_csv=str(Path(args.train_csv).resolve()), manifest_rows=len(manifest),
        target=args.target, min_confidence=args.min_confidence,
        subset_counts={name: sum(r["subset"] == name for r in manifest) for name in ("thin", "edge", "core")},
        selection_method="automatic pixel heuristics; not human verification; thin is relative width rank",
        manual_verified=False, gt_modified=False, gt_broken_strokes_repaired=False,
        metrics=["endpoint_density", "branch_density", "width_p10/p50/p90", "thin_fraction",
                 "speck_fraction", "border_ink", "threshold_sensitivity", "uncertainty", "confidence"],
        sampling_contract={
            "original_data_fraction_left_to_training_sampler": 0.7,
            "note": "This manifest is a targeted high-confidence subset, not a replacement train.csv; "
                    "at least 70% of original rows remain owned by normal training sampling.",
        },
        thresholds={"thin_quota_fraction": 1 / 3, "edge_quota_fraction": 0.4, "thin_width_p50_max": 4.0},
    )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
