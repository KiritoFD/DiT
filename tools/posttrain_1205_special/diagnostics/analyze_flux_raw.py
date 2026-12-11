"""Paired raw/FLUX topology audit: component repair must retain ink and structure."""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def read_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot decode {path}")
    if gray.shape != (256, 256):
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return gray


def clean_mask(gray, min_area):
    mask = (gray < 128).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    border = np.zeros_like(mask, dtype=bool)
    border[:4, :] = border[-4:, :] = True
    border[:, :4] = border[:, -4:] = True
    band = np.zeros_like(mask, dtype=bool)
    band[:16, :] = band[-16:, :] = True
    band[:, :16] = band[:, -16:] = True
    keep = np.zeros(count, dtype=bool)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        component = labels == label
        border_ratio = float(component[border].sum()) / max(area, 1)
        band_ratio = float(component[band].sum()) / max(area, 1)
        border_line = band_ratio > 0.90 and min(bw, bh) <= 6 and max(bw, bh) >= 48
        keep[label] = area >= min_area and border_ratio <= 0.80 and not border_line
    return keep[labels]


def measure(job, raw_root, flux_root, min_area):
    iid = int(job["img_id"])
    raw = read_gray(raw_root / f"{iid}.png")
    flux = read_gray(flux_root / f"{iid}.png")
    raw_mask = clean_mask(raw, min_area)
    flux_mask = clean_mask(flux, min_area)
    raw_count, raw_labels, raw_stats, _ = cv2.connectedComponentsWithStats(raw_mask.astype(np.uint8), connectivity=8)
    flux_count, flux_labels, flux_stats, _ = cv2.connectedComponentsWithStats(flux_mask.astype(np.uint8), connectivity=8)
    raw_count -= 1
    flux_count -= 1
    intersection = int((raw_mask & flux_mask).sum())
    raw_area = int(raw_mask.sum())
    flux_area = int(flux_mask.sum())
    union = int((raw_mask | flux_mask).sum())
    missing = 0
    for label in range(1, raw_count + 1):
        component = raw_labels == label
        if int(component.sum()) >= 5 and float((component & flux_mask).sum()) / float(component.sum()) < 0.25:
            missing += 1
    merged = 0
    for label in range(1, flux_count + 1):
        component = flux_labels == label
        ids, counts = np.unique(raw_labels[component], return_counts=True)
        merged += int(((ids > 0) & (counts >= 5)).sum() > 1)
    raw_soft = float((1.0 - raw.astype(np.float32) / 255.0).mean())
    flux_soft = float((1.0 - flux.astype(np.float32) / 255.0).mean())
    return {
        "img_id": iid,
        "calligrapher": job["calligrapher"],
        "script": job["script"],
        "character": job["character"],
        "raw_components": raw_count,
        "flux_components": flux_count,
        "frag_ratio": flux_count / raw_count if raw_count else (1.0 if flux_count == 0 else float(flux_count)),
        "ink_retention": intersection / raw_area if raw_area else 1.0,
        "ink_precision": intersection / flux_area if flux_area else 1.0,
        "ink_iou": intersection / union if union else 1.0,
        "soft_ink_ratio": flux_soft / raw_soft if raw_soft else 1.0,
        "missing_components": missing,
        "merged_components": merged,
    }


def summarize(rows):
    keys = ("frag_ratio", "ink_retention", "ink_precision", "ink_iou", "soft_ink_ratio",
            "missing_components", "merged_components")
    out = {"n": len(rows), "mean": {}, "median": {}}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        out["mean"][key] = float(values.mean())
        out["median"][key] = float(np.median(values))
    out["component_reduced_frac"] = float(np.mean([row["flux_components"] < row["raw_components"] for row in rows]))
    out["component_increased_frac"] = float(np.mean([row["flux_components"] > row["raw_components"] for row in rows]))
    out["component_equal_frac"] = float(np.mean([row["flux_components"] == row["raw_components"] for row in rows]))
    out["reduction_with_ink_retention_frac"] = float(np.mean([
        row["flux_components"] < row["raw_components"] and row["ink_retention"] >= 0.85 for row in rows
    ]))
    out["reduction_with_ink_loss_frac"] = float(np.mean([
        row["flux_components"] < row["raw_components"] and row["ink_retention"] < 0.70 for row in rows
    ]))
    out["structure_preserved_frac"] = float(np.mean([
        row["ink_iou"] >= 0.70 and row["ink_retention"] >= 0.85 and row["missing_components"] == 0 for row in rows
    ]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, default=ROOT / "assets/klein_quality256_capacity/jobs.json")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/selection_8writers/imgs")
    parser.add_argument("--flux-root", type=Path, default=ROOT / "assets/klein_quality256_capacity/train256")
    parser.add_argument("--out", type=Path, default=ROOT / "assets/klein_quality256_capacity/topology_audit")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--min-area", type=int, default=16)
    args = parser.parse_args()
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda job: measure(job, args.raw_root, args.flux_root, args.min_area), jobs))
    with (args.out / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_script = defaultdict(list)
    by_writer = defaultdict(list)
    for row in rows:
        by_script[row["script"]].append(row)
        by_writer[row["calligrapher"]].append(row)
    report = {
        "protocol": {
            "pairs": len(rows),
            "raw_root": str(args.raw_root),
            "flux_root": str(args.flux_root),
            "threshold": 128,
            "min_component_area": args.min_area,
            "connectivity": 8,
            "note": "Component reduction is not repair unless ink retention, IoU and missing-component checks also pass.",
        },
        "overall": summarize(rows),
        "by_script": {key: summarize(value) for key, value in sorted(by_script.items())},
        "by_writer": {key: summarize(value) for key, value in sorted(by_writer.items())},
    }
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
