"""Match Qwen topology-target binary ink area to each original Song-Huizong Kai GT."""
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/root/Workspace/DiT")
BASE = ROOT / "assets/flux-full"
TRAIN_CSV = BASE / "train.csv"
QWEN_DIR = BASE / "hz_qwen21_topology_full_20261206/train256"
OUT = BASE / "hz_qwen21_area_matched_full_20261206"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    image_dir = OUT / "train256"
    image_dir.mkdir(exist_ok=True)
    with TRAIN_CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["calligrapher"] == "宋徽宗" and row["script"] == "楷"]
    if len(rows) != 1980:
        raise ValueError(f"Expected 1,980 Song-Huizong Kai GT rows, got {len(rows)}")
    kernels = {radius: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
               for radius in range(13)}
    records = []
    for index, row in enumerate(rows, 1):
        iid = int(row["img_id"])
        gt = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        qwen_path = QWEN_DIR / f"{iid}_topology_close.png"
        qwen = cv2.imread(str(qwen_path), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise FileNotFoundError(row["image_path"])
        if qwen is None:
            raise FileNotFoundError(qwen_path)
        target_ink_frac = float(np.mean(gt < 128))
        options = []
        for radius, kernel in kernels.items():
            candidate = qwen if radius == 0 else cv2.erode(qwen, kernel, iterations=1)
            ink_frac = float(np.mean(candidate < 128))
            options.append((abs(ink_frac - target_ink_frac), radius, ink_frac, candidate))
        error, radius, matched_ink_frac, aligned = min(options, key=lambda item: item[0])
        aligned_path = image_dir / f"{iid}_area_matched.png"
        if not cv2.imwrite(str(aligned_path), aligned):
            raise OSError(f"Failed to write {aligned_path}")
        digest = hashlib.sha256(aligned_path.read_bytes()).hexdigest()
        records.append({
            "img_id": iid,
            "character": row["character"],
            "current_gt": row["image_path"],
            "qwen_topology": str(qwen_path),
            "aligned_path": str(aligned_path),
            "dilation_radius": radius,
            "gt_ink_fraction": target_ink_frac,
            "qwen_ink_fraction": float(np.mean(qwen < 128)),
            "aligned_ink_fraction": matched_ink_frac,
            "absolute_area_error": error,
            "aligned_file_sha256": digest,
        })
        if index % 200 == 0 or index == len(rows):
            print(f"aligned {index}/{len(rows)}", flush=True)

    fields = list(records[0])
    csv_path = OUT / "alignment.csv"
    temporary = OUT / "alignment.csv.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, csv_path)
    radii = [int(row["dilation_radius"]) for row in records]
    errors = [float(row["absolute_area_error"]) for row in records]
    summary = {
        "n": len(records),
        "method": "per-image grayscale morphology; choose radius 0..12 minimizing binary ink-area difference to original GT",
        "radii": {str(radius): radii.count(radius) for radius in range(13)},
        "mean_absolute_ink_area_error": float(np.mean(errors)),
        "median_absolute_ink_area_error": float(np.median(errors)),
        "p90_absolute_ink_area_error": float(np.quantile(errors, 0.90)),
        "max_absolute_ink_area_error": float(max(errors)),
        "mean_aligned_to_gt_ink_ratio": float(np.mean([float(row["aligned_ink_fraction"]) / float(row["gt_ink_fraction"]) for row in records])),
        "source_qwen_dir": str(QWEN_DIR),
        "output_dir": str(image_dir),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
