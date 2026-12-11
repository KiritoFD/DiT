"""Extract Song-Huizong Kai GT and rank visible stroke-break candidates for FLUX repair."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.posttrain_1205_special.diagnostics.analyze_flux_raw import clean_mask, read_gray


def file_hashes(path):
    raw = path.read_bytes()
    pixels = np.asarray(Image.open(path).convert("L"))
    return {
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "pixel_sha256": hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest(),
    }


def mask_stats(gray, min_area):
    mask = clean_mask(gray, min_area)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    count -= 1
    areas = stats[1:, cv2.CC_STAT_AREA]
    skel = skeletonize(mask)
    neighbors = cv2.filter2D(skel.astype(np.uint8), -1, np.ones((3, 3), dtype=np.uint8)) - skel
    endpoints = int(((skel) & (neighbors == 1)).sum())
    return {
        "components": count,
        "tiny_components_lt50": int((areas < 50).sum()),
        "skeleton_endpoints": endpoints,
        "ink_ratio": float(mask.mean()),
    }


def topology(pred_gray, gt_gray, min_area):
    pred = clean_mask(pred_gray, min_area)
    gt = clean_mask(gt_gray, min_area)
    pred_count, pred_labels, _, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    gt_count, gt_labels, _, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    pred_count -= 1
    gt_count -= 1
    intersection = int((pred & gt).sum())
    pred_area = int(pred.sum())
    gt_area = int(gt.sum())
    union = int((pred | gt).sum())
    missing = 0
    for label in range(1, gt_count + 1):
        component = gt_labels == label
        if int(component.sum()) >= 5 and float((component & pred).sum()) / float(component.sum()) < 0.25:
            missing += 1
    merged = 0
    for label in range(1, pred_count + 1):
        component = pred_labels == label
        ids, counts = np.unique(gt_labels[component], return_counts=True)
        merged += int(((ids > 0) & (counts >= 5)).sum() > 1)
    return {
        "raw_components": gt_count,
        "current_components": pred_count,
        "frag_ratio": pred_count / gt_count if gt_count else (1.0 if pred_count == 0 else float(pred_count)),
        "ink_retention": intersection / gt_area if gt_area else 1.0,
        "ink_precision": intersection / pred_area if pred_area else 1.0,
        "ink_iou": intersection / union if union else 1.0,
        "missing_components": missing,
        "merged_components": merged,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, default=ROOT / "assets/flux-full/train_weighted_50k.csv")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/selection_8writers/imgs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets/flux-full/hz_flux_repair_20261206")
    parser.add_argument("--top", type=int, default=300)
    parser.add_argument("--min-area", type=int, default=16)
    parser.add_argument("--verify-identity", action="store_true")
    args = parser.parse_args()
    rows = list(csv.DictReader(args.train_csv.open(encoding="utf-8-sig")))
    rows = [row for row in rows if row["calligrapher"] == "宋徽宗" and row["script"] == "楷"]
    if not rows:
        raise ValueError("No Song-Huizong Kai rows")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = args.out_dir / "current_gt"
    gt_dir.mkdir(exist_ok=True)
    identity_path = args.out_dir / "identity_hashes.json"
    prior = json.loads(identity_path.read_text(encoding="utf-8")) if args.verify_identity and identity_path.exists() else {}
    cv2.setNumThreads(1)
    output = []
    for row in rows:
        iid = int(row["img_id"])
        current_path = Path(row["image_path"])
        if not current_path.is_file():
            raise FileNotFoundError(current_path)
        raw_path = args.raw_root / f"{iid}.png"
        raw_available = raw_path.is_file()
        current_hashes = file_hashes(current_path)
        identity = {"current": current_hashes, "raw": file_hashes(raw_path) if raw_available else None}
        if args.verify_identity and prior and prior.get(str(iid)) != identity:
            raise ValueError(f"Input identity changed for {iid}: {prior.get(str(iid))} != {identity}")
        gt_copy = gt_dir / f"{iid}.png"
        if not gt_copy.exists():
            shutil.copy2(current_path, gt_copy)
        current_gray = read_gray(current_path)
        stats = mask_stats(current_gray, args.min_area)
        if raw_available:
            raw_gray = read_gray(raw_path)
            comparison = topology(current_gray, raw_gray, args.min_area)
            score = (max(0, comparison["current_components"] - comparison["raw_components"])
                     + 0.25 * stats["tiny_components_lt50"] + 0.05 * stats["skeleton_endpoints"]
                     + 0.5 * comparison["missing_components"])
        else:
            comparison = {
                "raw_components": 0,
                "current_components": stats["components"],
                "frag_ratio": 1.0,
                "ink_retention": 1.0,
                "ink_precision": 1.0,
                "ink_iou": 1.0,
                "missing_components": 0,
                "merged_components": 0,
            }
            score = stats["components"] + 0.5 * stats["tiny_components_lt50"] + 0.05 * stats["skeleton_endpoints"]
        output.append({
            "img_id": iid,
            "character": row["character"],
            "calligrapher": row["calligrapher"],
            "script": row["script"],
            "current_path": str(current_path),
            "current_gt_copy": str(gt_copy),
            "raw_path": str(raw_path) if raw_available else "",
            "raw_available": int(raw_available),
            "current_file_sha256": current_hashes["file_sha256"],
            "current_pixel_sha256": current_hashes["pixel_sha256"],
            "raw_file_sha256": identity["raw"]["file_sha256"] if raw_available else "",
            "raw_pixel_sha256": identity["raw"]["pixel_sha256"] if raw_available else "",
            "break_score": score,
            **stats,
            **comparison,
        })
    output.sort(key=lambda row: (-row["break_score"], -row["components"], row["img_id"]))
    for rank, row in enumerate(output, 1):
        row["break_rank"] = rank
        row["selected"] = int(rank <= args.top and row["break_score"] > 0)
    with (args.out_dir / "manifest_all_hz.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    selected = [row for row in output if row["selected"]]
    with (args.out_dir / "selected_breaks.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(selected)
    report = {
        "rows": len(output),
        "selected": len(selected),
        "characters": len({row["character"] for row in output}),
        "selected_characters": len({row["character"] for row in selected}),
        "raw_available": sum(row["raw_available"] for row in output),
        "raw_missing": sum(not row["raw_available"] for row in output),
        "script": "楷",
        "calligrapher": "宋徽宗",
        "raw_root": str(args.raw_root),
        "identity_verified": bool(args.verify_identity),
        "current_csv": str(args.train_csv),
        "min_component_area": args.min_area,
        "score_with_raw": "max(0,current_components-raw_components)+0.25*tiny+0.05*skeleton_endpoints+0.5*missing",
        "score_without_raw": "components+0.5*tiny+0.05*skeleton_endpoints",
        "top": args.top,
        "selected_score_min": min((row["break_score"] for row in selected), default=None),
        "selected_score_max": max((row["break_score"] for row in selected), default=None),
    }
    (args.out_dir / "extract_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    identity_path.write_text(json.dumps({str(row["img_id"]): {
        "current": {"file_sha256": row["current_file_sha256"], "pixel_sha256": row["current_pixel_sha256"]},
        "raw": ({"file_sha256": row["raw_file_sha256"], "pixel_sha256": row["raw_pixel_sha256"]} if row["raw_available"] else None),
    } for row in output}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
