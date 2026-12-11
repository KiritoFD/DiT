"""Frozen-GT polarity sensitivity sidecar for existing posttrain PNG evaluations."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import _skeletonize, ssim, skel_iou
from tools.posttrain_1203.analysis.tolerant_skeleton import skeleton_metrics
from tools.posttrain_1203.compare import read, validate_completion, validate_pair

ARMS = {"parent": 100000, "control": 103000, "treatment": 103000}
LABELS = ("idx", "img_id", "char", "writer", "script", "operation", "rationale")
METRICS = ("ink_iou", "soft_ink_ratio", "ink_abs_error", "ssim", "skel_iou",
           "skeleton_f1_tol2", "skeleton_f1_tol4", "symmetric_chamfer_px")


def load_annotations(path, rows):
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != 200:
        raise ValueError("Annotations must explicitly cover all 200 evaluation rows")
    out = {}
    for position, record in enumerate(records):
        if set(record) != set(LABELS):
            raise ValueError("Annotation records must contain exactly the frozen schema fields")
        idx, iid = int(record["idx"]), int(record["img_id"])
        if iid in out or iid not in rows:
            raise ValueError(f"Duplicate or unknown annotation img_id={iid}")
        row = rows[iid]
        if idx != position or idx != row["idx"] or any(record[k] != row[source] for k, source in
                                     (("char", "char"), ("writer", "calligrapher"), ("script", "script"))):
            raise ValueError(f"Annotation identity differs at idx={idx}, img_id={iid}")
        if record["operation"] not in ("identity", "invert_gt") or not record["rationale"].strip():
            raise ValueError(f"Invalid frozen operation/rationale at idx={idx}")
        if record["operation"] == "invert_gt" and (iid != 204638 or row["char"] != "乘"):
            raise ValueError(f"GT inversion is unauthorized for img_id={iid}")
        out[iid] = record
    if set(out) != set(rows) or sum(r["operation"] == "invert_gt" for r in out.values()) != 1:
        raise ValueError("Annotations must cover the source and invert exactly one reviewed row")
    if out[204638]["operation"] != "invert_gt" or any(
            item["operation"] != "identity" for iid, item in out.items() if iid != 204638):
        raise ValueError("Only reviewed img204638 may be inverted; all other rows must be identity")
    return out



def validate_source_csv(path, identities, rows):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != identities["parent"]["source_csv_sha256"]:
        raise ValueError("Explicit source CSV digest differs from official completion identity")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream))
    if len(source) != 200:
        raise ValueError("Source CSV must have exactly 200 rows")
    ordered_ids = [int(row["img_id"]) for row in source]
    if len(set(ordered_ids)) != 200:
        raise ValueError("Source CSV image IDs are not unique")
    for idx, record in enumerate(source):
        scalar = rows[ordered_ids[idx]]
        if (int(record.get("idx", idx)) != idx or scalar["idx"] != idx or
                scalar["char"] != record["character"] or
                scalar["script"] != record["script"] or
                scalar["calligrapher"] != record["calligrapher"]):
            raise ValueError(f"Source CSV identity/order differs at idx={idx}")
    return ordered_ids, hashlib.sha256(raw).hexdigest()


def apply_gt_operation(gt_pixels, operation):
    gt = gt_pixels.astype(np.float32) / 255.0
    if operation == "invert_gt":
        return 1.0-gt
    if operation != "identity":
        raise ValueError(f"Unknown frozen GT operation: {operation}")
    return gt


def validate_gt_agreement(gt_by_arm, idx):
    if not np.array_equal(gt_by_arm["parent"], gt_by_arm["control"]) or not np.array_equal(
            gt_by_arm["parent"], gt_by_arm["treatment"]):
        raise ValueError(f"GT pixels differ across arms at idx={idx}")


def load_rgb(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if rgb.shape != (256, 256, 3):
        raise ValueError(f"Expected 256x256 RGB PNG: {path}, got {rgb.shape}")
    return rgb.astype(np.float32) / 255.0


def scores(pred, gt):
    pred_gray, gt_gray = pred.mean(axis=2), gt.mean(axis=2)
    pred_mask, gt_mask = pred_gray < .5, gt_gray < .5
    pred_skel, gt_skel = _skeletonize(pred_mask), _skeletonize(gt_mask)
    soft_pred, soft_gt = float(1.-pred_gray.mean()), float(1.-gt_gray.mean())
    ratio = soft_pred / max(soft_gt, 1e-6)
    tol2, tol4 = (skeleton_metrics(pred_skel, gt_skel, tol) for tol in (2, 4))
    return dict(ink_iou=float((pred_mask & gt_mask).sum() / max((pred_mask | gt_mask).sum(), 1)),
                soft_ink_ratio=ratio, ink_abs_error=abs(ratio-1.), ssim=float(ssim(pred, gt)),
                skel_iou=float(skel_iou(pred, gt)), skeleton_f1_tol2=tol2["f1"],
                skeleton_f1_tol4=tol4["f1"], symmetric_chamfer_px=tol2["chamfer_px"])


def paired(rows, left, right, metric, seed):
    chars = sorted({row["char"] for row in rows.values()})
    delta = np.asarray([right[iid][metric]-left[iid][metric] for iid in sorted(rows)])
    iid_order = sorted(rows)
    lookup = {char: i for i, char in enumerate(chars)}
    group_id = np.asarray([lookup[rows[iid]["char"]] for iid in iid_order])
    sums = np.zeros(len(chars), dtype=np.float64)
    np.add.at(sums, group_id, delta)
    counts = np.bincount(group_id, minlength=len(chars))
    draw = np.random.default_rng(seed).integers(len(chars), size=(5000, len(chars)))
    boot = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return dict(delta=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist(),
                clusters=len(chars), bootstrap_draws=5000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--treatment", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path, help="original eval_test200.csv")
    parser.add_argument("--annotations", required=True, type=Path, help="frozen 200-row JSON")
    parser.add_argument("--out", required=True, type=Path, help="new JSON output path")
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in ARMS}
    scalar_paths = {name: path / "eval_stdskel_batch.csv" for name, path in paths.items()}
    scalar_rows = {name: read(path) for name, path in scalar_paths.items()}
    identities = {name: validate_completion(scalar_paths[name], scalar_rows[name], step)
                  for name, step in ARMS.items()}
    keys = ("source_csv_sha256", "n", "device", "ema", "sampler", "steps", "cfg", "eval_batch", "noise")
    for identity in identities.values():
        if any(identity[key] != identities["parent"][key] for key in keys):
            raise ValueError("Official source/fixed-noise protocol differs across arms")
    for name in ("control", "treatment"):
        validate_pair(scalar_rows["parent"], scalar_rows[name])
    ordered_ids, source_csv_sha256 = validate_source_csv(
        args.csv, identities, scalar_rows["parent"])
    annotations = load_annotations(args.annotations, scalar_rows["parent"])
    per_image = args.out.with_suffix(".csv")
    protected = set(scalar_paths.values()) | {args.csv, args.annotations}
    if args.out in protected or per_image in protected or args.out.exists() or per_image.exists():
        raise FileExistsError("Choose new sidecar JSON/CSV paths; official inputs are immutable")
    roots = {name: path / "eval_samples_ctrl" / f"step{step:07d}" / "eval200fix"
             for name, path in paths.items() for step in (ARMS[name],)}
    output_rows = {name: {} for name in ARMS}
    reviewed = []
    for iid in ordered_ids:
        row = scalar_rows["parent"][iid]
        idx, annotation = row["idx"], annotations[iid]
        gts = {}
        for name in ARMS:
            root = roots[name]
            pred = load_rgb(root / f"g{idx}.png")
            with Image.open(root / f"gt{idx}.png") as image:
                gt_pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if gt_pixels.shape != (256, 256, 3):
                raise ValueError(f"Invalid GT PNG shape for {name} idx={idx}")
            gts[name] = gt_pixels
            gt = apply_gt_operation(gt_pixels, annotation["operation"])
            output_rows[name][iid] = {"idx": idx, "img_id": iid, "char": row["char"],
                                      "calligrapher": row["calligrapher"], "writer": row["calligrapher"],
                                      "script": row["script"],
                                      "operation": annotation["operation"],
                                      "original_raw_gt_lpips": scalar_rows[name][iid]["lpips"],
                                      "raw": scores(pred, gt_pixels.astype(np.float32)/255.),
                                      "frozen_polarity": scores(pred, gt)}
        validate_gt_agreement(gts, idx)
        if annotation["operation"] != "identity":
            reviewed.append({key: annotation[key] for key in LABELS})
    contrasts = {}
    for name, left, right in (("treatment-control", "control", "treatment"),
                               ("control-parent", "parent", "control"),
                               ("treatment-parent", "parent", "treatment")):
        contrasts[name] = {protocol: {metric: paired(
                                          scalar_rows["parent"],
                                          {iid: row[protocol] for iid, row in output_rows[left].items()},
                                          {iid: row[protocol] for iid, row in output_rows[right].items()},
                                          metric, 20261203+j)
                                          for j, metric in enumerate(METRICS)}
                           for protocol in ("raw", "frozen_polarity")}
    per_image.parent.mkdir(parents=True, exist_ok=True)
    with per_image.open("w", encoding="utf-8", newline="") as stream:
        fields = (["arm", "idx", "img_id", "char", "writer", "script", "operation"] +
                  [f"{protocol}_{metric}" for protocol in ("raw", "frozen_polarity") for metric in METRICS] +
                  ["original_raw_gt_lpips"])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name in ARMS:
            for iid, result in output_rows[name].items():
                scalar = scalar_rows[name][iid]
                writer.writerow({"arm": name, "idx": result["idx"], "img_id": iid,
                                 "char": result["char"], "writer": result["writer"],
                                 "script": result["script"], "operation": result["operation"],
                                 **{f"{protocol}_{metric}": result[protocol][metric]
                                    for protocol in ("raw", "frozen_polarity") for metric in METRICS},
                                 "original_raw_gt_lpips": scalar["lpips"]})
    payload = dict(version=1, exploratory_sensitivity=True,
                   interpretation="One reviewed GT polarity inversion is exploratory; original GT and official evaluation remain unchanged. Not an independent test or broad canonicalization. Predictions are untouched; no geometric alignment, threshold tuning, resizing, or background cleanup.",
                   source_csv_sha256=source_csv_sha256,
                   official_completions={name: dict(identity=identities[name],
                                                    scalar_csv_sha256=hashlib.sha256(
                                                        scalar_paths[name].read_bytes()).hexdigest())
                                         for name in ARMS},
                   annotation_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
                   frozen_annotation_count=len(annotations), annotations=reviewed,
                   original_raw_gt_lpips="retained from official scalar CSV; not recomputed under frozen polarity",
                   metrics={"raw_and_frozen_polarity": list(METRICS),
                            "pixel_threshold": "direct RGB channel mean < 0.5",
                            "ssim": "src.eval.metrics.ssim default Gaussian win11 sigma1.5",
                            "tol_skeleton": "tools/posttrain_1203/analysis/tolerant_skeleton.py; thresholds 2/4px",
                            "bootstrap": "5000 paired character-cluster draws; treatment-minus-control and parent contrasts"},
                   totals={name: {protocol: {metric: float(np.mean([row[protocol][metric]
                                                                     for row in output_rows[name].values()]))
                                             for metric in METRICS}
                                 for protocol in ("raw", "frozen_polarity")}
                           for name in ARMS}, contrasts=contrasts,
                   annotated_sample_ids=[{key: item[key] for key in LABELS} for item in reviewed],
                   corrected_hard_case_rows={name: [{key: row[key] for key in
                                                        ("idx", "img_id", "char", "writer", "script",
                                                         "operation", "original_raw_gt_lpips", "raw",
                                                         "frozen_polarity")}
                                                       for row in output_rows[name].values()
                                                       if row["writer"] == "欧阳询" and row["script"] == "楷"
                                                       and row["char"] in ("乘", "冠")]
                                             for name in ARMS})
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(args.out)
    print(json.dumps({"json": str(args.out), "per_image_csv": str(per_image),
                      "annotated_ids": [item["img_id"] for item in reviewed]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
