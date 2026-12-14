"""Full-dataset character-label structural verification on CPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from tools.geometry_memmap.fields import build_fields
from tools.structure_audit.directional_chamfer import compare_ready, prepare_shape

METRICS = (
    "skeleton_iou",
    "chamfer_extra",
    "chamfer_missing",
    "chamfer_symmetric",
    "directional_extra",
    "directional_missing",
    "directional_symmetric",
    "complexity",
    "adjusted_directional",
    "extra_cov_2",
    "extra_cov_4",
    "extra_cov_8",
    "extra_cov_12",
    "missing_cov_2",
    "missing_cov_4",
    "missing_cov_8",
    "missing_cov_12",
    "directional_extra_cov_2",
    "directional_extra_cov_4",
    "directional_extra_cov_8",
    "directional_extra_cov_12",
    "directional_missing_cov_2",
    "directional_missing_cov_4",
    "directional_missing_cov_8",
    "directional_missing_cov_12",
)

ROWS = None
STD_LOOKUP = None
STD_ROOT = None
ORIENTATION_PENALTY_PX = None


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def init_worker(rows, std_lookup, std_root, orientation_penalty_px):
    global ROWS, STD_LOOKUP, STD_ROOT, ORIENTATION_PENALTY_PX
    ROWS = rows
    STD_LOOKUP = std_lookup
    STD_ROOT = std_root
    ORIENTATION_PENALTY_PX = orientation_penalty_px


def gt_shape(row_id):
    image = cv2.imread(ROWS[row_id]["image_path"], cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(ROWS[row_id]["image_path"])
    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    fields, reason, _ = build_fields(image)
    if reason:
        raise ValueError(f"GT geometry rejected for row {row_id}: {reason}")
    return prepare_shape(fields[1] > 0.5, fields[2], fields[3])


def process_group(task):
    key, row_ids = task
    entry = STD_LOOKUP[key]
    image = cv2.imread(str(STD_ROOT / entry["path"]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(STD_ROOT / entry["path"])
    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    fields, reason, _ = build_fields(1.0 - image)
    if reason:
        raise ValueError(f"STD geometry rejected for {key}: {reason}")
    std_shape = prepare_shape(fields[1] > 0.5, fields[2], fields[3])
    records = []
    for row_id in row_ids:
        row = ROWS[row_id]
        metrics = compare_ready(gt_shape(row_id), std_shape, ORIENTATION_PENALTY_PX)
        record = {
            "row_id": row_id,
            "img_id": row["img_id"],
            "script_id": row["script_id"],
            "script": row["script"],
            "character": row["character"],
            "calligrapher": row["calligrapher"],
            "slot_name": row["slot_name"],
            "source": row["source"],
            "source_aliases": row["source_aliases"],
            "std_path": entry["path"],
            "std_source": entry["source"],
            "std_font_path": entry["font_path"],
            "std_font_face": entry["font_face"],
        }
        record.update(metrics)
        records.append(record)
    return records


def quantiles(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p01": float(np.quantile(array, 0.01)),
        "p10": float(np.quantile(array, 0.10)),
        "p50": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "p99": float(np.quantile(array, 0.99)),
    }


def grouped_summary(records, key):
    groups = defaultdict(list)
    for record in records:
        groups[record[key]].append(record)
    result = {}
    for name, rows in groups.items():
        result[name] = {metric: quantiles([row[metric] for row in rows]) for metric in METRICS}
        result[name]["count"] = len(rows)
    return result


def write_outputs(records, out, metadata):
    fields = list(records[0])
    with (out / "baseline_structure.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    ranked = sorted(records, key=lambda row: row["adjusted_directional"], reverse=True)
    with (out / "ranked_suspicious.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["review_rank", *fields])
        writer.writeheader()
        for rank, record in enumerate(ranked[:5000], 1):
            writer.writerow({"review_rank": rank, **record})
    summary = {
        "count": len(records),
        "zero_skeleton_iou": sum(row["skeleton_iou"] == 0 for row in records),
        "overall": {metric: quantiles([row[metric] for row in records]) for metric in METRICS},
        "by_script": grouped_summary(records, "script"),
        "by_slot": grouped_summary(records, "slot_name"),
        "by_std_source": grouped_summary(records, "std_source"),
        "metadata": metadata,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("runs/pred_bias_1212/raw_binary_v2/train_corrected.csv"))
    parser.add_argument("--master", type=Path, default=Path("data_audit/manifests/master.csv"))
    parser.add_argument("--std-root", type=Path, default=Path("/root/Workspace/DiT-serving-S4/assets/serving/std_bbox64_cjk_v2"))
    parser.add_argument("--out", type=Path, default=Path("runs/pred_bias_1212/structure_audit"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--orientation-penalty-px", type=float, default=8.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(args.train)
    master = read_csv(args.master)
    if len(rows) != len(master):
        raise ValueError(f"Manifest length mismatch: {len(rows)} vs {len(master)}")
    for row, source in zip(rows, master, strict=True):
        if row["img_id"] != source["img_id"]:
            raise ValueError(f"Row identity mismatch at {row['img_id']} vs {source['img_id']}")
        aliases = json.loads(source["jdj_chars_json"]) if source["jdj_chars_json"] else []
        row["source_aliases"] = "|".join(aliases)
    if args.limit:
        rows = rows[:args.limit]

    std_rows = read_csv(args.std_root / "index.csv")
    std_lookup = {}
    for entry in std_rows:
        key = (int(entry["script_id"]), entry["character"])
        if key in std_lookup:
            raise ValueError(f"Duplicate STD key: {key}")
        std_lookup[key] = entry
    groups = defaultdict(list)
    for row_id, row in enumerate(rows):
        key = (int(row["script_id"]), row["character"])
        if key not in std_lookup:
            raise KeyError(f"Missing online STD key: {key}")
        groups[key].append(row_id)
    used_keys = sorted(groups)
    (args.out / "std_keys_used.json").write_text(
        json.dumps([std_lookup[key] for key in used_keys], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tasks = list(groups.items())
    records = []
    context = mp.get_context("fork")
    with context.Pool(
        processes=args.workers,
        initializer=init_worker,
        initargs=(rows, std_lookup, args.std_root, args.orientation_penalty_px),
    ) as pool:
        for done, result in enumerate(pool.imap_unordered(process_group, tasks, chunksize=1), 1):
            records.extend(result)
            if done % 100 == 0 or done == len(tasks):
                print(json.dumps({
                    "phase": "baseline_structure",
                    "groups_done": done,
                    "groups_total": len(tasks),
                    "rows_done": len(records),
                    "rows_total": len(rows),
                    "elapsed_s": round(time.monotonic() - started, 1),
                }), flush=True)

    metadata = {
        "image_source": "raw_binary_v2 image_path from train_corrected.csv",
        "field_extractor": "tools.geometry_memmap.fields.build_fields",
        "train": str(args.train.resolve()),
        "train_sha256": sha256(args.train),
        "master": str(args.master.resolve()),
        "master_sha256": sha256(args.master),
        "std_root": str(args.std_root.resolve()),
        "std_index_sha256": sha256(args.std_root / "index.csv"),
        "std_provenance_sha256": sha256(args.std_root / "provenance.json"),
        "std_keys_used": len(used_keys),
        "workers": args.workers,
        "orientation_penalty_px": args.orientation_penalty_px,
        "complexity_weight": 0.12,
        "elapsed_s": time.monotonic() - started,
    }
    write_outputs(records, args.out, metadata)
    print(json.dumps({"phase": "complete", "rows": len(records), "elapsed_s": metadata["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
