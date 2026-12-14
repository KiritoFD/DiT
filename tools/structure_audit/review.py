"""Prototype support and alternative-label retrieval for structural review."""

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
from tools.structure_audit.directional_chamfer import compare_ready, normalize_skeleton, prepare_shape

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


def coarse_feature(skeleton):
    normalized, _, _ = normalize_skeleton(skeleton, np.zeros_like(skeleton, np.float32), np.zeros_like(skeleton, np.float32))
    feature = cv2.resize(normalized.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)
    return feature, int(normalized.sum())


def coarse_worker(task):
    std_id, entry = task
    image = cv2.imread(str(STD_ROOT / entry["path"]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(STD_ROOT / entry["path"])
    feature, count = coarse_feature(image >= 128)
    return std_id, feature.astype(np.float16), count


def init_coarse_worker(std_root):
    global STD_ROOT
    STD_ROOT = std_root


def build_coarse(args):
    entries = read_csv(args.std_root / "index.csv")
    features = np.empty((len(entries), 256), np.float16)
    counts = np.empty(len(entries), np.int32)
    started = time.monotonic()
    with mp.get_context("fork").Pool(args.workers, initializer=init_coarse_worker, initargs=(args.std_root,)) as pool:
        tasks = enumerate(entries)
        for done, (std_id, feature, count) in enumerate(pool.imap_unordered(coarse_worker, tasks, chunksize=32), 1):
            features[std_id] = feature
            counts[std_id] = count
            if done % 5000 == 0 or done == len(entries):
                print(json.dumps({"phase": "coarse_bank", "done": done, "total": len(entries), "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
    np.save(args.coarse, features)
    np.save(args.counts, counts)
    args.coarse.with_suffix(".index.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": "coarse_complete", "rows": len(entries), "elapsed_s": time.monotonic() - started}), flush=True)


def init_worker(rows, std_lookup, std_root, orientation_penalty_px):
    global ROWS, STD_LOOKUP, STD_ROOT, ORIENTATION_PENALTY_PX
    ROWS = rows
    STD_LOOKUP = std_lookup
    STD_ROOT = std_root
    ORIENTATION_PENALTY_PX = orientation_penalty_px


def load_gt_fields(row_id, rows):
    image = cv2.imread(rows[row_id]["image_path"], cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(rows[row_id]["image_path"])
    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    fields, reason, _ = build_fields(image)
    if reason:
        raise ValueError(f"GT geometry rejected for row {row_id}: {reason}")
    return fields


def gt_shape(row_id):
    fields = load_gt_fields(row_id, ROWS)
    return prepare_shape(fields[1] > 0.5, fields[2], fields[3])


def prototype_worker(task):
    key, query_ids, prototype_ids = task
    prototypes = [(row_id, gt_shape(row_id)) for row_id in prototype_ids]
    results = []
    for query_id in query_ids:
        query = gt_shape(query_id)
        row = ROWS[query_id]
        distances = []
        for prototype_id, prototype in prototypes:
            if prototype_id == query_id or ROWS[prototype_id]["work_id"] == row["work_id"]:
                continue
            metrics = compare_ready(query, prototype, ORIENTATION_PENALTY_PX)
            distances.append((metrics["adjusted_directional"], metrics["chamfer_symmetric"], prototype_id))
        if not distances:
            results.append({"row_id": query_id, "prototype_count": 0})
            continue
        distances.sort()
        values = [item[0] for item in distances]
        best = distances[0]
        results.append({
            "row_id": query_id,
            "prototype_count": len(distances),
            "prototype_min_adjusted": best[0],
            "prototype_median_adjusted": float(np.median(values)),
            "prototype_min_chamfer": best[1],
            "prototype_best_row_id": best[2],
            "prototype_best_img_id": ROWS[best[2]]["img_id"],
        })
    return results


def candidate_worker(task):
    std_id, pairs = task
    entry = STD_LOOKUP[std_id]
    image = cv2.imread(str(STD_ROOT / entry["path"]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(STD_ROOT / entry["path"])
    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    fields, reason, _ = build_fields(1.0 - image)
    if reason:
        raise ValueError(f"STD geometry rejected for {std_id}: {reason}")
    std_shape = prepare_shape(fields[1] > 0.5, fields[2], fields[3])
    results = []
    for row_id, rank in pairs:
        metrics = compare_ready(gt_shape(row_id), std_shape, ORIENTATION_PENALTY_PX)
        results.append({
            "row_id": row_id,
            "candidate_rank": rank,
            "candidate_std_id": std_id,
            "candidate_character": entry["character"],
            "candidate_path": entry["path"],
            "candidate_source": entry["source"],
            "candidate_directional": metrics["directional_symmetric"],
            "candidate_adjusted": metrics["adjusted_directional"],
            "candidate_complexity": metrics["complexity"],
            "candidate_chamfer": metrics["chamfer_symmetric"],
            "candidate_iou": metrics["skeleton_iou"],
        })
    return results


def select_prototypes(records, limit):
    chosen = []
    seen_works = set()
    seen_writers = set()
    seen_sources = set()
    for record in sorted(records, key=lambda row: float(row["adjusted_directional"])):
        if record["work_id"] in seen_works:
            continue
        if len(chosen) >= 4 and record["calligrapher"] in seen_writers and record["source"] in seen_sources:
            continue
        chosen.append(record)
        seen_works.add(record["work_id"])
        seen_writers.add(record["calligrapher"])
        seen_sources.add(record["source"])
        if len(chosen) == limit:
            break
    return [int(record["row_id"]) for record in chosen]


def retrieve_candidates(selected, entries, coarse, counts, rows, allowed_characters, topk, candidate_k):
    by_script = defaultdict(list)
    for std_id, entry in enumerate(entries):
        if entry["character"] in allowed_characters:
            by_script[int(entry["script_id"])].append(std_id)
    queries_by_script = defaultdict(list)
    for record in selected:
        queries_by_script[int(record["script_id"])].append(record)
    candidates = {}
    for script_id, query_rows in queries_by_script.items():
        std_ids = np.asarray(by_script[script_id], dtype=np.int64)
        std_features = coarse[std_ids].astype(np.float32)
        mean = std_features.mean(axis=0)
        centered = std_features - mean
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        _, eigenvectors = np.linalg.eigh(covariance)
        components = eigenvectors[:, -32:]
        std_projected = centered @ components
        std_norm = np.square(std_projected).sum(axis=1)
        for batch_start in range(0, len(query_rows), 256):
            batch = query_rows[batch_start:batch_start + 256]
            query_features = np.stack([
                coarse_feature(load_gt_fields(int(record["row_id"]), rows)[1] > 0.5)[0] for record in batch
            ]).astype(np.float32)
            query_projected = (query_features - mean) @ components
            query_norm = np.square(query_projected).sum(axis=1)
            distances = query_norm[:, None] + std_norm[None, :] - 2.0 * query_projected @ std_projected.T
            take = min(topk, len(std_ids))
            nearest = np.argpartition(distances, take - 1, axis=1)[:, :take]
            for index, record in enumerate(batch):
                ordered = sorted(nearest[index], key=lambda std_index: distances[index, std_index])
                picked = []
                query_count = int(record["gt_skeleton_pixels"])
                for std_index in ordered:
                    std_id = int(std_ids[std_index])
                    if entries[std_id]["character"] == record["character"]:
                        continue
                    ratio = (query_count + 1) / (int(counts[std_id]) + 1)
                    if ratio < 0.5 or ratio > 2.0:
                        continue
                    picked.append((std_id, float(distances[index, std_index])))
                    if len(picked) == candidate_k:
                        break
                candidates[int(record["row_id"])] = picked
    return candidates


def review(args):
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline_path = args.baseline / "baseline_structure.csv"
    baseline = read_csv(baseline_path)
    master = read_csv(args.master)
    for record in baseline:
        source = master[int(record["row_id"])]
        record["work_id"] = source["source_group_id"]
        record["source_group_id"] = source["source_group_id"]
    selected = [
        record for record in sorted(baseline, key=lambda row: float(row["adjusted_directional"]), reverse=True)
        if int(record["script_id"]) != args.exclude_script
    ][:args.limit]
    selected_ids = {int(record["row_id"]) for record in selected}
    groups = defaultdict(list)
    for record in baseline:
        groups[(int(record["script_id"]), record["character"])].append(record)
    prototype_tasks = []
    for key, records in groups.items():
        query_ids = [int(record["row_id"]) for record in records if int(record["row_id"]) in selected_ids]
        if not query_ids:
            continue
        prototype_ids = select_prototypes(records, args.prototypes)
        prototype_tasks.append((key, query_ids, prototype_ids))

    rows = read_csv(args.train)
    for row, source in zip(rows, master, strict=True):
        if row["img_id"] != source["img_id"]:
            raise ValueError(f"Row identity mismatch at {row['img_id']} vs {source['img_id']}")
        row["work_id"] = source["source_group_id"]
        row["source_group_id"] = source["source_group_id"]
    entries = read_csv(args.std_root / "index.csv")
    std_lookup = {std_id: entry for std_id, entry in enumerate(entries)}
    worker_args = (rows, std_lookup, args.std_root, args.orientation_penalty_px)
    prototype_results = []
    with mp.get_context("fork").Pool(args.workers, initializer=init_worker, initargs=worker_args) as pool:
        for done, result in enumerate(pool.imap_unordered(prototype_worker, prototype_tasks, chunksize=1), 1):
            prototype_results.extend(result)
            if done % 100 == 0 or done == len(prototype_tasks):
                print(json.dumps({"phase": "prototypes", "groups_done": done, "groups_total": len(prototype_tasks), "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
    prototype_by_row = {record["row_id"]: record for record in prototype_results}

    allowed_characters = {record["character"] for record in baseline}
    for record in baseline:
        allowed_characters.update(filter(None, record["source_aliases"].split("|")))
    coarse = np.load(args.coarse, mmap_mode="r")
    counts = np.load(args.counts, mmap_mode="r")
    candidates = retrieve_candidates(selected, entries, coarse, counts, rows, allowed_characters, args.coarse_topk, args.candidate_k)
    candidate_tasks = defaultdict(list)
    for row_id, picked in candidates.items():
        for rank, (std_id, _) in enumerate(picked, 1):
            candidate_tasks[std_id].append((row_id, rank))
    candidate_results = []
    tasks = list(candidate_tasks.items())
    with mp.get_context("fork").Pool(args.workers, initializer=init_worker, initargs=worker_args) as pool:
        for done, result in enumerate(pool.imap_unordered(candidate_worker, tasks, chunksize=1), 1):
            candidate_results.extend(result)
            if done % 100 == 0 or done == len(tasks):
                print(json.dumps({"phase": "candidates", "std_done": done, "std_total": len(tasks), "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
    candidates_by_row = defaultdict(list)
    for record in candidate_results:
        candidates_by_row[record["row_id"]].append(record)

    output = []
    for record in selected:
        row_id = int(record["row_id"])
        merged = dict(record)
        merged.update(prototype_by_row[row_id])
        original = float(record["adjusted_directional"])
        alternatives = sorted(candidates_by_row[row_id], key=lambda row: row["candidate_adjusted"])
        if alternatives:
            best = alternatives[0]
            merged.update({
                "alternative_character": best["candidate_character"],
                "alternative_path": best["candidate_path"],
                "alternative_source": best["candidate_source"],
                "alternative_directional": best["candidate_directional"],
                "alternative_adjusted": best["candidate_adjusted"],
                "alternative_complexity": best["candidate_complexity"],
                "alternative_chamfer": best["candidate_chamfer"],
                "alternative_iou": best["candidate_iou"],
                "alternative_margin": original - best["candidate_adjusted"],
                "alternative_candidates": json.dumps(alternatives, ensure_ascii=False),
            })
        else:
            merged.update({"alternative_margin": -1.0, "alternative_candidates": "[]"})
        if merged["prototype_count"]:
            merged["prototype_gain"] = original - merged["prototype_min_adjusted"]
        else:
            merged["prototype_gain"] = -1.0
        output.append(merged)
    output.sort(key=lambda row: (row["alternative_margin"], float(row["directional_symmetric"])), reverse=True)
    fields = list(dict.fromkeys(key for record in output for key in record))
    with (args.out / "review_structure.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    margins = np.asarray([row["alternative_margin"] for row in output])
    summary = {
        "selected": len(output),
        "with_prototypes": sum(row["prototype_count"] > 0 for row in output),
        "alternative_better": int((margins > 0).sum()),
        "alternative_margin_quantiles": {
            "p01": float(np.quantile(margins, 0.01)),
            "p10": float(np.quantile(margins, 0.10)),
            "p50": float(np.quantile(margins, 0.50)),
            "p90": float(np.quantile(margins, 0.90)),
            "p99": float(np.quantile(margins, 0.99)),
        },
        "baseline_sha256": sha256(baseline_path),
        "coarse_sha256": sha256(args.coarse),
        "std_index_sha256": sha256(args.std_root / "index.csv"),
        "elapsed_s": time.monotonic() - started,
    }
    (args.out / "review_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": "review_complete", **summary}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("coarse", "review", "all"), default="all")
    parser.add_argument("--train", type=Path, default=Path("runs/pred_bias_1212/raw_binary_v2/train_corrected.csv"))
    parser.add_argument("--master", type=Path, default=Path("data_audit/manifests/master.csv"))
    parser.add_argument("--std-root", type=Path, default=Path("/root/Workspace/DiT-serving-S4/assets/serving/std_bbox64_cjk_v2"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/pred_bias_1212/structure_audit"))
    parser.add_argument("--coarse", type=Path, default=Path("runs/pred_bias_1212/structure_audit/std_coarse_online.npy"))
    parser.add_argument("--counts", type=Path, default=Path("runs/pred_bias_1212/structure_audit/std_counts_online.npy"))
    parser.add_argument("--out", type=Path, default=Path("runs/pred_bias_1212/structure_audit_review"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--exclude-script", type=int, default=8)
    parser.add_argument("--prototypes", type=int, default=8)
    parser.add_argument("--candidate-k", type=int, default=5)
    parser.add_argument("--coarse-topk", type=int, default=96)
    parser.add_argument("--orientation-penalty-px", type=float, default=8.0)
    args = parser.parse_args()
    if args.stage in ("coarse", "all"):
        build_coarse(args)
    if args.stage in ("review", "all"):
        review(args)


if __name__ == "__main__":
    main()
