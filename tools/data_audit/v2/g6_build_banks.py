"""Build Gold StrokeBank and VLM-adjudicated DefectBank assets."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

DIRECTIONS = ("horizontal", "diag_up", "vertical", "diag_down", "mixed")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-root", type=Path, default=Path("/root/Workspace/DiT/data_audit"))
    p.add_argument("--v2-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2"))
    p.add_argument("--scales", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--max-per-image", type=int, default=3)
    p.add_argument("--max-total", type=int, default=200000)
    p.add_argument("--shard-patches", type=int, default=4096)
    return p.parse_args()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def crop_patch(gray, cx, cy, scale):
    half = scale // 2
    padded = cv2.copyMakeBorder(gray, half, half, half, half, cv2.BORDER_CONSTANT, value=255)
    return padded[cy:cy + scale, cx:cx + scale]


def patch_centers(gray, scale, limit):
    mask = (gray < 180).astype(np.uint8)
    if int(mask.sum()) < 8:
        return []
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    k = max(3, (scale // 2) | 1)
    peak = cv2.dilate(dist, np.ones((k, k), np.uint8))
    py, px = np.where((dist >= peak - 1e-6) & (dist >= 1.0))
    candidates = [(int(x), int(y), float(dist[y, x])) for x, y in zip(px, py)]
    if scale <= 16:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        threshold = float(np.percentile(mag[mask > 0], 80))
        ey, ex = np.where((mag >= threshold) & (mask > 0))
        edge_candidates = [(int(x), int(y), float(mag[y, x])) for x, y in zip(ex, ey)]
        if scale == 8:
            candidates = edge_candidates
        else:
            candidates.extend((x, y, float(dist[y, x]) + 2.0 * edge_score / max(float(mag.max()), 1e-6)) for x, y, edge_score in edge_candidates)
    candidates.sort(key=lambda item: item[2], reverse=True)
    centers = []
    min_gap = max(2, scale // 2)
    for x, y, _ in candidates:
        if all((x - px) ** 2 + (y - py) ** 2 >= min_gap ** 2 for px, py in centers):
            centers.append((x, y))
            if len(centers) >= limit:
                break
    return centers


def describe_patch(patch, dist_patch):
    mask = patch < 180
    ink_ratio = float(mask.mean())
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    orientation = (np.arctan2(gy, gx) % np.pi) * (8.0 / np.pi)
    bins = np.floor(orientation).astype(np.int32) % 8
    hist = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=8)
    total = float(hist.sum())
    if total < 1e-6:
        direction = "mixed"
        concentration = 0.0
    else:
        dominant = int(hist.argmax())
        concentration = float(hist[dominant] / total)
        direction = DIRECTIONS[dominant % 4] if concentration >= 0.35 else "mixed"
    widths = dist_patch[mask & (dist_patch > 0)]
    width = float(2.0 * np.median(widths)) if widths.size else 0.0
    if ink_ratio < 0.25:
        structure = "drybrush"
    elif direction == "mixed":
        structure = "turn"
    elif ink_ratio > 0.75:
        structure = "solid"
    else:
        structure = "stroke"
    return direction, width, structure, ink_ratio


def write_stroke_shard(path, payload):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(
            f,
            patches=np.stack(payload["patches"]).astype(np.uint8),
            img_id=np.asarray(payload["img_id"], dtype="U32"),
            writer=np.asarray(payload["writer"], dtype="U8"),
            script=np.asarray(payload["script"], dtype="U4"),
            character=np.asarray(payload["character"], dtype="U8"),
            direction=np.asarray(payload["direction"], dtype="U16"),
            width_px=np.asarray(payload["width_px"], dtype=np.float32),
            structure=np.asarray(payload["structure"], dtype="U16"),
            ink_ratio=np.asarray(payload["ink_ratio"], dtype=np.float32),
        )
    os.replace(tmp, path)


def build_stroke_bank(args):
    gold_path = args.audit_root / "manifests_v2/gold.csv"
    rows = read_csv(gold_path)
    out = args.audit_root / "stroke_bank"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"gold_rows": len(rows), "scales": {}, "total_patches": 0}
    for scale in args.scales:
        scale_dir = out / f"s{scale}"
        scale_dir.mkdir(parents=True, exist_ok=True)
        payload = {k: [] for k in ("patches", "img_id", "writer", "script", "character", "direction", "width_px", "structure", "ink_ratio")}
        index_rows = []
        direction_counts = Counter()
        structure_counts = Counter()
        shard = 0
        total = 0

        def flush():
            nonlocal shard, payload, index_rows
            if not payload["patches"]:
                return
            path = scale_dir / f"shard_{shard:05d}.npz"
            write_stroke_shard(path, payload)
            for local_i, img_id in enumerate(payload["img_id"]):
                index_rows.append({
                    "scale": scale, "shard": path.name, "row": local_i, "img_id": img_id,
                    "writer": payload["writer"][local_i], "script": payload["script"][local_i],
                    "character": payload["character"][local_i], "direction": payload["direction"][local_i],
                    "width_px": payload["width_px"][local_i], "structure": payload["structure"][local_i],
                    "ink_ratio": payload["ink_ratio"][local_i],
                })
            shard += 1
            payload = {k: [] for k in payload}

        for row in rows:
            gray = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
            assert gray is not None and gray.shape == (256, 256), row["image_path"]
            dist = cv2.distanceTransform((gray < 180).astype(np.uint8), cv2.DIST_L2, 5)
            centers = patch_centers(gray, scale, args.max_per_image)
            for cx, cy in centers:
                patch = crop_patch(gray, cx, cy, scale)
                dist_patch = crop_patch((dist * 100).clip(0, 255).astype(np.uint8), cx, cy, scale).astype(np.float32) / 100.0
                direction, width, structure, ink_ratio = describe_patch(patch, dist_patch)
                if not 0.02 <= ink_ratio <= (1.0 if scale <= 16 else 0.98):
                    continue
                payload["patches"].append(patch)
                payload["img_id"].append(row["img_id"])
                payload["writer"].append(row["calligrapher"])
                payload["script"].append(row["script"])
                payload["character"].append(row["character"])
                payload["direction"].append(direction)
                payload["width_px"].append(width)
                payload["structure"].append(structure)
                payload["ink_ratio"].append(ink_ratio)
                direction_counts[direction] += 1
                structure_counts[structure] += 1
                total += 1
                if len(payload["patches"]) >= args.shard_patches:
                    flush()
                if total >= args.max_total:
                    break
            if total >= args.max_total:
                break
        flush()
        index_path = scale_dir / "index.csv"
        tmp = index_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(index_rows[0]) if index_rows else ["scale"])
            writer.writeheader()
            writer.writerows(index_rows)
        os.replace(tmp, index_path)
        summary["scales"][str(scale)] = {
            "patches": total, "shards": shard,
            "direction_counts": dict(direction_counts), "structure_counts": dict(structure_counts),
        }
        summary["total_patches"] += total
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def build_defect_bank(args):
    rows = read_csv(args.audit_root / "manifests_v2/master_v2.csv")
    z = np.load(args.v2_dir / "g3_vlm_trio_full.npz", allow_pickle=False)
    winners = {int(i): int(w) for i, w in zip(z["row_idx"], z["w_pred"])}
    out = args.audit_root / "defect_bank"
    patch_dir = out / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    index = []
    counts = Counter()
    for row_idx, row in enumerate(rows):
        img_id = row["img_id"]
        winner = winners.get(row_idx, 0)
        if winner not in {1, 2, 4}:
            continue
        final_path = args.audit_root / "cleaned_images" / f"{img_id}.png"
        restored_path = args.v2_dir / "restored_v2_candidates" / f"{img_id}.png"
        final = cv2.imread(str(final_path), cv2.IMREAD_GRAYSCALE)
        restored = cv2.imread(str(restored_path), cv2.IMREAD_GRAYSCALE)
        assert final is not None and final.shape == (256, 256), final_path
        assert restored is not None and restored.shape == (256, 256), restored_path
        if winner == 1:
            defect, correct = final, restored
            defect_origin, correct_origin = "final_v1", "restoration_v2"
        elif winner == 2:
            defect, correct = restored, final
            defect_origin, correct_origin = "restoration_v2", "final_v1"
        else:
            defect, correct = final, None
            defect_origin, correct_origin = "final_v1", ""
        if correct is None:
            cy, cx = np.unravel_index(np.argmax(cv2.GaussianBlur(255 - defect, (31, 31), 0)), defect.shape)
        else:
            diff = cv2.absdiff(defect, correct)
            cy, cx = np.unravel_index(np.argmax(cv2.GaussianBlur(diff, (31, 31), 0)), diff.shape)
        defect_patch = crop_patch(defect, int(cx), int(cy), 64)
        defect_name = f"{img_id}_defect.png"
        cv2.imwrite(str(patch_dir / defect_name), defect_patch)
        correct_name = ""
        if correct is not None:
            correct_patch = crop_patch(correct, int(cx), int(cy), 64)
            correct_name = f"{img_id}_correct.png"
            cv2.imwrite(str(patch_dir / correct_name), correct_patch)
        index.append({
            "img_id": img_id, "writer": row["calligrapher"], "script": row["script"],
            "character": row["character"], "quality_flags": row["v2_quality_flags"],
            "trio_winner": winner, "defect_origin": defect_origin, "correct_origin": correct_origin,
            "center_x": int(cx), "center_y": int(cy), "defect_patch": defect_name, "correct_patch": correct_name,
        })
        counts[str(winner)] += 1
    index_path = out / "index.csv"
    tmp = index_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(index[0]) if index else ["img_id"])
        writer.writeheader()
        writer.writerows(index)
    os.replace(tmp, index_path)
    summary = {"rows": len(index), "winner_counts": dict(counts), "paired_rows": sum(bool(r["correct_patch"]) for r in index)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    args = parse_args()
    build_stroke_bank(args)
    build_defect_bank(args)


if __name__ == "__main__":
    main()
