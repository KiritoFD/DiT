#!/usr/bin/env python3
"""P5: conservative final-image metrics, exact dedup candidates and reviewable tiers."""
import csv
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path("/root/Workspace/DiT")
AUDIT = ROOT / "data_audit"
MASTER = AUDIT / "manifests/master.csv"
SOURCE_CSV = ROOT / "assets/flux-full/train.csv"
FEATURES = AUDIT / "quality_statistics/p1_features.npz"
CLEAN = AUDIT / "cleaned_images"
EVAL = ROOT / "assets/remote96_eval_20261121/eval/eval_test200.csv"
WORKERS = 16
K3 = np.ones((3, 3), np.uint8)
SOBEL_X = np.asarray([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 8


def dhash(gray, mask):
    ys, xs = np.where(mask)
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if ys.size >= 16 else gray
    small = cv2.resize(crop, (9, 8), interpolation=cv2.INTER_AREA)
    value = 0
    for bit in (small[:, 1:] > small[:, :-1]).flat:
        value = (value << 1) | int(bit)
    return value


def normalized(mask):
    ys, xs = np.where(mask)
    if ys.size < 8:
        return np.zeros((64, 64), np.uint8)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    nh, nw = max(1, round(h * 56 / max(h, w))), max(1, round(w * 56 / max(h, w)))
    resized = cv2.resize(crop.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((64, 64), np.uint8)
    y, x = (64 - nh) // 2, (64 - nw) // 2
    out[y:y + nh, x:x + nw] = resized > 0
    return out


def structural_metrics(task):
    i, path, std_path = task
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    h, w = gray.shape
    mask = gray < 180
    ink = mask.astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    tiny = float((st[1:, cv2.CC_STAT_AREA] < 25).sum()) if n > 1 else 0.0
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, K3)
    burr = float(np.bitwise_xor(ink, opened).sum() / (ink.sum() + 1))
    nbg, labels, bgst, _ = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    holes = 0.0
    if nbg > 1:
        border_labels = set(labels[0].tolist() + labels[-1].tolist() + labels[:, 0].tolist() + labels[:, -1].tolist())
        holes = float(sum(3 <= bgst[j, cv2.CC_STAT_AREA] <= 80 for j in range(1, nbg) if j not in border_labels))
    std = cv2.imread(std_path, cv2.IMREAD_GRAYSCALE)
    if std is None:
        raise FileNotFoundError(std_path)
    sm = std < 128 if np.concatenate((std[0], std[-1], std[:, 0], std[:, -1])).mean() > 128 else std > 128
    a, b = normalized(mask), normalized(sm)
    dice = float(2 * (a & b).sum() / (a.sum() + b.sum() + 1))
    return i, (tiny, holes, burr, dice), dhash(gray, mask)


def gpu_final_metrics(rows, features, columns):
    import torch.nn.functional as F

    assert torch.cuda.is_available(), "3090 CUDA is required for P5 screening"
    device = torch.device("cuda")
    kx = torch.as_tensor(SOBEL_X, device=device).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    border = torch.zeros((1, 1, 256, 256), dtype=torch.bool, device=device)
    border[:, :, :4] = border[:, :, -4:] = True
    border[:, :, :, :4] = border[:, :, :, -4:] = True
    yy = torch.arange(256, device=device).view(1, 1, 256, 1)
    xx = torch.arange(256, device=device).view(1, 1, 1, 256)
    coords_y = yy.expand(1, 1, 256, 256)
    coords_x = xx.expand_as(coords_y)
    edge_count = 2048
    batch_size = 128

    def load(row):
        image = cv2.imread(str(CLEAN / f"{row['img_id']}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (256, 256):
            raise ValueError(f"Expected 256x256 image: {row['img_id']}")
        return image

    with ThreadPoolExecutor(max_workers=WORKERS) as pool, torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            images = np.stack(list(pool.map(load, batch)))
            gray = torch.from_numpy(images).to(device=device, dtype=torch.float32).unsqueeze(1)
            mask = gray < 180
            ink = mask.sum((1, 2, 3)).float() / (256 * 256)
            border_mean = (gray * border).sum((1, 2, 3)) / border.sum()
            any_ink = mask.flatten(1).any(1)
            top = torch.where(mask, coords_y, 256).flatten(1).amin(1)
            left = torch.where(mask, coords_x, 256).flatten(1).amin(1)
            bottom = torch.where(mask, 255 - coords_y, 256).flatten(1).amin(1)
            right = torch.where(mask, 255 - coords_x, 256).flatten(1).amin(1)
            margin = torch.where(any_ink, torch.stack((top, left, bottom, right)).amin(0), 128).float()
            ink_f = mask.float()
            dilated = F.max_pool2d(ink_f, 3, stride=1, padding=1)
            eroded = -F.max_pool2d(-ink_f, 3, stride=1, padding=1)
            edge = dilated > eroded
            gx = F.conv2d(gray, kx, padding=1)
            gy = F.conv2d(gray, ky, padding=1)
            magnitude = torch.sqrt(gx.square() + gy.square())
            bins = magnitude[:, 0].round().long().clamp_(0, 2047)
            hist = torch.zeros((len(batch), edge_count), device=device, dtype=torch.int32)
            hist.scatter_add_(1, bins.flatten(1), edge[:, 0].flatten(1).to(torch.int32))
            cumulative = hist.cumsum(1)
            target = (edge[:, 0].flatten(1).sum(1, keepdim=True).float() * 0.95).ceil().to(torch.int32)
            grad_bin = (cumulative >= target).to(torch.int32).argmax(1).float()
            grad_p95 = grad_bin * (2048 / 2047)
            batch_features = torch.stack((border_mean, ink, margin, grad_p95)).T.cpu().numpy()
            for offset, values in enumerate(batch_features):
                idx = start + offset
                for name, value in zip(("border_mean", "ink_ratio_bin", "margin_min", "grad_p95"), values):
                    features[idx, columns[name]] = value
            if start % (batch_size * 128) == 0 or start + len(batch) == len(rows):
                print(f"[P5 CUDA] screened {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)


def hamming(a, b):
    return (a ^ b).bit_count()


def main():
    started = time.time()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with open(MASTER, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0]) + [
            "duplicate_of", "eval200_near_duplicate_candidate", "tier_reason",
            "calligrapher_id", "character", "character_id", "image_path",
        ]
    with open(SOURCE_CSV, encoding="utf-8-sig", newline="") as f:
        source_rows = {r["img_id"]: r for r in csv.DictReader(f)}
    assert len(source_rows) == len(rows)
    assert set(source_rows) == {r["img_id"] for r in rows}
    source_fields = list(next(iter(source_rows.values())))
    fields = list(dict.fromkeys(fields + source_fields))
    data = np.load(FEATURES, allow_pickle=False)
    fmat = data["features"].copy()
    names = [str(x) for x in data["metric_names"]]
    col = {name: i for i, name in enumerate(names)}
    slot_stats = json.loads((AUDIT / "quality_statistics/p1_slot_stats.json").read_text(encoding="utf-8"))
    final_hash = data["dhash_clean"].copy()
    restored = [i for i, r in enumerate(rows) if r["repair_history"].startswith("restored_from_raw")]
    print(f"[P5 CUDA] screening final-image features for all {len(rows)} rows", flush=True)
    gpu_final_metrics(rows, fmat, col)
    print(f"[P5 CPU] structural features for {len(restored)} restored rows", flush=True)
    tasks = [(i, str(CLEAN / f"{rows[i]['img_id']}.png"), rows[i]["std_glyph_path"]) for i in restored]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, values, image_hash in pool.map(structural_metrics, tasks):
            final_hash[i] = image_hash
            for name, value in zip(("cc_tiny_25", "small_hole_count", "burr_ratio", "std_dice_64"), values):
                fmat[i, col[name]] = value

    eval_hashes = defaultdict(list)
    with open(EVAL, encoding="utf-8-sig", newline="") as f:
        eval_rows = list(csv.DictReader(f))
    for r in eval_rows:
        path = Path(r["image_path"])
        path = path if path.is_absolute() else ROOT / path
        if not path.exists():
            raise FileNotFoundError(path)
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1])).mean()
        if border < 128:
            gray = 255 - gray
        eval_hashes[r["character"]].append((r["img_id"], dhash(gray, gray < 180)))

    near_eval = np.zeros(len(rows), bool)
    exact_buckets = defaultdict(list)
    restored_set = set(restored)
    for i, r in enumerate(rows):
        hf = int(final_hash[i])
        hr = int(data["dhash_raw"][i])
        near_eval[i] = any(hamming(hf, eh) <= 5 or hamming(hr, eh) <= 5 for _, eh in eval_hashes[r["character_literal"]])
        exact_buckets[(r["slot_name"], r["character_literal"], hf)].append(i)

    duplicates = {}
    for candidates in exact_buckets.values():
        if len(candidates) < 2:
            continue
        if not any(i in restored_set for i in candidates):
            # P0 SHA audit found zero exact duplicate source pixels in this cohort.
            continue
        representatives = []
        for i in candidates:
            im = cv2.imread(str(CLEAN / f"{rows[i]['img_id']}.png"), cv2.IMREAD_UNCHANGED)
            if im is None:
                raise FileNotFoundError(rows[i]["cleaned_path"])
            prior = next((j for j, arr in representatives if np.array_equal(im, arr)), None)
            if prior is None:
                representatives.append((i, im))
            else:
                duplicates[i] = prior

    risky = {
        "F_NEAR_BLANK", "F_UNDER_INK", "F_OVER_INK_SLOT", "F_HEAVY_INK_50", "F_BORDER_TRUNC",
        "F_EDGE_ARTIFACT", "F_COLOR_TINT", "F_BORDER_GRAY", "F_BG_NOISE", "F_STD_MISMATCH_CAND",
        "F_JDJ_MULTI_CHAR", "F_FRAGMENTED", "F_INTERNAL_HOLES", "F_STROKE_GAP", "F_BURR_JAGGED",
        "F_KLEIN_INK_LOSS", "F_KLEIN_HALLUC", "F_KLEIN_LOW_IOU", "F_KLEIN_THIN", "F_KLEIN_BLOAT",
    }
    tier_counts, slot_counts = Counter(), defaultdict(Counter)
    for i, r in enumerate(rows):
        flags = {x for x in r["quality_flags"].split(";") if x}
        action = r["repair_history"].split(":", 1)[0]
        ink = fmat[i, col["ink_ratio_bin"]]
        if action == "unrecoverable_klein_corrupt":
            tier, reason = "Reject", "p3_algorithm_flag_unrecoverable_requires_review"
        elif i in duplicates:
            tier, reason = "Bronze", f"pixel_identical_to:{rows[duplicates[i]]['img_id']}"
        else:
            if action == "restored_from_raw":
                flags -= {
                    "F_KLEIN_INK_LOSS", "F_KLEIN_HALLUC", "F_KLEIN_LOW_IOU", "F_KLEIN_THIN",
                    "F_NEAR_BLANK", "F_UNDER_INK", "F_OVER_INK_SLOT", "F_HEAVY_INK_50",
                    "F_BORDER_GRAY", "F_BORDER_TRUNC", "F_EDGE_ARTIFACT", "F_FRAGMENTED",
                    "F_INTERNAL_HOLES", "F_BURR_JAGGED", "F_BLUR_SOFT", "F_STD_MISMATCH_CAND",
                }
                slot_metrics = slot_stats[r["slot_name"]]["metrics"]
                ink_p1 = slot_metrics["ink_ratio_bin"]["p1"]
                if ink < 0.015:
                    flags.add("F_NEAR_BLANK")
                elif ink < max(0.03, ink_p1 * 0.7):
                    flags.add("F_UNDER_INK")
                if ink > 0.50:
                    flags.add("F_HEAVY_INK_50")
                elif ink > max(0.38, slot_metrics["ink_ratio_bin"]["p99"]):
                    flags.add("F_OVER_INK_SLOT")
                if fmat[i, col["border_mean"]] < 235:
                    flags.add("F_BORDER_GRAY")
                if fmat[i, col["margin_min"]] < 2:
                    flags.add("F_BORDER_TRUNC")
                if fmat[i, col["cc_tiny_25"]] >= 8:
                    flags.add("F_FRAGMENTED")
                if fmat[i, col["small_hole_count"]] >= 6:
                    flags.add("F_INTERNAL_HOLES")
                if fmat[i, col["burr_ratio"]] > max(0.28, slot_metrics["burr_ratio"]["p99"]):
                    flags.add("F_BURR_JAGGED")
                if fmat[i, col["grad_p95"]] < min(280.0, slot_metrics["grad_p95"]["p1"]):
                    flags.add("F_BLUR_SOFT")
                if fmat[i, col["std_dice_64"]] < max(0.12, slot_metrics["std_dice_64"]["p1"]):
                    flags.add("F_STD_MISMATCH_CAND")
            if r["dataset_group"] == "flux":
                flags.add("SOURCE_WORK_UNKNOWN")
            if max(fmat[i, col["raw_w"]], fmat[i, col["raw_h"]]) < 80:
                flags.add("RAW_SOURCE_LOW_RES")
            if action in {"restore_rejected_qc", "restore_failed_keep_orig"}:
                flags.add("RAW_RESTORE_UNCERTAIN")
            issues = sorted(flags & risky)
            if "SOURCE_WORK_UNKNOWN" in flags:
                issues.append("SOURCE_WORK_UNKNOWN")
            if "RAW_SOURCE_LOW_RES" in flags:
                issues.append("RAW_SOURCE_LOW_RES")
            if "RAW_RESTORE_UNCERTAIN" in flags:
                issues.append("RAW_RESTORE_UNCERTAIN")
            if fmat[i, col["border_mean"]] < 220 or ink > 0.52:
                issues.append("FINAL_IMAGE_REVIEW_REQUIRED")
            if issues:
                tier, reason = "Bronze", ";".join(issues)
            else:
                tier, reason = "Silver", "conservative_automated_quality_screen_pass"
        r["quality_tier"] = tier
        r["quality_flags"] = ";".join(sorted(flags))
        r["duplicate_of"] = rows[duplicates[i]]["img_id"] if i in duplicates else ""
        r["eval200_near_duplicate_candidate"] = int(near_eval[i])
        r["tier_reason"] = reason
        source = source_rows[r["img_id"]]
        assert r["script_id"] == source["script_id"] and r["character_literal"] == source["character"]
        r.update(source)
        r["calligrapher_id"] = source["calligrapher_id"]
        r["character"] = source["character"]
        r["character_id"] = source["character_id"]
        r["image_path"] = str(CLEAN / f"{r['img_id']}.png")
        tier_counts[tier] += 1
        slot_counts[r["slot_name"]][tier] += 1

    out = AUDIT / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    for tier in ("Gold", "Silver", "Bronze", "Reject"):
        chosen = [r for r in rows if r["quality_tier"] == tier]
        temp_path = out / f"{tier.lower()}.csv.tmp"
        with open(temp_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(chosen)
        os.replace(temp_path, out / f"{tier.lower()}.csv")
    clean_rows = [r for r in rows if r["quality_tier"] in {"Gold", "Silver"}]
    clean_tmp = out / "clean.csv.tmp"
    with open(clean_tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(clean_rows)
    os.replace(clean_tmp, out / "clean.csv")
    review_fields = ["img_id", "slot_name", "character_literal", "source_dataset", "source_work", "quality_flags", "repair_history", "exact_duplicate_of", "eval200_near_duplicate_candidate", "quality_tier", "tier_reason", "final_path"]
    review_tmp = out / "p5_review_queue.csv.tmp"
    with open(review_tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=review_fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            if r["quality_tier"] in {"Bronze", "Reject"} or r["eval200_near_duplicate_candidate"]:
                writer.writerow({
                    "img_id": r["img_id"], "slot_name": r["slot_name"], "character_literal": r["character_literal"],
                    "source_dataset": r["source_dataset"], "source_work": r["source_work"], "quality_flags": r["quality_flags"],
                    "repair_history": r["repair_history"], "exact_duplicate_of": r["duplicate_of"],
                    "eval200_near_duplicate_candidate": r["eval200_near_duplicate_candidate"],
                    "quality_tier": r["quality_tier"], "tier_reason": r["tier_reason"],
                    "final_path": str(CLEAN / f"{r['img_id']}.png"),
                })
    os.replace(review_tmp, out / "p5_review_queue.csv")
    with open(AUDIT / "repair_logs/p3_all_actions.csv", "w", encoding="utf-8", newline="") as f:
        action_fields = ["img_id", "slot_name", "character_literal", "quality_flags", "repair_history", "cleaned_path", "final_path"]
        writer = csv.DictWriter(f, fieldnames=action_fields)
        writer.writeheader()
        writer.writerows({**{key: row[key] for key in action_fields[:-1]},
                          "final_path": str(CLEAN / f"{row['img_id']}.png")} for row in rows)
    stats = AUDIT / "quality_statistics"
    with open(stats / "p5_final_features.npz.tmp", "wb") as f:
        np.savez_compressed(f, features=fmat, metric_names=data["metric_names"], img_ids=data["img_ids"], dhash_final=final_hash)
    os.replace(stats / "p5_final_features.npz.tmp", stats / "p5_final_features.npz")
    summary = {
        "total": len(rows), "tier_counts": dict(tier_counts), "gold_rows": 0,
        "gold_policy": "none assigned: no per-image human glyph and brush adjudication is recorded",
        "clean_rows": len(clean_rows), "exact_pixel_duplicate_exclusions": len(duplicates),
        "eval200_perceptual_candidates": int(near_eval.sum()),
        "eval200_near_match_policy": "candidate review flag only; it does not alter tier because writer/script provenance cannot be safely resolved",
        "eval200_identity_overlap": sum(int(r["eval200_id_overlap"]) for r in rows),
        "source_work_identity": "unverified for all 11,214 legacy flux rows with unknown works",
        "training_csv_fields_preserved": source_fields,
        "work_level_split_passed": False,
        "slot_tier_counts": {s: dict(v) for s, v in slot_counts.items()},
        "accelerated_by": "RTX 3090 CUDA batched final-image feature screening; CPU image decode and structural/source metadata checks",
        "elapsed_sec": round(time.time() - started, 2),
    }
    with open(stats / "p5_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
