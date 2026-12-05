#!/usr/bin/env python3
"""P3/P4: Deterministic grayscale calligraphy restoration from raw scans + before/after verification.

Never uses generative models or harsh global binarization; preserves natural feibai & brush tone.
Reads:  data_audit/manifests/master.csv, data_audit/quality_statistics/p1_features.npz
Writes:
  - data_audit/cleaned_images/<img_id>.png (restored PNGs; symlinks for verified Klein keepers)
  - data_audit/repair_logs/p3_repair_log.csv
  - data_audit/repair_logs/p3_summary.json
  - data_audit/review_panels/p3_before_after_*.jpg
"""
import csv
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

AUDIT_ROOT = Path("/root/Workspace/DiT/data_audit")
MASTER_CSV = AUDIT_ROOT / "manifests/master.csv"
FEAT_NPZ = AUDIT_ROOT / "quality_statistics/p1_features.npz"
CLEAN_DIR = AUDIT_ROOT / "cleaned_images"
LOG_DIR = AUDIT_ROOT / "repair_logs"
WORKERS = 32

RESTORE_TRIGGER_FLAGS = {
    "F_INVERTED_POLARITY",
    "F_BORDER_GRAY",
    "F_COLOR_TINT",
    "F_BG_NOISE",
    "F_EDGE_ARTIFACT",
    "F_KLEIN_INK_LOSS",
    "F_KLEIN_HALLUC",
    "F_KLEIN_THIN",
    "F_KLEIN_LOW_IOU",
    "F_FRAGMENTED",
}

HARD_KLEIN_CORRUPT_FLAGS = {
    "F_KLEIN_INK_LOSS",
    "F_KLEIN_HALLUC",
    "F_KLEIN_LOW_IOU",
    "F_INVERTED_POLARITY",
}


def deterministic_clean_raw(raw_path: str):
    """Restore a clean 256x256 grayscale calligraphy image from raw_scan_path."""
    bgr = cv2.imread(raw_path, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        return None, "raw_unreadable"

    ops = []
    if bgr.ndim == 3:
        b, g, r = bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16), bgr[:, :, 2].astype(np.int16)
        # Suppress red seal stamps (R strongly exceeds G and B)
        red_mask = (r - g > 45) & (r - b > 45) & (r > 110)
        gray = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
        if red_mask.sum() > 15:
            bg_est = int(np.percentile(gray[~red_mask], 85)) if (~red_mask).any() else 250
            gray = gray.copy()
            gray[red_mask] = bg_est
            ops.append("red_seal_suppress")
    else:
        gray = bgr.copy()

    rh, rw = gray.shape
    bw = max(1, min(4, rh // 10, rw // 10))
    rb = np.zeros((rh, rw), dtype=bool)
    rb[:bw, :] = rb[-bw:, :] = rb[:, :bw] = rb[:, -bw:] = True
    if float(gray[rb].mean()) < 128.0:
        gray = 255 - gray
        ops.append("invert_polarity")

    # Smooth background illumination normalization if uneven
    small = cv2.resize(gray, (max(16, rw // 4), max(16, rh // 4)), interpolation=cv2.INTER_AREA)
    k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k_bg)
    bg_est = cv2.resize(bg_small, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if float(bg_est.std()) > 10.0:
        norm = np.clip((gray.astype(np.float32) / np.maximum(bg_est, 30.0)) * 255.0, 0, 255).astype(np.uint8)
        ops.append("bg_flatten")
    else:
        norm = gray

    # Soft paper-white clamping preserving feibai & brush gray gradations
    otsu_t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg_vals = norm[norm > max(otsu_t, 140)]
    ink_vals = norm[norm <= min(otsu_t, 180)]
    if bg_vals.size < 20 or ink_vals.size < 20:
        return None, "raw_no_contrast"
    p_bg = float(np.percentile(bg_vals, 55))
    p_ink = float(np.percentile(ink_vals, 15))
    hi = max(p_ink + 25.0, min(250.0, p_bg - 8.0))
    lo = max(0.0, p_ink - 5.0)
    stretched = np.clip((norm.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    ops.append("soft_tone_map")


    # Remove ONLY disconnected border artifacts & tiny isolated dust specks
    ink_m = (stretched < 215).astype(np.uint8)
    n_lbl, labels, stats_cc, _ = cv2.connectedComponentsWithStats(ink_m, connectivity=8)
    if n_lbl <= 1:
        return None, "raw_empty_after_norm"
    areas = stats_cc[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    keep = np.ones(n_lbl, dtype=bool)
    keep[0] = False
    removed_edge = 0
    removed_dust = 0
    min_dust = max(4, int(round((rh * rw) * 0.00015)))
    for lid in range(1, n_lbl):
        a = int(stats_cc[lid, cv2.CC_STAT_AREA])
        lx, ly = stats_cc[lid, cv2.CC_STAT_LEFT], stats_cc[lid, cv2.CC_STAT_TOP]
        lw, lhc = stats_cc[lid, cv2.CC_STAT_WIDTH], stats_cc[lid, cv2.CC_STAT_HEIGHT]
        touches_edge = (lx <= 1) or (ly <= 1) or (lx + lw >= rw - 1) or (ly + lhc >= rh - 1)
        if touches_edge and a < 0.15 * max_area:
            keep[lid] = False
            removed_edge += 1
        elif a < min_dust:
            keep[lid] = False
            removed_dust += 1

    if removed_edge or removed_dust:
        clean_mask = keep[labels]
        # Dilate kept mask by 2px to preserve soft anti-aliased stroke halo
        halo = cv2.dilate(clean_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        stretched = np.where(halo, stretched, 255).astype(np.uint8)
        if removed_edge:
            ops.append(f"rm_edge:{removed_edge}")
        if removed_dust:
            ops.append(f"rm_dust:{removed_dust}")

    # Tight bbox crop + aspect-preserving centered padding to 256x256
    ys, xs = np.where(stretched < 225)
    if ys.size < 25:
        return None, "raw_empty_after_cc"
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    pad_crop = 2
    y0, y1 = max(0, y0 - pad_crop), min(rh - 1, y1 + pad_crop)
    x0, x1 = max(0, x0 - pad_crop), min(rw - 1, x1 + pad_crop)
    crop = stretched[y0:y1 + 1, x0:x1 + 1]
    ch, cw = crop.shape
    target_span = 216.0
    scale = target_span / max(ch, cw)
    nh, nw = max(1, int(round(ch * scale))), max(1, int(round(cw * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    canvas = np.full((256, 256), 255, dtype=np.uint8)
    cy0, cx0 = (256 - nh) // 2, (256 - nw) // 2
    canvas[cy0:cy0 + nh, cx0:cx0 + nw] = resized
    ops.append("center_256")
    return canvas, "+".join(ops)



def eval_canvas_quality(img: np.ndarray) -> dict:
    h, w = img.shape
    mask = img < 180
    u8 = mask.astype(np.uint8)
    ink_area = int(u8.sum())
    ink_ratio = float(ink_area / (h * w))
    b4 = np.zeros((h, w), dtype=bool)
    b4[:4, :] = b4[-4:, :] = b4[:, :4] = b4[:, -4:] = True
    border_mean = float(img[b4].mean())
    b2 = np.zeros((h, w), dtype=bool)
    b2[:2, :] = b2[-2:, :] = b2[:, :2] = b2[:, -2:] = True
    border_ink = int((mask & b2).sum())
    n_lbl, _, st, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    tiny25 = int((st[1:, cv2.CC_STAT_AREA] < 25).sum()) if n_lbl > 1 else 0
    k3 = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(u8, cv2.MORPH_OPEN, k3)
    burr = float(np.bitwise_xor(u8, opened).sum() / (ink_area + 1))
    gf = img.astype(np.float32)
    gx, gy = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    eb = cv2.dilate(u8, k3) - cv2.erode(u8, k3)
    grad_p95 = float(np.percentile(gmag[eb > 0], 95)) if eb.sum() > 10 else 0.0
    return {
        "ink_ratio": round(ink_ratio, 4),
        "border_mean": round(border_mean, 2),
        "border_ink": border_ink,
        "tiny25": tiny25,
        "burr": round(burr, 4),
        "grad_p95": round(grad_p95, 1),
    }


def worker(task):
    idx, img_id, raw_p, clean_p, proc_p, flags_str, raw_max_dim = task
    flags = [f for f in flags_str.split(";") if f]
    trigger = [f for f in flags if f in RESTORE_TRIGGER_FLAGS]
    is_hard_corrupt = bool(HARD_KLEIN_CORRUPT_FLAGS & set(flags))
    out_p = CLEAN_DIR / f"{img_id}.png"

    # If no trigger flags, keep Klein cleaned output via symlink (zero disk overhead, zero re-encoding loss)
    if not trigger:
        if out_p.exists() or out_p.is_symlink():
            out_p.unlink()
        os.symlink(clean_p, out_p)
        return idx, "keep_klein_clean", "no_defect_flags", str(out_p), ""

    # If raw scan is genuinely low-res (max dim < 80, preserving flat chars like 一/二) and Klein is not corrupted
    if raw_max_dim < 80 and not is_hard_corrupt:
        if out_p.exists() or out_p.is_symlink():
            out_p.unlink()
        os.symlink(clean_p, out_p)
        return idx, "keep_klein_lowres_raw", "raw_max_lt80", str(out_p), ""

    restored, ops = deterministic_clean_raw(raw_p)
    if restored is None:
        if out_p.exists() or out_p.is_symlink():
            out_p.unlink()
        os.symlink(clean_p, out_p)
        act = "unrecoverable_klein_corrupt" if is_hard_corrupt else "restore_failed_keep_orig"
        return idx, act, ops, str(out_p), ""

    q_new = eval_canvas_quality(restored)
    orig_im = cv2.imread(clean_p, cv2.IMREAD_GRAYSCALE)
    q_old = eval_canvas_quality(orig_im)

    # Reject restoration if it produced blank, over-ink (>0.52), severe noise, or dark border
    if q_new["ink_ratio"] < 0.015 or q_new["ink_ratio"] > 0.52 or q_new["border_mean"] < 235.0 or q_new["tiny25"] > 30:
        if out_p.exists() or out_p.is_symlink():
            out_p.unlink()
        os.symlink(clean_p, out_p)
        act = "unrecoverable_klein_corrupt" if is_hard_corrupt else "restore_rejected_qc"
        return idx, act, f"{ops}|new_ink={q_new['ink_ratio']}|tiny={q_new['tiny25']}", str(out_p), ""

    # Accept restoration if Klein had structural/hallucination/thinning/tint damage OR new is measurably cleaner
    force_replace = is_hard_corrupt or bool({"F_BORDER_GRAY", "F_COLOR_TINT", "F_KLEIN_THIN"} & set(trigger))
    quality_gain = (q_new["tiny25"] + 2 < q_old["tiny25"]) or (q_new["burr"] + 0.03 < q_old["burr"]) or (q_new["border_ink"] + 15 < q_old["border_ink"])

    if force_replace or quality_gain:
        if out_p.exists() or out_p.is_symlink():
            out_p.unlink()
        cv2.imwrite(str(out_p), restored)
        meta = f"old_ink={q_old['ink_ratio']},new_ink={q_new['ink_ratio']},old_tiny={q_old['tiny25']},new_tiny={q_new['tiny25']},old_burr={q_old['burr']},new_burr={q_new['burr']}"
        return idx, "restored_from_raw", ops, str(out_p), meta

    if out_p.exists() or out_p.is_symlink():
        out_p.unlink()
    os.symlink(clean_p, out_p)
    return idx, "keep_klein_better", ops, str(out_p), ""


def main():
    t0 = time.time()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(MASTER_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    data = np.load(FEAT_NPZ, allow_pickle=False)
    F = data["features"]
    m_idx = {str(k): i for i, k in enumerate(data["metric_names"])}

    tasks = [
        (
            i, r["img_id"], r["raw_scan_path"], r["cleaned_path"], r["processed_path"],
            r["quality_flags"], float(max(F[i, m_idx["raw_w"]], F[i, m_idx["raw_h"]])),
        )
        for i, r in enumerate(rows)
    ]

    counts = Counter()
    log_rows = []
    with Pool(WORKERS) as pool:
        for idx, action, ops, out_p, meta in pool.imap_unordered(worker, tasks, chunksize=256):
            counts[action] += 1
            rows[idx]["repair_history"] = f"{action}:{ops}" if action == "restored_from_raw" else action
            if action == "restored_from_raw":
                log_rows.append({
                    "img_id": rows[idx]["img_id"],
                    "slot_name": rows[idx]["slot_name"],
                    "character": rows[idx]["character_literal"],
                    "action": action,
                    "ops": ops,
                    "triggers": rows[idx]["quality_flags"],
                    "metrics_delta": meta,
                })

    tmp_csv = MASTER_CSV.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_csv, MASTER_CSV)

    with open(LOG_DIR / "p3_repair_log.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["img_id", "slot_name", "character", "action", "ops", "triggers", "metrics_delta"])
        w.writeheader()
        w.writerows(log_rows)

    summary = {"total": len(rows), "actions": dict(counts.most_common()), "elapsed_sec": round(time.time() - t0, 2)}
    with open(LOG_DIR / "p3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
