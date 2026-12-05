#!/usr/bin/env python3
"""P1: Full 124,486 automated quality & Klein-distortion screening on 3090 (32 CPU cores)."""
import csv
import json
import os
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

AUDIT_ROOT = Path("/root/Workspace/DiT/data_audit")
MASTER_CSV = AUDIT_ROOT / "manifests/master.csv"
STATS_DIR = AUDIT_ROOT / "quality_statistics"
WORKERS = 32
K3 = np.ones((3, 3), np.uint8)
K5 = np.ones((5, 5), np.uint8)
K7 = np.ones((7, 7), np.uint8)

METRIC_NAMES = [
    "rgb_max_diff_p99", "border_mean", "bg_p90", "bg_std",
    "ink_ratio_soft", "ink_ratio_bin", "border_ink_px", "border_touch_sides",
    "bbox_w", "bbox_h", "bbox_area_ratio", "aspect_ratio", "margin_min",
    "laplacian_var", "grad_p95", "haar_hf_ratio",
    "cc_count", "cc_tiny_25", "cc_tiny_50", "cc_tiny_area_ratio",
    "cc_edge_isolated", "cc_edge_isolated_area",
    "hole_count", "small_hole_count", "small_hole_area",
    "sw_med", "sw_p10", "sw_p90", "sw_max", "sw_cv",
    "burr_ratio", "gap_close_ratio",
    "raw_w", "raw_h", "raw_border_mean", "raw_midtone_ratio",
    "raw_ink_ratio", "raw_laplacian_var",
    "proc_ink_ratio", "klein_iou", "klein_ink_retention",
    "klein_hallucination_rate", "klein_sw_ratio", "klein_cc_delta",
    "klein_l1_diff", "std_dice_64",
]


def compute_dhash64(gray: np.ndarray, mask: np.ndarray) -> int:
    ys, xs = np.where(mask)
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if ys.size >= 16 else gray
    small = cv2.resize(crop, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def stroke_width_stats(mask_u8: np.ndarray):
    if mask_u8.sum() < 10:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    edt = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    dil = cv2.dilate(edt, K3)
    ridge = edt[(mask_u8 > 0) & (edt >= dil - 1e-4) & (edt > 0.5)]
    if ridge.size == 0:
        ridge = edt[mask_u8 > 0]
    w = 2.0 * ridge
    return (
        float(np.median(w)),
        float(np.percentile(w, 10)),
        float(np.percentile(w, 90)),
        float(w.max()),
        float(w.std() / (w.mean() + 1e-5)),
    )


def normalize_64(mask_u8: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask_u8 > 0)
    if ys.size < 8:
        return np.zeros((64, 64), dtype=np.uint8)
    crop = mask_u8[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = 56.0 / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((64, 64), dtype=np.uint8)
    y0, x0 = (64 - nh) // 2, (64 - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = (resized > 0).astype(np.uint8)
    return canvas



def process_row(task):
    idx, cleaned_p, raw_p, proc_p, std_p = task

    im_bgr = cv2.imread(cleaned_p, cv2.IMREAD_UNCHANGED)
    if im_bgr is None:
        raise FileNotFoundError(cleaned_p)
    if im_bgr.ndim == 3:
        ch_spread = im_bgr[:, :, :3].max(axis=2) - im_bgr[:, :, :3].min(axis=2)
        rgb_max_diff_p99 = float(np.percentile(ch_spread, 99))
        gray = cv2.cvtColor(im_bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        rgb_max_diff_p99 = 0.0
        gray = im_bgr

    h, w = gray.shape
    b4 = np.zeros((h, w), dtype=bool)
    b4[:4, :] = b4[-4:, :] = b4[:, :4] = b4[:, -4:] = True
    border_mean = float(gray[b4].mean())

    bg_pix = gray[gray > 200]
    if bg_pix.size > 0:
        bg_p90, bg_std = float(np.percentile(bg_pix, 90)), float(bg_pix.std())
    else:
        bg_p90, bg_std = float(np.percentile(gray, 90)), float(gray.std())

    ink_ratio_soft = float((255.0 - gray.astype(np.float32)).mean() / 255.0)
    mask = gray < 180
    mask_u8 = mask.astype(np.uint8)
    ink_area = int(mask_u8.sum())
    ink_ratio_bin = float(ink_area / (h * w))

    b2 = np.zeros((h, w), dtype=bool)
    b2[:2, :] = b2[-2:, :] = b2[:, :2] = b2[:, -2:] = True
    border_ink_px = float((mask & b2).sum())
    touch_sides = (
        int(mask[:2, :].any()) + int(mask[-2:, :].any())
        + int(mask[:, :2].any()) + int(mask[:, -2:].any())
    )

    ys, xs = np.where(mask)
    if ys.size > 0:
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        bbox_h, bbox_w = float(y1 - y0 + 1), float(x1 - x0 + 1)
        bbox_area_ratio = float((bbox_h * bbox_w) / (h * w))
        aspect_ratio = float(bbox_w / (bbox_h + 1e-5))
        margin_min = float(min(y0, x0, h - 1 - y1, w - 1 - x1))
    else:
        bbox_h = bbox_w = bbox_area_ratio = aspect_ratio = 0.0
        margin_min = float(min(h, w) // 2)

    gray_f = gray.astype(np.float32)
    lap_var = float(cv2.Laplacian(gray_f, cv2.CV_32F).var())
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    edge_band = cv2.dilate(mask_u8, K3) - cv2.erode(mask_u8, K3)
    grad_p95 = float(np.percentile(gmag[edge_band > 0], 95)) if edge_band.sum() > 10 else float(np.percentile(gmag, 95))

    g00, g01, g10, g11 = gray_f[0::2, 0::2], gray_f[0::2, 1::2], gray_f[1::2, 0::2], gray_f[1::2, 1::2]
    ll = 0.25 * (g00 + g01 + g10 + g11)
    lh = 0.25 * (g00 - g01 + g10 - g11)
    hl = 0.25 * (g00 + g01 - g10 - g11)
    hh = 0.25 * (g00 - g01 - g10 + g11)
    haar_hf_ratio = float((np.mean(lh * lh) + np.mean(hl * hl) + np.mean(hh * hh)) / (np.var(ll) + 1e-3))


    n_lbl, _, stats_cc, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    cc_count = float(max(0, n_lbl - 1))
    cc_tiny_25 = cc_tiny_50 = cc_tiny_area = cc_edge_iso = cc_edge_iso_area = 0.0
    if n_lbl > 1:
        areas = stats_cc[1:, cv2.CC_STAT_AREA]
        largest_lbl = int(np.argmax(areas)) + 1
        cc_tiny_25 = float((areas < 25).sum())
        cc_tiny_50 = float((areas < 50).sum())
        cc_tiny_area = float(areas[areas < 50].sum())
        for lid in range(1, n_lbl):
            if lid == largest_lbl:
                continue
            lx, ly = stats_cc[lid, cv2.CC_STAT_LEFT], stats_cc[lid, cv2.CC_STAT_TOP]
            lw, lhc = stats_cc[lid, cv2.CC_STAT_WIDTH], stats_cc[lid, cv2.CC_STAT_HEIGHT]
            if lx <= 3 or ly <= 3 or (lx + lw) >= w - 3 or (ly + lhc) >= h - 3:
                cc_edge_iso += 1.0
                cc_edge_iso_area += float(stats_cc[lid, cv2.CC_STAT_AREA])
    cc_tiny_area_ratio = float(cc_tiny_area / (ink_area + 1))

    n_bg, bg_lbl, bg_stats, _ = cv2.connectedComponentsWithStats(1 - mask_u8, connectivity=4)
    hole_count = small_hole_count = small_hole_area = 0.0
    if n_bg > 1:
        border_bg = set(np.unique(bg_lbl[0, :]).tolist())
        border_bg.update(np.unique(bg_lbl[-1, :]).tolist())
        border_bg.update(np.unique(bg_lbl[:, 0]).tolist())
        border_bg.update(np.unique(bg_lbl[:, -1]).tolist())
        for bid in range(1, n_bg):
            if bid in border_bg:
                continue
            hole_count += 1.0
            ha = float(bg_stats[bid, cv2.CC_STAT_AREA])
            if 3.0 <= ha <= 80.0:
                small_hole_count += 1.0
                small_hole_area += ha

    sw_med, sw_p10, sw_p90, sw_max, sw_cv = stroke_width_stats(mask_u8)
    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, K3)
    burr_ratio = float(np.bitwise_xor(mask_u8, opened).sum() / (ink_area + 1))
    closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, K5)
    gap_close_ratio = float(np.bitwise_xor(mask_u8, closed).sum() / (ink_area + 1))
    dhash_clean = compute_dhash64(gray, mask)

    raw_im = cv2.imread(raw_p, cv2.IMREAD_GRAYSCALE)
    if raw_im is None:
        raise FileNotFoundError(raw_p)
    rh, rw = raw_im.shape
    bw = max(1, min(4, rh // 10, rw // 10))
    rb = np.zeros((rh, rw), dtype=bool)
    rb[:bw, :] = rb[-bw:, :] = rb[:, :bw] = rb[:, -bw:] = True
    raw_border_mean = float(raw_im[rb].mean())
    raw_midtone_ratio = float(((raw_im >= 40) & (raw_im <= 215)).mean())
    raw_eff = (255 - raw_im) if raw_border_mean < 128.0 else raw_im
    otsu_t, _ = cv2.threshold(raw_eff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw_mask = raw_eff < min(otsu_t, 200)
    raw_ink_ratio = float(raw_mask.mean())
    raw_256 = cv2.resize(raw_eff, (256, 256), interpolation=cv2.INTER_AREA) if (rh != 256 or rw != 256) else raw_eff
    raw_lap_var = float(cv2.Laplacian(raw_256.astype(np.float32), cv2.CV_32F).var())
    dhash_raw = compute_dhash64(raw_eff, raw_mask)


    proc_im = cv2.imread(proc_p, cv2.IMREAD_GRAYSCALE)
    if proc_im is None:
        raise FileNotFoundError(proc_p)
    if proc_im.shape != (h, w):
        proc_im = cv2.resize(proc_im, (w, h), interpolation=cv2.INTER_AREA)
    proc_mask = proc_im < 180
    proc_u8 = proc_mask.astype(np.uint8)
    proc_ink_area = int(proc_u8.sum())
    proc_ink_ratio = float(proc_ink_area / (h * w))

    inter = int((mask & proc_mask).sum())
    union = int((mask | proc_mask).sum())
    klein_iou = float(inter / (union + 1))

    clean_dil2 = cv2.dilate(mask_u8, K5) > 0
    proc_dil3 = cv2.dilate(proc_u8, K7) > 0
    klein_ink_retention = float((proc_mask & clean_dil2).sum() / (proc_ink_area + 1))
    klein_hallucination_rate = float((mask & (~proc_dil3)).sum() / (ink_area + 1))

    proc_sw_med, _, _, _, _ = stroke_width_stats(proc_u8)
    klein_sw_ratio = float(sw_med / (proc_sw_med + 1e-3)) if proc_sw_med > 0 else 1.0
    n_pcc, _, _, _ = cv2.connectedComponentsWithStats(proc_u8, connectivity=8)
    klein_cc_delta = float(cc_count - max(0, n_pcc - 1))
    klein_l1_diff = float(np.abs(gray.astype(np.float32) - proc_im.astype(np.float32)).mean() / 255.0)

    std_im = cv2.imread(std_p, cv2.IMREAD_GRAYSCALE)
    if std_im is None:
        raise FileNotFoundError(std_p)
    std_border = float(np.concatenate([std_im[0, :], std_im[-1, :], std_im[:, 0], std_im[:, -1]]).mean())
    std_mask = (std_im < 128).astype(np.uint8) if std_border > 128 else (std_im > 128).astype(np.uint8)
    c64 = normalize_64(mask_u8)
    s64 = normalize_64(std_mask)
    std_dice_64 = float((2.0 * int((c64 & s64).sum())) / (int(c64.sum()) + int(s64.sum()) + 1))

    feats = np.array([
        rgb_max_diff_p99, border_mean, bg_p90, bg_std,
        ink_ratio_soft, ink_ratio_bin, border_ink_px, float(touch_sides),
        bbox_w, bbox_h, bbox_area_ratio, aspect_ratio, margin_min,
        lap_var, grad_p95, haar_hf_ratio,
        cc_count, cc_tiny_25, cc_tiny_50, cc_tiny_area_ratio,
        cc_edge_iso, cc_edge_iso_area,
        hole_count, small_hole_count, small_hole_area,
        sw_med, sw_p10, sw_p90, sw_max, sw_cv,
        burr_ratio, gap_close_ratio,
        float(rw), float(rh), raw_border_mean, raw_midtone_ratio,
        raw_ink_ratio, raw_lap_var,
        proc_ink_ratio, klein_iou, klein_ink_retention,
        klein_hallucination_rate, klein_sw_ratio, klein_cc_delta,
        klein_l1_diff, std_dice_64,
    ], dtype=np.float32)
    return idx, feats, dhash_clean, dhash_raw



def main():
    t0 = time.time()
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    rows, tasks = [], []
    with open(MASTER_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for idx, r in enumerate(reader):
            rows.append(r)
            tasks.append((idx, r["cleaned_path"], r["raw_scan_path"], r["processed_path"], r["std_glyph_path"]))

    n = len(rows)
    print(f"[P1] Screening {n} images across {WORKERS} workers...", flush=True)
    F = np.zeros((n, len(METRIC_NAMES)), dtype=np.float32)
    dhash_clean = np.zeros(n, dtype=np.uint64)
    dhash_raw = np.zeros(n, dtype=np.uint64)

    done = 0
    with Pool(WORKERS) as pool:
        for idx, feats, hc, hr in pool.imap_unordered(process_row, tasks, chunksize=256):
            F[idx] = feats
            dhash_clean[idx] = hc
            dhash_raw[idx] = hr
            done += 1
            if done % 25000 == 0 or done == n:
                print(f"[P1] {done}/{n} ({time.time() - t0:.1f}s)", flush=True)

    m_idx = {name: i for i, name in enumerate(METRIC_NAMES)}
    np.savez_compressed(
        STATS_DIR / "p1_features.npz",
        features=F, metric_names=np.array(METRIC_NAMES),
        img_ids=np.array([r["img_id"] for r in rows]),
        slots=np.array([r["slot_name"] for r in rows]),
        dhash_clean=dhash_clean, dhash_raw=dhash_raw,
    )

    slot_to_idx = defaultdict(list)
    for i, r in enumerate(rows):
        slot_to_idx[r["slot_name"]].append(i)

    pcts = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    slot_stats = {}
    for slot, idxs in sorted(slot_to_idx.items()):
        sub = F[idxs]
        sdict = {"count": len(idxs), "metrics": {}}
        for j, mname in enumerate(METRIC_NAMES):
            vals = sub[:, j]
            q = np.percentile(vals, pcts)
            sdict["metrics"][mname] = {
                "mean": round(float(vals.mean()), 5),
                "std": round(float(vals.std()), 5),
                **{f"p{p}": round(float(v), 5) for p, v in zip(pcts, q)},
            }
        slot_stats[slot] = sdict

    with open(STATS_DIR / "p1_slot_stats.json", "w", encoding="utf-8") as f:
        json.dump(slot_stats, f, ensure_ascii=False, indent=2)


    flag_counts = Counter()
    slot_flag_counts = defaultdict(Counter)
    for i, r in enumerate(rows):
        slot = r["slot_name"]
        sm = slot_stats[slot]["metrics"]
        v = F[i]
        flags = []

        if v[m_idx["border_mean"]] < 128.0:
            flags.append("F_INVERTED_POLARITY")
        elif v[m_idx["border_mean"]] < 235.0:
            flags.append("F_BORDER_GRAY")
        if v[m_idx["rgb_max_diff_p99"]] > 15.0:
            flags.append("F_COLOR_TINT")
        if v[m_idx["bg_std"]] > 15.0:
            flags.append("F_BG_NOISE")

        ink = v[m_idx["ink_ratio_bin"]]
        if ink < 0.015 or v[m_idx["bbox_area_ratio"]] < 0.02:
            flags.append("F_NEAR_BLANK")
        elif ink < max(0.03, sm["ink_ratio_bin"]["p1"] * 0.7):
            flags.append("F_UNDER_INK")
        if ink > 0.50:
            flags.append("F_HEAVY_INK_50")
        elif ink > max(0.38, sm["ink_ratio_bin"]["p99"]):
            flags.append("F_OVER_INK_SLOT")

        if v[m_idx["border_ink_px"]] >= 40:
            flags.append("F_BORDER_TRUNC")
        if v[m_idx["cc_edge_isolated"]] >= 1 and v[m_idx["cc_edge_isolated_area"]] >= 40:
            flags.append("F_EDGE_ARTIFACT")

        if v[m_idx["cc_tiny_25"]] >= 8 or v[m_idx["cc_tiny_area_ratio"]] > 0.06:
            flags.append("F_FRAGMENTED")
        if v[m_idx["small_hole_count"]] >= 6 or v[m_idx["small_hole_area"]] >= 180:
            flags.append("F_INTERNAL_HOLES")
        if v[m_idx["burr_ratio"]] > max(0.28, sm["burr_ratio"]["p99"]):
            flags.append("F_BURR_JAGGED")
        if v[m_idx["gap_close_ratio"]] > max(0.25, sm["gap_close_ratio"]["p99"]):
            flags.append("F_STROKE_GAP")
        if v[m_idx["grad_p95"]] < min(280.0, sm["grad_p95"]["p1"]):
            flags.append("F_BLUR_SOFT")

        if v[m_idx["klein_ink_retention"]] < 0.85:
            flags.append("F_KLEIN_INK_LOSS")
        if v[m_idx["klein_hallucination_rate"]] > 0.12:
            flags.append("F_KLEIN_HALLUC")
        if v[m_idx["klein_sw_ratio"]] > 1.45:
            flags.append("F_KLEIN_BLOAT")
        elif v[m_idx["klein_sw_ratio"]] < 0.65:
            flags.append("F_KLEIN_THIN")
        if v[m_idx["klein_iou"]] < 0.60:
            flags.append("F_KLEIN_LOW_IOU")

        if min(v[m_idx["raw_w"]], v[m_idx["raw_h"]]) < 64:
            flags.append("F_RAW_TINY_RES")
        if v[m_idx["raw_border_mean"]] < 128.0:
            flags.append("F_RAW_RUBBING_INV")

        if v[m_idx["std_dice_64"]] < max(0.12, sm["std_dice_64"]["p1"]):
            flags.append("F_STD_MISMATCH_CAND")
        if r["jdj_multi_char"] == "1":
            flags.append("F_JDJ_MULTI_CHAR")

        r["quality_flags"] = ";".join(flags)
        for fl in flags:
            flag_counts[fl] += 1
            slot_flag_counts[slot][fl] += 1

    tmp_csv = MASTER_CSV.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_csv, MASTER_CSV)

    info_flags = {"F_RAW_RUBBING_INV", "F_JDJ_MULTI_CHAR"}
    zero_flag = sum(1 for r in rows if not r["quality_flags"])
    zero_defect = sum(
        1 for r in rows if not any(fl not in info_flags for fl in r["quality_flags"].split(";") if fl)
    )
    summary = {
        "total_rows": n,
        "zero_flag_rows": zero_flag,
        "zero_defect_flag_rows": zero_defect,
        "any_defect_flag_rows": n - zero_defect,
        "flag_counts": dict(flag_counts.most_common()),
        "slot_flag_counts": {s: dict(c.most_common()) for s, c in sorted(slot_flag_counts.items())},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(STATS_DIR / "p1_flag_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
