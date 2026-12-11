"""Stage G4a: Improved Deterministic Grayscale Calligraphy Restoration v2 (raw -> 256x256 candidate pool).

Fixes all v1 p3_restore_clean.py failure modes:
1. Safer red-seal suppression (R-G>55, R-B>55, R>130, G<150, red_frac<0.25) so yellowed paper never fades ink.
2. Border-median polarity check (robust against stroke edges touching border).
3. Distance-transform-gated isolated stone-speck removal preserving feibai, dry-brush & near-stroke dots.
4. Span-aware edge-bleed removal so thin strokes of 一/二/宋徽宗_楷 are never deleted.
5. Relative ink sanity floor (>=0.003) instead of harsh 0.015 / tiny25>30 rejection; final pick deferred to Qwen3-VL-8B Trio Judge.
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path
import time

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--master-csv", type=Path, default=Path("/root/Workspace/DiT/data_audit/manifests/master.csv"))
    p.add_argument("--indices-npy", type=Path, required=True, help="Row indices to attempt Restoration v2")
    p.add_argument("--out-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2/restored_v2_candidates"))
    p.add_argument("--summary-json", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2/g4a_restore_v2_summary.json"))
    p.add_argument("--workers", type=int, default=32)
    return p.parse_args()


def restore_raw_v2(raw_path: str):
    bgr = cv2.imread(raw_path, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        return None, "raw_unreadable"

    ops = []
    if bgr.ndim == 3 and bgr.shape[2] >= 3:
        b = bgr[:, :, 0].astype(np.int16)
        g = bgr[:, :, 1].astype(np.int16)
        r = bgr[:, :, 2].astype(np.int16)
        red_mask = (r - g > 55) & (r - b > 55) & (r > 130) & (g < 150)
        red_n = int(red_mask.sum())
        gray = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
        if 15 < red_n < int(0.25 * gray.size):
            bg_est = int(np.percentile(gray[~red_mask], 85)) if (~red_mask).any() else 250
            gray = gray.copy()
            gray[red_mask] = bg_est
            ops.append("red_seal_v2")
    else:
        gray = (bgr[:, :, 0] if bgr.ndim == 3 else bgr).copy()

    rh, rw = gray.shape
    bw = max(1, min(4, rh // 10, rw // 10))
    rb = np.zeros((rh, rw), dtype=bool)
    rb[:bw, :] = rb[-bw:, :] = rb[:, :bw] = rb[:, -bw:] = True
    inverted = float(np.median(gray[rb])) < 128.0
    if inverted:
        gray = 255 - gray
        ops.append("invert_polarity")

    # Gentle uneven-illumination background flattening
    small = cv2.resize(gray, (max(16, rw // 4), max(16, rh // 4)), interpolation=cv2.INTER_AREA)
    k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k_bg)
    bg_est = cv2.resize(bg_small, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if float(bg_est.std()) > 8.0:
        norm = np.clip((gray.astype(np.float32) / np.maximum(bg_est, 30.0)) * 255.0, 0, 255).astype(np.uint8)
        ops.append("bg_flatten")
    else:
        norm = gray

    # Soft tone map preserving natural brush gray gradations & feibai
    otsu_t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg_vals = norm[norm > max(otsu_t, 135)]
    ink_vals = norm[norm <= min(otsu_t, 185)]
    if bg_vals.size < 16 or ink_vals.size < 16:
        return None, "raw_no_contrast"
    p_bg = float(np.percentile(bg_vals, 45 if inverted else 55))
    p_ink = float(np.percentile(ink_vals, 15))
    hi = max(p_ink + 28.0, min(250.0, p_bg - 8.0))
    lo = max(0.0, p_ink - 5.0)
    stretched = np.clip((norm.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    ops.append("soft_tone")

    # Distance-transform-gated isolated dust & edge-bleed removal
    ink_m = (stretched < 210).astype(np.uint8)
    n_lbl, labels, st, _ = cv2.connectedComponentsWithStats(ink_m, connectivity=8)
    if n_lbl <= 1:
        return None, "raw_empty_after_norm"

    areas = st[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    min_core = max(20, int(round(0.004 * max_area)))
    max_speck = max(24, int(round(0.0008 * rh * rw)))
    min_dust = max(4, int(round(0.00015 * rh * rw)))
    dist_thresh = max(5.0, 0.03 * max(rh, rw))

    core = np.zeros(n_lbl, dtype=bool)
    edge_drop = np.zeros(n_lbl, dtype=bool)
    for lid in range(1, n_lbl):
        a = int(st[lid, cv2.CC_STAT_AREA])
        lx, ly = int(st[lid, cv2.CC_STAT_LEFT]), int(st[lid, cv2.CC_STAT_TOP])
        lw, lh = int(st[lid, cv2.CC_STAT_WIDTH]), int(st[lid, cv2.CC_STAT_HEIGHT])
        touches_edge = (lx <= 1) or (ly <= 1) or (lx + lw >= rw - 1) or (ly + lh >= rh - 1)
        spans_glyph = (lw > 0.55 * rw) or (lh > 0.55 * rh)
        if touches_edge and a < 0.12 * max_area and not spans_glyph:
            edge_drop[lid] = True
        elif a >= min_core:
            core[lid] = True

    if not core.any():
        core[int(np.argmax(areas)) + 1] = True

    core_mask = core[labels]
    dist_map = cv2.distanceTransform((~core_mask).astype(np.uint8), cv2.DIST_L2, 5)
    keep = np.ones(n_lbl, dtype=bool)
    keep[0] = False
    rm_edge = rm_dust = 0
    for lid in range(1, n_lbl):
        a = int(st[lid, cv2.CC_STAT_AREA])
        if edge_drop[lid]:
            keep[lid] = False
            rm_edge += 1
        elif a < min_dust:
            keep[lid] = False
            rm_dust += 1
        elif a < max_speck and not core[lid]:
            lx, ly = int(st[lid, cv2.CC_STAT_LEFT]), int(st[lid, cv2.CC_STAT_TOP])
            lw, lh = int(st[lid, cv2.CC_STAT_WIDTH]), int(st[lid, cv2.CC_STAT_HEIGHT])
            sub_m = labels[ly:ly + lh, lx:lx + lw] == lid
            if float(dist_map[ly:ly + lh, lx:lx + lw][sub_m].min()) > dist_thresh:
                keep[lid] = False
                rm_dust += 1

    if rm_edge or rm_dust:
        clean_mask = keep[labels]
        halo = cv2.dilate(clean_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        stretched = np.where(halo, stretched, 255).astype(np.uint8)
        if rm_edge:
            ops.append(f"rm_edge:{rm_edge}")
        if rm_dust:
            ops.append(f"rm_dust:{rm_dust}")

    ys, xs = np.where(stretched < 225)
    if ys.size < 16:
        return None, "raw_empty_after_cc"
    y0, y1 = max(0, int(ys.min()) - 2), min(rh - 1, int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 2), min(rw - 1, int(xs.max()) + 2)
    crop = stretched[y0:y1 + 1, x0:x1 + 1]
    ch, cw = crop.shape
    scale = 216.0 / max(ch, cw)
    nh, nw = max(1, int(round(ch * scale))), max(1, int(round(cw * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    canvas = np.full((256, 256), 255, dtype=np.uint8)
    cy0, cx0 = (256 - nh) // 2, (256 - nw) // 2
    canvas[cy0:cy0 + nh, cx0:cx0 + nw] = resized
    ops.append("center_256")

    ink_ratio = float((canvas < 180).mean())
    b4 = np.zeros((256, 256), dtype=bool)
    b4[:4, :] = b4[-4:, :] = b4[:, :4] = b4[:, -4:] = True
    bmean = float(canvas[b4].mean())
    if ink_ratio < 0.003 or ink_ratio > 0.58 or bmean < 230.0:
        return None, f"qc_fail|ink={ink_ratio:.4f}|bmean={bmean:.1f}"
    return canvas, "+".join(ops)


def worker(task):
    ridx, img_id, raw_p, out_p = task
    canvas, ops = restore_raw_v2(raw_p)
    if canvas is None:
        return ridx, img_id, 0, ops
    cv2.imwrite(out_p, canvas)
    return ridx, img_id, 1, ops


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.master_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    idxs = np.load(args.indices_npy).astype(np.int32)
    tasks = [(int(i), rows[int(i)]["img_id"], rows[int(i)]["raw_scan_path"], str(args.out_dir / f"{rows[int(i)]['img_id']}.png")) for i in idxs]
    t0 = time.time()
    ok_idxs, fail_reasons = [], {}
    with Pool(args.workers) as pool:
        for ridx, img_id, ok, ops in pool.imap_unordered(worker, tasks, chunksize=64):
            if ok:
                ok_idxs.append(ridx)
            else:
                k = ops.split("|")[0]
                fail_reasons[k] = fail_reasons.get(k, 0) + 1
    ok_idxs = np.sort(np.asarray(ok_idxs, dtype=np.int32))
    np.save(args.out_dir.parent / "g4a_restored_ok_indices.npy", ok_idxs)
    summary = dict(
        requested=len(idxs), succeeded=int(len(ok_idxs)),
        failed=int(len(idxs) - len(ok_idxs)),
        fail_reasons=fail_reasons, elapsed_seconds=round(time.time() - t0, 2),
    )
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("G4a SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
