import csv
import json
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_IMG_ROOT = Path("/root/Workspace/jdj/top8_binary_clean_v4_256")
OUT_META_DIR = Path("/root/Workspace/DiT/assets/top8_clean_20261127")
SIZE = 256
SPAN = 244


def strong_clean_v4_arr(bin_src_path: str, size: int = SIZE, span: int = SPAN):
    a = np.asarray(Image.open(bin_src_path).convert("L"))
    ink = (a < 128).astype(np.uint8)
    h, w = ink.shape
    if ink.sum() == 0:
        return None, "empty"

    # 1. Aggressive stone-flower speckle removal at source resolution
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if n_cc > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_a = int(areas.max())
        core_thresh = max(50, round(max_a * 0.025))
        core_mask = np.zeros_like(ink)
        for i in range(1, n_cc):
            if stats[i, cv2.CC_STAT_AREA] >= core_thresh:
                core_mask[labels == i] = 1
        if core_mask.sum() == 0:
            core_mask[labels == (1 + int(np.argmax(areas)))] = 1

        dist_to_core = cv2.distanceTransform(1 - core_mask, cv2.DIST_L2, 3)
        max_dist = max(7.0, 0.045 * min(h, w))
        hard_min_area = min(60, max(20, round(max_a * 0.006)))

        keep = np.zeros(n_cc, dtype=bool)
        for i in range(1, n_cc):
            x, y, cw, ch, area = stats[i]
            at_edge = (x <= 2 or y <= 2 or x + cw >= w - 2 or y + ch >= h - 2)
            is_rule = (cw <= 5 and ch >= 35) or (ch <= 5 and cw >= 35)
            if at_edge and is_rule and area < max_a * 0.5:
                continue
            if area >= core_thresh:
                keep[i] = True
            elif area >= hard_min_area:
                min_d = float(dist_to_core[labels == i].min())
                if min_d <= max_dist and not (at_edge and area < max_a * 0.02):
                    keep[i] = True
        if keep.any():
            ink = keep[labels].astype(np.uint8)

    # 2. Fill tiny white pinholes inside strokes
    inv = 1 - ink
    n_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv, 4)
    if n_h > 1:
        max_hole = max(14, round(ink.sum() * 0.002))
        for i in range(1, n_h):
            x, y, cw, ch, area = h_stats[i]
            touches_border = (x == 0 or y == 0 or x + cw >= w or y + ch >= h)
            if not touches_border and area <= max_hole:
                ink[h_labels == i] = 1

    ys, xs = np.where(ink > 0)
    if len(ys) == 0:
        return None, "empty_after_denoise"

    # 3. Tight crop & resize to 256x256
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    crop = np.where(ink[y0:y1 + 1, x0:x1 + 1] > 0, 0, 255).astype(np.uint8)
    ch, cw = crop.shape
    scale = span / max(cw, ch)
    nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
    resized = np.asarray(Image.fromarray(crop, mode="L").resize((nw, nh), Image.Resampling.BICUBIC))

    canvas = np.full((size, size), 255, dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized

    # 4. Deburring & contour smoothing
    ink_256 = 255 - canvas
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(ink_256, cv2.MORPH_CLOSE, k3, iterations=1)
    blurred = cv2.GaussianBlur(closed, (0, 0), sigmaX=1.15, sigmaY=1.15)
    bw_ink = (blurred >= 114).astype(np.uint8)
    bw_ink = (cv2.medianBlur(bw_ink * 255, 3) > 127).astype(np.uint8)

    # 5. Strong distance-aware isolated speckle cleanup at 256x256
    n_f, f_labels, f_stats, _ = cv2.connectedComponentsWithStats(bw_ink, 8)
    if n_f > 1:
        f_areas = f_stats[1:, cv2.CC_STAT_AREA]
        f_max = int(f_areas.max())
        core256_thresh = max(160, round(f_max * 0.03))
        core256 = np.zeros_like(bw_ink)
        for i in range(1, n_f):
            if f_stats[i, cv2.CC_STAT_AREA] >= core256_thresh:
                core256[f_labels == i] = 1
        if core256.sum() == 0:
            core256[f_labels == (1 + int(np.argmax(f_areas)))] = 1
        dist256 = cv2.distanceTransform(1 - core256, cv2.DIST_L2, 3)

        f_keep = np.zeros(n_f, dtype=bool)
        for i in range(1, n_f):
            area = f_stats[i, cv2.CC_STAT_AREA]
            if area >= core256_thresh:
                f_keep[i] = True
            elif area >= 50:
                min_d = float(dist256[f_labels == i].min())
                if (area >= 80 and min_d <= 14.0) or (area >= 50 and min_d <= 7.0):
                    f_keep[i] = True
        if f_keep.any():
            bw_ink = f_keep[f_labels]

    out = np.where(bw_ink, 0, 255).astype(np.uint8)
    ink_ratio = float((out < 128).mean())
    if ink_ratio < 0.005 or ink_ratio > 0.72:
        return None, f"bad_ink_ratio:{ink_ratio:.4f}"
    return out, ""


def worker(job):
    idx, bin_src, rel_path = job
    cv2.setNumThreads(1)
    dst = OUT_IMG_ROOT / rel_path
    try:
        out, err = strong_clean_v4_arr(bin_src)
        if err:
            return (idx, "", 0.0, err)
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out, mode="L").save(dst, compress_level=1)
        ink_ratio = float((out < 128).mean())
        return (idx, str(dst), round(ink_ratio, 4), "")
    except Exception as exc:
        return (idx, "", 0.0, repr(exc))


def main():
    OUT_IMG_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)

    pp = {}
    with open("/root/Workspace/DiT/assets/top8_triple_agree_20261127/pp_predictions.csv", "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["relative_path"] == "relative_path":
                continue
            pp[r["relative_path"]] = r

    sec = {}
    with open("/root/Workspace/jdj/ocr_secondary/full/predictions.csv", "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sec[r["relative_path"]] = r

    bin_res = {}
    with open("/root/Workspace/jdj/top8_binary_clean_20261127/results.csv", "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            bin_res[r["relative_path"]] = r

    candidates = []
    jobs = []
    with open("/root/Workspace/jdj/ocr_duguang/full/predictions.csv", "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            scripts = set(json.loads(r["script"]))
            author = r["author"]
            rel = r["relative_path"]
            p = pp.get(rel)
            s = sec.get(rel)

            keep = False
            target_author = author
            target_script = "+".join(sorted(scripts))
            agree_type = "triple_gray"
            final_label = r["prediction"]

            if author in {"王羲之", "怀素"} and "草" in scripts:
                if r["top1_match"] == "1" and p and p["exact_gray"] == "1":
                    keep = True
                    target_author = "怀素"
                    target_script = "草"
            elif "草" in scripts or (scripts & {"隶", "篆"}) or not (scripts & {"楷", "行"}):
                keep = False
            elif author == "怀素":
                keep = False
            elif author == "宋徽宗":
                if scripts == {"楷"}:
                    if r["top1_match"] == "1":
                        keep = True
                        agree_type = "triple_gray" if (p and p["exact_gray"] == "1") else "orig_eq_duguang"
                    elif s and s["secondary_category"] == "two_models_agree_change":
                        keep = True
                        agree_type = "duguang_eq_pp_change"
                    elif s and s["secondary_category"] == "secondary_supports_original":
                        keep = True
                        agree_type = "pp_eq_orig"
                        final_label = s["second_consensus"] or json.loads(r["labels"])[0]
            elif author in {"米芾", "苏轼", "黄庭坚"} and "楷" in scripts:
                keep = False
            else:
                if r["top1_match"] == "1" and p and p["exact_gray"] == "1":
                    keep = True

            if not keep:
                continue

            br = bin_res.get(rel)
            if not br or not br["output"] or not os.path.exists(br["output"]):
                continue

            idx = len(candidates)
            candidates.append({
                "orig_path": r["path"],
                "relative_path": rel,
                "source_path": r["source_path"],
                "source_author": author,
                "target_author": target_author,
                "label": final_label,
                "original_labels": r["labels"],
                "script": target_script,
                "works": r["works"],
                "agreement_type": agree_type,
                "duguang_confidence": r["confidence"],
                "pp_gray_confidence": p["pp_gray_confidence"] if p else "",
            })
            jobs.append((idx, br["output"], rel))

    print(f"Processing {len(jobs)} images with v4 clean -> {OUT_IMG_ROOT}", flush=True)
    t0 = time.time()
    kept_rows = []
    drop_cnt = Counter()
    by_author = defaultdict(Counter)
    by_script = Counter()

    with ProcessPoolExecutor(max_workers=32) as pool:
        for i, (idx, dst_path, ink_ratio, err) in enumerate(pool.map(worker, jobs, chunksize=64), 1):
            if err:
                drop_cnt[err.split(":")[0]] += 1
            else:
                row = candidates[idx]
                row["clean_path"] = dst_path
                row["ink_ratio"] = ink_ratio
                kept_rows.append(row)
                by_author[row["target_author"]][row["script"]] += 1
                by_script[row["script"]] += 1
            if i % 20000 == 0 or i == len(jobs):
                dt = time.time() - t0
                rate = i / max(dt, 1e-6)
                print(f"{i}/{len(jobs)} ({i/len(jobs)*100:.1f}%) | {rate:.1f} img/s | kept={len(kept_rows)} dropped={sum(drop_cnt.values())}", flush=True)

    out_csv = OUT_META_DIR / "clean_dataset_v4.csv"
    fieldnames = [
        "clean_path", "orig_path", "relative_path", "source_path",
        "target_author", "source_author", "label", "original_labels",
        "script", "works", "agreement_type", "ink_ratio",
        "duguang_confidence", "pp_gray_confidence",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(kept_rows)

    summary = {
        "total_candidates": len(candidates),
        "total_kept": len(kept_rows),
        "dropped": dict(drop_cnt),
        "by_script": dict(by_script),
        "by_author": {k: dict(v) for k, v in sorted(by_author.items())},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with (OUT_META_DIR / "summary_v4.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("DONE!", json.dumps(summary, ensure_ascii=False), flush=True)

    # Generate new random 24-sample grid (seed=2026)
    random.seed(2026)
    by_a_pool = defaultdict(list)
    for row in kept_rows:
        by_a_pool[row["target_author"]].append(row)

    sample_rows = []
    for a in ["颜真卿", "王羲之", "欧阳询", "米芾", "苏轼", "黄庭坚", "怀素", "宋徽宗"]:
        pool = by_a_pool[a]
        sample_rows.extend(random.sample(pool, min(3, len(pool))))

    font = ImageFont.truetype("/tmp/sample_audit/simhei.ttf", 14)
    cols = 6
    cell_w = 240
    cell_h = 155
    rows_n = (len(sample_rows) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, 36 + rows_n * cell_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), "v4全量清洗新随机采样 (左:原图 | 右:v4_256清洗后) — 每家3例", fill=(20, 20, 20), font=font)

    for idx, row in enumerate(sample_rows):
        r_idx, c_idx = divmod(idx, cols)
        x0, y0 = c_idx * cell_w, 36 + r_idx * cell_h
        draw.rectangle([x0+2, y0+2, x0+cell_w-3, y0+cell_h-3], outline=(210, 210, 210), fill=(255, 255, 255))
        im1 = Image.open(row["orig_path"]).convert("RGB")
        im1.thumbnail((108, 112))
        im2 = Image.open(row["clean_path"]).convert("RGB")
        im2.thumbnail((108, 112))
        canvas.paste(im1, (x0 + 6 + (108 - im1.width)//2, y0 + 6 + (112 - im1.height)//2))
        canvas.paste(im2, (x0 + 124 + (108 - im2.width)//2, y0 + 6 + (112 - im2.height)//2))
        draw.text((x0+8, y0+128), f"{row['target_author']}({row['script']}) | {row['label']}", fill=(20, 20, 20), font=font)

    canvas.save("/tmp/sample_audit/v4_final_sample_24.png")
    print("Saved /tmp/sample_audit/v4_final_sample_24.png", flush=True)


if __name__ == "__main__":
    main()
