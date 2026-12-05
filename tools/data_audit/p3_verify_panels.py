#!/usr/bin/env python3
"""Render P3 before/after verification panels [Raw | KleinBefore | RestoredAfter | STD]."""
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

AUDIT_ROOT = Path("/root/Workspace/DiT/data_audit")
MASTER_CSV = AUDIT_ROOT / "manifests/master.csv"
CLEAN_DIR = AUDIT_ROOT / "cleaned_images"
OUT_DIR = AUDIT_ROOT / "review_panels"

CELL = 128
HDR = 24
SW = CELL * 4 + 6
SH = CELL + HDR + 4


def thumb(p: str, is_std: bool = False) -> np.ndarray:
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        return np.full((CELL, CELL, 3), 200, dtype=np.uint8)
    if is_std:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if float(np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]]).mean()) < 128:
            g = 255 - g
        im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    h, w = im.shape[:2]
    sc = (CELL - 4) / max(h, w)
    nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
    res = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    cv = np.full((CELL, CELL, 3), 245, dtype=np.uint8)
    y0, x0 = (CELL - nh) // 2, (CELL - nw) // 2
    cv[y0:y0 + nh, x0:x0 + nw] = res
    return cv


def render(title: str, sel: list, out_p: Path, cols: int = 2):
    if not sel:
        return
    nrows = (len(sel) + cols - 1) // cols
    pad, top = 8, 32
    W, H = cols * SW + (cols + 1) * pad, top + nrows * SH + (nrows + 1) * pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, W, top], fill=(20, 83, 45))
    draw.text((10, 10), f"{title} (N={len(sel)}) [1:RawScan | 2:KleinBefore | 3:RestoredAfter | 4:STD]", fill=(255, 255, 255), font=font)
    for k, r in enumerate(sel):
        rc, cc = k // cols, k % cols
        ox, oy = pad + cc * (SW + pad), top + pad + rc * (SH + pad)
        draw.rectangle([ox, oy, ox + SW, oy + SH], outline=(180, 180, 180), fill=(248, 250, 252))
        draw.text((ox + 4, oy + 5), f"{r['img_id']} {r['repair_history'][:48]}", fill=(15, 23, 42), font=font)
        ths = [
            thumb(r["raw_scan_path"]),
            thumb(r["cleaned_path"]),
            thumb(str(CLEAN_DIR / f"{r['img_id']}.png")),
            thumb(r["std_glyph_path"], is_std=True),
        ]
        for ti, t in enumerate(ths):
            canvas.paste(Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)), (ox + 2 + ti * (CELL + 1), oy + HDR))
    canvas.save(out_p, quality=88)


def main():
    with open(MASTER_CSV, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    restored = [r for r in rows if r["repair_history"].startswith("restored_from_raw")]
    halluc_fixed = [r for r in restored if "F_KLEIN_HALLUC" in r["quality_flags"] or "F_KLEIN_INK_LOSS" in r["quality_flags"]]
    thin_fixed = [r for r in restored if "F_KLEIN_THIN" in r["quality_flags"] and r not in halluc_fixed]
    unrec = [r for r in rows if r["repair_history"].startswith("unrecoverable_klein_corrupt")]

    rng = random.Random(20261205)
    rng.shuffle(halluc_fixed)
    rng.shuffle(thin_fixed)
    rng.shuffle(unrec)

    render("P3_Halluc_InkLoss_Rescued", halluc_fixed[:24], OUT_DIR / "p3_before_after_halluc.jpg")
    render("P3_KleinThin_Hollow_Rescued", thin_fixed[:24], OUT_DIR / "p3_before_after_thin.jpg")
    render("P3_Unrecoverable_Quarantined", unrec[:24], OUT_DIR / "p3_unrecoverable.jpg")
    print(f"halluc_fixed={len(halluc_fixed)} thin_fixed={len(thin_fixed)} unrec={len(unrec)}")


if __name__ == "__main__":
    main()
