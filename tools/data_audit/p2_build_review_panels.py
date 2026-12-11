#!/usr/bin/env python3
"""P2: Render side-by-side visual review panels [raw | proc | klein | std] on 3090."""
import csv
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

AUDIT_ROOT = Path("/root/Workspace/DiT/data_audit")
MASTER_CSV = AUDIT_ROOT / "manifests/master.csv"
FEAT_NPZ = AUDIT_ROOT / "quality_statistics/p1_features.npz"
OUT_DIR = AUDIT_ROOT / "review_panels"

CELL_SZ = 128
HEADER_H = 26
STRIP_W = CELL_SZ * 4 + 6
STRIP_H = CELL_SZ + HEADER_H + 4


def load_thumb(path: str, size: int = CELL_SZ, is_std: bool = False) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return np.full((size, size, 3), 200, dtype=np.uint8)
    if is_std:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        bmean = float(np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]]).mean())
        if bmean < 128:
            g = 255 - g
        im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    h, w = im.shape[:2]
    scale = (size - 4) / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    res = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 245, dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = res
    return canvas


def get_font(sz: int = 13):
    for fp in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def render_panel(title: str, items: list, rows: list, F: np.ndarray, m_idx: dict, out_path: Path, cols: int = 2):
    n = len(items)
    if n == 0:
        return
    nrows = (n + cols - 1) // cols
    pad = 8
    top_h = 34
    W = cols * STRIP_W + (cols + 1) * pad
    H = top_h + nrows * STRIP_H + (nrows + 1) * pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_title = get_font(16)
    font_sm = get_font(12)
    draw.rectangle([0, 0, W, top_h], fill=(30, 41, 59))
    draw.text((10, 8), f"{title} (N={n})  [1:RawScan | 2:Proc256 | 3:KleinClean | 4:STD]", fill=(255, 255, 255), font=font_title)

    for k, idx in enumerate(items):
        r = rows[idx]
        v = F[idx]
        rc, cc = k // cols, k % cols
        ox = pad + cc * (STRIP_W + pad)
        oy = top_h + pad + rc * (STRIP_H + pad)
        draw.rectangle([ox, oy, ox + STRIP_W, oy + STRIP_H], outline=(180, 180, 180), fill=(248, 250, 252))
        hdr = (
            f"{r['img_id'][:14]} {r['slot_name']} '{r['character_literal']}' "
            f"ink={v[m_idx['ink_ratio_bin']]:.2f} kRet={v[m_idx['klein_ink_retention']]:.2f} "
            f"kHal={v[m_idx['klein_hallucination_rate']]:.2f} swR={v[m_idx['klein_sw_ratio']]:.2f}"
        )
        draw.text((ox + 4, oy + 4), hdr[:78], fill=(15, 23, 42), font=font_sm)
        thumbs = [
            load_thumb(r["raw_scan_path"]),
            load_thumb(r["processed_path"]),
            load_thumb(r["cleaned_path"]),
            load_thumb(r["std_glyph_path"], is_std=True),
        ]
        for ti, th in enumerate(thumbs):
            pil_th = Image.fromarray(cv2.cvtColor(th, cv2.COLOR_BGR2RGB))
            canvas.paste(pil_th, (ox + 2 + ti * (CELL_SZ + 1), oy + HEADER_H))

    canvas.save(out_path, quality=88)



def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(MASTER_CSV, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = np.load(FEAT_NPZ, allow_pickle=False)
    F = data["features"]
    m_idx = {str(k): i for i, k in enumerate(data["metric_names"])}

    rng = random.Random(20261205)
    by_flag = defaultdict(list)
    by_slot = defaultdict(list)
    for i, r in enumerate(rows):
        by_slot[r["slot_name"]].append(i)
        for fl in r["quality_flags"].split(";"):
            if fl:
                by_flag[fl].append(i)

    manifest = {}

    def emit(name: str, idxs: list, max_n: int = 24, sort_key=None):
        if sort_key is not None:
            idxs = sorted(idxs, key=sort_key)
        sel = idxs[:max_n]
        out_p = OUT_DIR / f"{name}.jpg"
        render_panel(name, sel, rows, F, m_idx, out_p, cols=2)
        manifest[name] = {"total_candidates": len(idxs), "rendered": len(sel), "path": str(out_p)}

    # High-risk defect panels (worst first)
    emit("p2_01_heavy_ink_50", by_flag["F_HEAVY_INK_50"], 24, lambda i: -F[i, m_idx["ink_ratio_bin"]])
    emit("p2_02_near_blank_under", by_flag["F_NEAR_BLANK"] + by_flag["F_UNDER_INK"], 24, lambda i: F[i, m_idx["ink_ratio_bin"]])
    emit("p2_03_polarity_border_bg", by_flag["F_INVERTED_POLARITY"] + by_flag["F_BORDER_GRAY"] + by_flag["F_BG_NOISE"], 24, lambda i: F[i, m_idx["border_mean"]])
    emit("p2_04_border_trunc_edge", by_flag["F_BORDER_TRUNC"] + by_flag["F_EDGE_ARTIFACT"], 24, lambda i: -F[i, m_idx["border_ink_px"]])
    emit("p2_05_klein_ink_loss", by_flag["F_KLEIN_INK_LOSS"], 24, lambda i: F[i, m_idx["klein_ink_retention"]])
    emit("p2_06_klein_halluc", by_flag["F_KLEIN_HALLUC"], 24, lambda i: -F[i, m_idx["klein_hallucination_rate"]])
    emit("p2_07_klein_bloat_thin", by_flag["F_KLEIN_BLOAT"] + by_flag["F_KLEIN_THIN"], 24, lambda i: -abs(F[i, m_idx["klein_sw_ratio"]] - 1.0))
    emit("p2_08_fragmented_burr", by_flag["F_FRAGMENTED"] + by_flag["F_BURR_JAGGED"], 24, lambda i: -F[i, m_idx["cc_tiny_25"]])
    emit("p2_09_internal_holes_gap", by_flag["F_INTERNAL_HOLES"] + by_flag["F_STROKE_GAP"], 24, lambda i: -F[i, m_idx["small_hole_area"]])
    emit("p2_10_std_mismatch_cand", by_flag["F_STD_MISMATCH_CAND"], 24, lambda i: F[i, m_idx["std_dice_64"]])
    emit("p2_11_raw_tiny_res", by_flag["F_RAW_TINY_RES"], 24, lambda i: min(F[i, m_idx["raw_w"]], F[i, m_idx["raw_h"]]))

    # Stratified random panels per slot (9 slots x 24 = 216 rendered visually, plus 2000-sample index saved)
    strat_2000 = []
    for slot, idxs in sorted(by_slot.items()):
        pool = list(idxs)
        rng.shuffle(pool)
        emit(f"p2_slot_{slot}", pool, 24)
        k = max(120, int(round(2000 * len(idxs) / len(rows))))
        strat_2000.extend(pool[:k])

    with open(OUT_DIR / "p2_stratified_review_manifest.csv", "w", encoding="utf-8", newline="") as f:
        fields = ["img_id", "slot_name", "character_literal", "review_status", "reviewer_label", "review_notes"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx in strat_2000:
            row = rows[idx]
            writer.writerow({"img_id": row["img_id"], "slot_name": row["slot_name"],
                             "character_literal": row["character_literal"],
                             "review_status": "not_reviewed", "reviewer_label": "", "review_notes": ""})

    with open(OUT_DIR / "p2_panel_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"panels": manifest, "stratified_audit_count": len(strat_2000),
                   "stratified_manifest": "p2_stratified_review_manifest.csv",
                   "reviewed_labels": 0}, f, ensure_ascii=False, indent=2)
    print(json.dumps({"panels_rendered": len(manifest), "stratified_audit_count": len(strat_2000)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
