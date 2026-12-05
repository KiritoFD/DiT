#!/usr/bin/env python3
"""Inspect raw scan sources, std_bbox64 mapping, and eval_test200 on 3090."""
import csv
import json
import os
from pathlib import Path
from PIL import Image
import numpy as np

DIT_ROOT = Path("/root/Workspace/DiT")
JDJ_ROOT = Path("/root/Workspace/jdj")

def check_img(p):
    if not p or not os.path.exists(p):
        return None
    im = Image.open(p)
    arr = np.array(im)
    return {
        "path": str(p),
        "mode": im.mode,
        "shape": list(arr.shape),
        "uniq": int(len(np.unique(arr))),
        "min": int(arr.min()),
        "max": int(arr.max()),
    }

def main():
    samples = [
        "/root/Workspace/DiT/data/selection_8writers/imgs/156021.png",
        "/root/Workspace/DiT/assets/new8_20261115/data_binary/data/selection_8writers/imgs/156021.png",
        "/root/Workspace/DiT/assets/flux-full/train256/train/怀素/草/井/flux_156021.png",
        "/root/Workspace/jdj/top8_binary_clean_v4_256/images/怀素/e9/e944318ead21e13eca4440510fd3e2053cde975b7d97907939012619259949fe.png",
        "/root/Workspace/jdj/top8_images_20261127/images/怀素/e9/e944318ead21e13eca4440510fd3e2053cde975b7d97907939012619259949fe.png",
        "/root/Workspace/DiT/assets/flux-full/train256/train/怀素/草/一/new_1000026.png",
    ]
    print("=== SAMPLE IMAGES ===")
    for p in samples:
        print(json.dumps(check_img(p) or {"missing": p}, ensure_ascii=False))

    # Index top8_images_20261127/images.csv by relative_path
    jdj_map = {}
    jdj_csv = JDJ_ROOT / "top8_images_20261127/images.csv"
    with open(jdj_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            jdj_map[row["relative_path"]] = row

    print(f"\n=== JDJ IMAGES.CSV ROWS: {len(jdj_map)} ===")
    # Check how many flux-full rows match raw scans and std_bbox64
    flux_csv = DIT_ROOT / "assets/flux-full/train.csv"
    std_root = DIT_ROOT / "assets/top8_merged_20261127/std_bbox64"
    counts = {
        "total": 0,
        "flux_group": 0,
        "flux_raw_gray_exists": 0,
        "new_group": 0,
        "new_top8_img_exists": 0,
        "new_zitie_png_exists": 0,
        "std_u5_exists": 0,
        "std_u4_exists": 0,
    }
    sample_zitie = []
    with open(flux_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            counts["total"] += 1
            grp = row["dataset_group"]
            img_id = row["img_id"]
            if grp == "flux":
                counts["flux_group"] += 1
                p = DIT_ROOT / "data/selection_8writers/imgs" / f"{img_id}.png"
                if p.exists():
                    counts["flux_raw_gray_exists"] += 1
            else:
                counts["new_group"] += 1
                sp = row["source_image_path"]
                # extract relative path after 'images/'
                idx = sp.find("images/")
                if idx != -1:
                    rel = sp[idx:]
                    p1 = JDJ_ROOT / "top8_images_20261127" / rel
                    if p1.exists():
                        counts["new_top8_img_exists"] += 1
                    rec = jdj_map.get(rel)
                    if rec and rec.get("source_path") and os.path.exists(rec["source_path"]):
                        counts["new_zitie_png_exists"] += 1
                        if len(sample_zitie) < 3:
                            sample_zitie.append(check_img(rec["source_path"]))

            ch = row["character"]
            sid = row["script_id"]
            u5 = std_root / sid / f"U+{ord(ch):05X}.png"
            u4 = std_root / sid / f"U+{ord(ch):04X}.png"
            if u5.exists():
                counts["std_u5_exists"] += 1
            elif u4.exists():
                counts["std_u4_exists"] += 1

    print("=== COVERAGE COUNTS ===")
    print(json.dumps(counts, indent=2, ensure_ascii=False))
    print("=== SAMPLE ZITIE_PNG ===")
    for s in sample_zitie:
        print(json.dumps(s, ensure_ascii=False))

    # Find eval_test200 csvs
    print("=== EVAL CSVS ===")
    for root, _, files in os.walk(DIT_ROOT / "assets"):
        for fn in files:
            if "eval" in fn and fn.endswith(".csv") and "200" in fn:
                print(os.path.join(root, fn))

if __name__ == "__main__":
    main()
