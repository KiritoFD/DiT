#!/usr/bin/env python3
"""Check zitie_jpg raw scan availability and eval_test200 overlap on 3090."""
import csv
import json
import os
from pathlib import Path
from PIL import Image
import numpy as np

JDJ_CSV = Path("/root/Workspace/jdj/top8_images_20261127/images.csv")
FLUX_CSV = Path("/root/Workspace/DiT/assets/flux-full/train.csv")
EVAL_CSV = Path("/root/Workspace/DiT/assets/remote96_eval_20261121/eval/eval_test200.csv")

def main():
    jdj_map = {}
    with open(JDJ_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            jdj_map[row["relative_path"]] = row

    eval_ids = set()
    with open(EVAL_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            eval_ids.add(row["img_id"])

    hit_jpg = 0
    miss_jpg = 0
    eval_overlap = 0
    sample_jpgs = []
    char_mismatch = 0
    char_mismatch_samples = []

    with open(FLUX_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["img_id"] in eval_ids:
                eval_overlap += 1
            if row["dataset_group"] != "new":
                continue
            sp = row["source_image_path"]
            # .../top8_binary_clean_v4_256/images/怀素/e9/xxx.png -> images/怀素/e9/xxx.png
            idx = sp.find("images/")
            rel = sp[idx:]
            jrow = jdj_map[rel]
            zpng = jrow["source_path"]
            zrel = zpng.replace("/root/Workspace/jdj/zitie_png/", "")
            zjpg = "/root/Workspace/jdj/zitie_jpg/zitie/" + os.path.splitext(zrel)[0] + ".jpg"
            if os.path.exists(zjpg):
                hit_jpg += 1
                if len(sample_jpgs) < 5:
                    im = Image.open(zjpg)
                    arr = np.array(im)
                    sample_jpgs.append({
                        "path": zjpg, "mode": im.mode, "shape": list(arr.shape),
                        "uniq": int(len(np.unique(arr))), "min": int(arr.min()), "max": int(arr.max())
                    })
            else:
                miss_jpg += 1
            # Check jdj original char vs flux csv char
            jchars = json.loads(jrow["char"])
            if row["character"] not in jchars:
                char_mismatch += 1
                if len(char_mismatch_samples) < 10:
                    char_mismatch_samples.append({
                        "img_id": row["img_id"],
                        "csv_char": row["character"],
                        "jdj_chars": jchars,
                        "work": jrow["works"],
                    })

    print(json.dumps({
        "new_hit_zitie_jpg": hit_jpg,
        "new_miss_zitie_jpg": miss_jpg,
        "eval200_id_overlap": eval_overlap,
        "jdj_char_mismatch_count": char_mismatch,
        "jdj_char_mismatch_samples": char_mismatch_samples,
        "sample_jpgs": sample_jpgs,
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
