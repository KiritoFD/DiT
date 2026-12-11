#!/usr/bin/env python3
"""Quick metadata inspection for P5 (eval_test200 schema, jdj_multi_char, VAE path)."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

DIT_ROOT = Path("/root/Workspace/DiT")
STD_ROOT = DIT_ROOT / "assets/top8_merged_20261127/std_bbox64"
EVAL_CSV = DIT_ROOT / "assets/remote96_eval_20261121/eval/eval_test200.csv"
MASTER_CSV = DIT_ROOT / "data_audit/manifests/master.csv"

with open(EVAL_CSV, "r", encoding="utf-8-sig", newline="") as f:
    er = list(csv.DictReader(f))
print("eval200 rows:", len(er), "cols:", list(er[0].keys()))
print("eval200 sample:", er[0])
exist_cnt = 0
for r in er:
    p = r.get("image_path", "")
    if p and not os.path.isabs(p):
        p = str(DIT_ROOT / p)
    if p and os.path.exists(p):
        exist_cnt += 1
print("eval200 image_path exists:", exist_cnt, "/", len(er))

# Also check if eval200 images live somewhere else if exist_cnt < len(er)
if exist_cnt < len(er):
    eval_dir = EVAL_CSV.parent
    print("eval dir contents:", os.listdir(eval_dir))

multi = 0
alt_std_avail = 0
pairs = Counter()
with open(MASTER_CSV, "r", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r["jdj_multi_char"] == "1":
            multi += 1
            chs = json.loads(r["jdj_chars_json"])
            sid = r["script_id"]
            avail = [c for c in chs if len(c) == 1 and (STD_ROOT / sid / f"U+{ord(c):05X}.png").exists()]
            if len(avail) >= 2:
                alt_std_avail += 1
            pairs[(r["character_literal"], tuple(chs[:4]))] += 1

print("multi_char rows:", multi, "alt_std_avail>=2:", alt_std_avail)
print("top 20 multi pairs:", pairs.most_common(20))

# Check VAE model & existing latent encoder script on 3090
vae_cands = [
    DIT_ROOT / "pretrained_models/sd-vae-ft-ema",
    Path("/root/Workspace/pretrained_models/sd-vae-ft-ema"),
    Path("/root/Workspace/DiT/assets/flux-full/latents"),
]
for vc in vae_cands:
    print("path check:", vc, "exists=", vc.exists())
    if vc.exists() and vc.is_dir():
        print("  entries:", sorted(os.listdir(vc))[:10])
