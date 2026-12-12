"""Rank literal variants against the active STD, then review both image sources."""

import csv
import json
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont
from run import load_gray, read_csv, shape, similarity

OUT = Path("runs/pred_bias_1212/flux_clean")
CFG = json.loads(Path("tools/pred_bias/binary/train/s4.json").read_text())
STD = Path(CFG["std_soft_root"])
EXTRA = Path("../DiT-serving-S4/assets/serving/std_bbox64_cjk_v2")


def glyph(sid, char):
    path = Path(sid) / f"U+{ord(char):05X}.png"
    return (STD if (STD / path).exists() else EXTRA) / path


@lru_cache(None)
def mask(sid, char):
    return shape(load_gray(glyph(sid, char)), bright=True)


def score(key):
    row = train[key]
    sid, old = row["script_id"], row["character"]
    views = [shape(load_gray(p)) for p in (row["image_path"], master[key]["cleaned_path"])]
    base = [similarity(v, mask(sid, old))[3] for v in views]
    for new in variants[old]:
        if new == old or not glyph(sid, new).exists():
            continue
        gains = [similarity(v, mask(sid, new))[3] - b for v, b in zip(views, base)]
        yield (min(gains), key, old, new, *gains)


def rank(key):
    return list(score(key))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    train = {r["img_id"]: r for r in read_csv(CFG["data_csv"])}
    master = {r["img_id"]: r for r in read_csv("data_audit/manifests/master.csv")}
    assert train.keys() == master.keys() and len(train) == 124486
    variants = json.loads((OUT / "trad.json").read_text())
    keys = [k for k, r in train.items() if r["character"] in variants]
    with Pool(12) as pool:
        ranked = sorted([x for batch in pool.map(rank, keys, chunksize=32) for x in batch], reverse=True)
    with (OUT / "rank.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["min_gain", "img_id", "old", "new", "binary_gain", "flux_gain"])
        writer.writerows(ranked)
    focus = [x for x in ranked if x[2] in "卜广尽"]
    selected = focus + [x for x in ranked if x not in focus][: 120 - len(focus)]
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 14, index=2)
    for start in (0, 60):
        sheet = Image.new("RGB", (1240, 1290), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (_, key, old, new, *_) in enumerate(selected[start : start + 60]):
            sid = train[key]["script_id"]
            x, y = i % 4 * 310, i // 4 * 86
            draw.text((x, y), f"{i + start}   {key}   {old} → {new}", fill="black", font=font)
            for j, p in enumerate(
                [master[key]["raw_scan_path"], master[key]["cleaned_path"], glyph(sid, old), glyph(sid, new)]
            ):
                a = load_gray(p)
                sheet.paste(Image.fromarray(255 - a if j >= 2 else a).resize((64, 64)), (x + j * 72, y + 21))
        sheet.save(OUT / f"rank{start}.png")
    print(len(keys), len(ranked), len(focus))
