"""Reference tiles from the same writer, independent of generated pixels."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def build_index():
    index = defaultdict(list)
    seen = set()
    with open("assets/clean7/train.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row["slot_name"], row["character"], "keep")
            index[key].append((row["img_id"], Path(row["image_path"])))
            seen.add(row["img_id"])
    with open("runs/pred_bias_1212/denoised_v1/quality.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["status"] == "review" or (row["status"] == "keep" and row["slot"].endswith("_草")):
                assert row["img_id"] not in seen
                index[row["slot"], row["character"], row["status"]].append((row["img_id"], Path(row["image_path"])))
    return index


def reference_sheet(index, writer, scripts, todo, background, columns, font_path):
    canvas = background.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(font_path, 23, index=2)
    small = ImageFont.truetype(font_path, 36, index=2)
    entries = []
    missing = []
    exact = 0
    choices = [(s, q) for q in ("keep", "review") for s in scripts]
    for i, ch in todo:
        x, y = 24 + i % columns * 266, 24 + i // columns * 266
        for script, status in choices:
            hits = index.get((writer + "_" + script, ch, status))
            if not hits:
                continue
            key, path = hits[0]
            with Image.open(path) as im:
                tile = Image.new("RGBA", im.size, (0, 0, 0, 0))
                tile.putalpha(im.convert("L").point(lambda p: 255 - p))
            canvas.paste(tile, (x, y))
            direct = script == scripts[0] and status == "keep"
            exact += int(direct)
            if not direct:
                note = (
                    ("其他书体·" if script != scripts[0] else "")
                    + script
                    + "书"
                    + (" 待复核" if status == "review" else "")
                )
                draw.text((x + 128, y + 254), note, anchor="mm", font=font, fill="#985118")
            entries.append(dict(position=i + 1, character=ch, img_id=key, script=script, status=status))
            break
        else:
            missing.append(ch)
            draw.text((x + 128, y + 128), ch + " · 暂无", anchor="mm", font=small, fill="#867f73")
    summary = f"{writer} · 同书体已筛选 {exact}/{len(todo)} · 补充参考 {len(entries) - exact} · 缺字 {len(missing)}"
    if missing:
        summary += "（" + "、".join(dict.fromkeys(missing)) + "）"
    return np.asarray(canvas), summary, entries
