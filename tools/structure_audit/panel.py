"""Export visual review panels for structural audit candidates."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def glyph_panel(image, ink_is_bright=False):
    if image.ndim == 3:
        image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    mask = image >= 128 if ink_is_bright else image < 128
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Empty glyph panel")
    crop = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = 128 / max(crop.shape)
    size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    canvas = np.full((128, 128), 255, np.uint8)
    top = (128 - size[1]) // 2
    left = (128 - size[0]) // 2
    if ink_is_bright:
        canvas[top:top + size[1], left:left + size[0]] = 255 - crop
    else:
        canvas[top:top + size[1], left:left + size[0]] = crop
    return Image.fromarray(canvas).convert("RGB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, default=Path("runs/pred_bias_1212/structure_audit_review_raw/review_structure.csv"))
    parser.add_argument("--train", type=Path, default=Path("runs/pred_bias_1212/raw_binary_v2/train_corrected.csv"))
    parser.add_argument("--std-root", type=Path, default=Path("/root/Workspace/DiT-serving-S4/assets/serving/std_bbox64_cjk_v2"))
    parser.add_argument("--out", type=Path, default=Path("runs/pred_bias_1212/structure_audit_review_raw/panels"))
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(args.train)
    records = read_csv(args.review)[:args.limit]
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    small = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 13)
    cols, cell_w, cell_h = 4, 400, 180
    for sheet_start in range(0, len(records), 20):
        batch = records[sheet_start:sheet_start + 20]
        canvas = Image.new("RGB", (cols * cell_w, 5 * cell_h), (18, 18, 18))
        draw = ImageDraw.Draw(canvas)
        for index, record in enumerate(batch):
            row_id = int(record["row_id"])
            gt = cv2.imread(rows[row_id]["image_path"], cv2.IMREAD_GRAYSCALE)
            std = cv2.imread(str(args.std_root / record["std_path"]), cv2.IMREAD_GRAYSCALE)
            alternative = None
            if record["alternative_path"]:
                alternative = cv2.imread(str(args.std_root / record["alternative_path"]), cv2.IMREAD_GRAYSCALE)
            cx = (index % cols) * cell_w
            cy = (index // cols) * cell_h
            alt_text = record["alternative_character"] or "-"
            label = f"{sheet_start + index + 1}. {record['character']} -> {alt_text}  {record['script']} {record['calligrapher']}  row={row_id}"
            draw.text((cx + 8, cy + 5), label, font=font, fill=(235, 235, 235))
            margin = float(record["alternative_margin"])
            detail = f"adj={float(record['adjusted_directional']):.3f}  margin={margin:+.3f}  aliases={record['source_aliases'] or '-'}"
            draw.text((cx + 8, cy + 27), detail, font=small, fill=(180, 180, 180))
            panels = [glyph_panel(gt), glyph_panel(std, True), glyph_panel(alternative, True) if alternative is not None else Image.new("RGB", (128, 128), (40, 40, 40))]
            for panel_index, image in enumerate(panels):
                canvas.paste(image, (cx + 8 + panel_index * 136, cy + 48))
            draw.text((cx + 8, cy + 163), "GT", font=small, fill=(255, 255, 255))
            draw.text((cx + 144, cy + 163), "LABEL STD", font=small, fill=(255, 255, 255))
            draw.text((cx + 280, cy + 163), "ALT STD", font=small, fill=(255, 255, 255))
        canvas.save(args.out / f"panel_{sheet_start // 20 + 1:02d}.png")
    print(f"exported {len(records)} rows to {args.out}")


if __name__ == "__main__":
    main()
