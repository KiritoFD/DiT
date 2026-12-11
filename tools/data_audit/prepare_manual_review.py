#!/usr/bin/env python3
"""Render traceable five-way panels and a per-image queue for one P3 action."""
import argparse
import csv
import math
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/root/Workspace/DiT")
AUDIT = ROOT / "data_audit"
MASTER = AUDIT / "manifests/master.csv"
OUT = AUDIT / "manual_review"
TILE = 220
LABEL_H = 38
ROW_H = TILE + LABEL_H
PAGE_ROWS = 8
COLUMNS = ("raw_scan_path", "processed_path", "cleaned_path", "final_path", "std_glyph_path")
TITLES = ("RAW", "PREPROCESS", "KLEIN", "FINAL", "STD")


def thumb(path: str) -> Image.Image:
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 3:
        image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    height, width = image.shape[:2]
    scale = TILE / max(height, width)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    resized_image = Image.fromarray(resized)
    canvas = Image.new("RGB", (TILE, TILE), "white")
    canvas.paste(resized_image, ((TILE - resized_image.width) // 2, (TILE - resized_image.height) // 2))
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("unrecoverable_klein_corrupt", "restore_rejected_qc", "restore_failed_keep_orig"), required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    font_path = ROOT / "tools/fonts/SimHei.ttf"
    font = ImageFont.truetype(str(font_path), 16) if font_path.is_file() else ImageFont.load_default()
    with MASTER.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["repair_history"].split(":", 1)[0] == args.action]
    rows.sort(key=lambda row: int(row["img_id"]))
    assert rows
    fields = ["img_id", "writer", "script", "character_literal", "source_work", "source_group_id",
              "quality_flags", "repair_history", *COLUMNS, "review_status", "verdict", "confidence", "notes"]
    for row in rows:
        row["final_path"] = str(AUDIT / "cleaned_images" / f"{row['img_id']}.png")
        row.update(review_status="not_reviewed", verdict="", confidence="", notes="")
    manifest = OUT / f"{args.action}_review.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)

    for page, start in enumerate(range(0, len(rows), PAGE_ROWS)):
        batch = rows[start:start + PAGE_ROWS]
        sheet = Image.new("RGB", (TILE * len(COLUMNS), ROW_H * len(batch)), "white")
        draw = ImageDraw.Draw(sheet)
        for local, row in enumerate(batch):
            y = local * ROW_H
            label = f"{row['img_id']} | {row['writer']}·{row['script']} | {row['character_literal']}"
            draw.text((4, y + 2), label, fill="black", font=font)
            for column, title in enumerate(TITLES):
                x = column * TILE
                draw.text((x + 4, y + 20), title, fill=(30, 64, 120), font=font)
                sheet.paste(thumb(row[COLUMNS[column]]), (x, y + LABEL_H))
        path = OUT / f"{args.action}_{page:04d}.jpg"
        sheet.save(path, quality=92, optimize=True)
    print(f"manifest={manifest} rows={len(rows)} sheets={math.ceil(len(rows) / PAGE_ROWS)}")


if __name__ == "__main__":
    main()
