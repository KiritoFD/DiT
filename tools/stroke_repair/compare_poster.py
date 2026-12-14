"""Compose the fixed-noise parent versus repair-arm poster."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
parent = Image.open(ROOT / "runs/clean7_posters/clean7_pair_50000/output.png").convert("RGB")
refs = Image.open(ROOT / "runs/stroke_repair/poster_R0_2500/refs.png").convert("RGB")
candidate = Image.open(ROOT / "runs/stroke_repair/poster_R0_2500/output.png").convert("RGB")
parent_manifest = json.loads((ROOT / "runs/clean7_posters/clean7_pair_50000/manifest.json").read_text())
candidate_manifest = json.loads((ROOT / "runs/stroke_repair/poster_R0_2500/manifest.json").read_text())
assert parent_manifest["rows"] == candidate_manifest["rows"]
rows = candidate_manifest["rows"]
font_path = "C:/Windows/Fonts/msyh.ttc"
font = ImageFont.truetype(font_path, 22)
small = ImageFont.truetype(font_path, 16)
title_font = ImageFont.truetype(font_path, 30)
tile_size, cell_width, cell_height = 150, 170, 174
sheet = Image.new("RGB", (cell_width * 3 + 70, 118 + cell_height * 20), "#edf1f4")
draw = ImageDraw.Draw(sheet)
draw.rectangle((0, 0, sheet.width, 86), fill="#172f46")
draw.text((24, 14), "pred50k → R0 2.5K", font=title_font, fill="white")
draw.text((24, 54), "固定字符与噪声 · CFG 1 · Heun 50 · EMA", font=small, fill="white")
for column, label in enumerate(("训练参考", "pred50k 父点", "R0 2.5K")):
    draw.text((50 + column * cell_width, 96), label, font=font, fill="#172f46")
for group, slot in enumerate((3, 4, 7)):
    y = 132 + group * cell_height * 20
    if group:
        draw.line((0, y - 8, sheet.width, y - 8), fill="#9aa9b5", width=2)
    draw.text((8, y + 4), rows[slot][2].replace("_", "\n"), font=small, fill="#006456")
    for row_index in range(20):
        index = row_index * 8 + slot
        char = rows[index][1]
        draw.text((42, y + row_index * cell_height + 4), char, font=font, fill="#172f46")
        for column, image in enumerate((refs, parent, candidate)):
            x = 70 + column * cell_width
            yy = y + row_index * cell_height
            crop = image.crop((slot * 256, row_index * 256, (slot + 1) * 256, (row_index + 1) * 256))
            sheet.paste(crop.resize((tile_size, tile_size), Image.Resampling.LANCZOS), (x, yy))
output = ROOT / "docs/pred_bias/clean7/repair/R0_2500_compare.png"
output.parent.mkdir(parents=True, exist_ok=True)
sheet.save(output)
print(output)
