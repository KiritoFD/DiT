"""Compose fixed-noise CPU posters across repair rounds."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
base = ROOT / "runs/stroke_repair"
refs = Image.open(base / "poster_cpu_R0_5000/refs.png").convert("RGB")
parent = Image.open(base / "poster_cpu_parent/output.png").convert("RGB")
r0 = Image.open(base / "poster_cpu_R0_5000/output.png").convert("RGB")
r1 = Image.open(base / "poster_cpu_R1_5000/output.png").convert("RGB")
rows = json.loads((base / "poster_cpu_R0_5000/manifest.json").read_text())["rows"]
assert len(rows) == 24
font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
title = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 30)
cell_width, cell_height, tile = 170, 174, 150
sheet = Image.new("RGB", (cell_width * 4 + 70, 120 + cell_height * 24), "#edf1f4")
draw = ImageDraw.Draw(sheet)
draw.rectangle((0, 0, sheet.width, 86), fill="#172f46")
draw.text((24, 14), "pred50k → R0 → R1 5K  CPU", font=title, fill="white")
draw.text((24, 54), "8 字 · 同噪声 · CFG 1 · Heun 50 · CPU BF16", font=small, fill="white")
for column, label in enumerate(("训练参考", "pred50k 父点", "R0 5K", "R1 5K")):
    draw.text((50 + column * cell_width, 96), label, font=font, fill="#172f46")
for group, slot in enumerate((0, 1, 2)):
    y = 128 + group * cell_height * 8
    if group:
        draw.line((0, y - 8, sheet.width, y - 8), fill="#9aa9b5", width=2)
    draw.text((8, y + 4), rows[slot][2].replace("_", "\n"), font=small, fill="#006456")
    for row_index in range(8):
        index = row_index * 3 + group
        draw.text((42, y + row_index * cell_height + 4), rows[index][1], font=font, fill="#172f46")
        for column, image in enumerate((refs, parent, r0, r1)):
            x = 70 + column * cell_width
            yy = y + row_index * cell_height
            crop = image.crop((slot * 256, row_index * 256, (slot + 1) * 256, (row_index + 1) * 256))
            sheet.paste(crop.resize((tile, tile), Image.Resampling.LANCZOS), (x, yy))
output = ROOT / "docs/pred_bias/clean7/repair/R0_R1_5000_cpu_compare.png"
output.parent.mkdir(parents=True, exist_ok=True)
sheet.save(output)
print(output)
