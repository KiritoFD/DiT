"""Render one local crop per synthetic defect type for direct training-data review."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.stroke_repair.repair_net import degrade, resolve_path

rows = list(csv.DictReader((ROOT / "assets/clean7/train.csv").open(encoding="utf-8-sig", newline="")))
chars = ("書", "其", "可", "人")
selected = [next(row for row in rows if row["character"] == char) for char in chars]
font_path = next(path for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                   "C:/Windows/Fonts/msyh.ttc") if Path(path).is_file())
font = ImageFont.truetype(font_path, 16)
tile = 192
row_height = tile + 36
sheet = Image.new("RGB", (tile * 4, 24 + row_height * len(selected)), "#eef1f3")
draw = ImageDraw.Draw(sheet)
for column, title in enumerate(("GT", "damaged", "defect ROI", "changed overlay")):
    draw.text((column * tile + 3, 3), title, font=font, fill="#172f46")
for index, row in enumerate(selected):
    with Image.open(resolve_path(row)) as image:
        clean = 1 - np.asarray(image.convert("L").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    examples = []
    for seed in range(256):
        operation = int(np.random.default_rng(seed).integers(4))
        damaged_example, mask_example = degrade(clean, np.random.default_rng(seed))
        changed_example = np.abs(clean - damaged_example) > 0.02
        if operation == index:
            examples.append((int(changed_example.sum()), seed, damaged_example, mask_example, changed_example))
    changed_count, seed, damaged, mask, changed = max(examples, key=lambda item: item[0])
    gray = np.clip((1 - clean) * 255, 0, 255).astype(np.uint8)
    damaged_gray = np.clip((1 - damaged) * 255, 0, 255).astype(np.uint8)
    roi = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    roi[mask > 0] = (220, 55, 55)
    overlay = np.repeat(gray[..., None], 3, axis=-1)
    overlay[changed] = (220, 55, 55)
    panels = (gray, damaged_gray, roi, overlay)
    y = 24 + index * row_height
    draw.text((3, y), f"{row['character']} op={index} seed={seed} changed={changed_count}",
              font=font, fill="#172f46")
    y += 32
    for column, image in enumerate(panels):
        sheet.paste(Image.fromarray(image).convert("RGB").resize((tile, tile)), (column * tile, y))
out = ROOT / "runs/stroke_repair/manual_review/synthetic_degradations.png"
out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(out)
print(out)
