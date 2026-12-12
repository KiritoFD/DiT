"""Equal-slot random check and a separate targeted variant review."""

from collections import defaultdict
import random
from PIL import Image, ImageDraw, ImageFont, ImageOps
from .verify import BASE, SRC, WORK, read, write

rows = {r["img_id"]: r for r in read(SRC / "train.csv") if r["script"] != "草"}
masters = {r["img_id"]: r for r in read("data_audit/manifests/master.csv")}
groups = defaultdict(list)
for key, r in rows.items():
    groups[r["slot_name"]].append(key)
rng = random.Random(90)
sample = [k for slot in sorted(groups) for k in rng.sample(groups[slot], 10)]
bank = BASE / "raw_binary_v3/std_bbox64"
font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 15, index=2)
sheet = Image.new("RGB", (1680, 8 * 104), "#edf3f5")
draw = ImageDraw.Draw(sheet)
for i, k in enumerate(sample):
    r = rows[k]
    x, y = i % 10 * 168, i // 10 * 104
    draw.text((x, y), r["slot_name"] + " " + r["character"] + " " + k, font=font, fill="#16445a")
    std = bank / r["script_id"] / f"U+{ord(r['character']):05X}.png"
    sheet.paste(Image.open(r["image_path"]).resize((80, 80)), (x, y + 22))
    sheet.paste(ImageOps.invert(Image.open(std).convert("L")).resize((80, 80)), (x + 81, y + 22))
sheet.save(WORK / "sample.png")
write(WORK / "sample.csv", [dict(img_id=k, slot=rows[k]["slot_name"], character=rows[k]["character"]) for k in sample])
choices = {}
for f in sorted(read(BASE / "flux_clean/features.csv"), key=lambda r: float(r["dual"])):
    k = f["img_id"]
    if (
        k in rows
        and f["old"] == rows[k]["character"]
        and (
            f["number"] == "1"
            or f["old"] in "书东乐广卜尽学门齐乱义国发体礼马长风动为万与车见开飞气无云尔实爱来画后叶龙会点头"
        )
    ):
        choices[k] = f
sheet = Image.new("RGB", (1200, 10 * 96), "white")
draw = ImageDraw.Draw(sheet)
picks = sorted(choices.values(), key=lambda f: float(f["dual"]), reverse=True)[:60]
for i, f in enumerate(picks):
    k = f["img_id"]
    x, y = i % 6 * 200, i // 6 * 96
    draw.text((x, y), f"{k}  {f['old']} / {f['new']}", font=font, fill="#204960")
    for j, p in enumerate([masters[k]["raw_scan_path"], rows[k]["image_path"]]):
        sheet.paste(Image.open(p).resize((74, 74)), (x + 83 * j, y + 21))
sheet.save(WORK / "risk.png")
write(WORK / "risk.csv", picks)
