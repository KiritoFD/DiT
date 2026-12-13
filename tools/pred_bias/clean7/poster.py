"""Layout the clean7 runs against identical single-image references."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tools.pred_bias.glyph.extract import descriptor

root = Path("runs/clean7_posters")
parser = argparse.ArgumentParser()
parser.add_argument("--history", action="store_true")
history = parser.parse_args().history
out = Path("docs/pred_bias/clean7") / ("history" if history else "posters")
out.mkdir(exist_ok=True, parents=True)
if history:
    steps = (10, 30, 40, 50)
    names = [f"clean7_pair_{k}000" for k in steps]
    titles = [f"S4 + Δv  {k}K" for k in steps]
else:
    names = ["clean7_40000", "clean7_pair_40000", "clean7_pair_50000"]
    titles = ["S4  40K", "S4 + Δv  40K", "S4 + Δv  50K"]
info = [json.loads((root / n / "manifest.json").read_text(encoding="utf8")) for n in names]
rows = info[0]["rows"]
assert len(rows) == 160 and all(m["rows"] == rows for m in info)
refs = Image.open(root / names[0] / "refs.png")
images = [Image.open(root / n / "output.png") for n in names]
navy = "#172f46"
teal = "#006456"


def label(draw, x, y, s, size, color=navy):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    draw.text((x, y), s, font=font, fill=color, anchor="mm")


def tile(sheet, i):
    x, y = i % 8 * 256, i // 8 * 256
    return sheet.crop((x, y, x + 256, y + 256))


def vector(im, i):
    return descriptor(np.asarray(tile(im, i).convert("L")))


scores = np.array([[float(vector(im, i) @ vector(refs, i)) for i in range(160)] for im in images])
assert np.isfinite(scores).all()
for k, im in enumerate(images):
    sheet = Image.new("RGB", (1576, 4270), "#e8eef1")
    d = ImageDraw.Draw(sheet)
    d.rectangle((0, 0, 1576, 118), fill=navy)
    label(d, 325, 39, "clean7    /    " + titles[k], 36, "white")
    label(d, 1160, 40, f"墨迹分布平均余弦   {scores[k].mean():.3f}", 29, "white")
    label(
        d,
        788,
        91,
        "EMA    ·    Heun 50    ·    CFG 1    ·    同字共用噪声    ·    格内数值与同书家同字训练参考比较，不代表分类准确率",
        21,
        "white",
    )
    for j in range(8):
        label(d, 151 + 190 * j, 151, rows[j][2].replace("_", " · "), 24, navy if j < 4 else teal)
    for i, (_, c, slot, _) in enumerate(rows):
        x, y = 60 + 190 * (i % 8), 181 + 204 * (i // 8)
        if i % 8 == 0:
            label(d, 29, y + 84, c, 30)
        sheet.paste(tile(im, i).resize((174, 174), Image.Resampling.LANCZOS), (x + 6, y))
        label(d, x + 93, y + 187, f"{scores[k, i]:.3f}", 17, teal)
    sheet.save(out / (names[k] + ".png"))
    print(names[k], scores[k].mean(), (np.asarray(im.convert("L")) < 128).mean())
width = 56 + 158 * (1 + len(images))
compare = Image.new("RGB", (2 * width, 1510), "#edf1f4")
d = ImageDraw.Draw(compare)
for col, slot in enumerate((0, 7)):
    x = col * width
    label(d, x + width // 2, 28, rows[slot][2].replace("_", " · "), 27, teal)
    for j, title in enumerate(["训练参考", *titles]):
        label(d, x + 132 + j * 158, 70, title, 19)
    for r, idx in enumerate((0, 1, 2, 8, 9, 12, 13, 14, 16)):
        i = idx * 8 + slot
        y = 94 + r * 157
        label(d, x + 28, y + 75, rows[i][1], 25)
        for j, im in enumerate([refs, *images]):
            compare.paste(tile(im, i).resize((152, 152), Image.Resampling.LANCZOS), (x + 55 + j * 158, y))
compare.save(out / "compare.png")
(out / "metrics.json").write_text(
    json.dumps(dict(runs=info, cosine=scores.tolist()), ensure_ascii=False), encoding="utf8"
)


if history:
    from .diagnose import metrics

    results = {}
    for name, im in zip(names, images, strict=True):
        stats = [metrics(np.asarray(tile(im, i).convert("L")), np.asarray(tile(refs, i))) for i in range(160)]
        results[name] = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    rng = np.random.default_rng(90)
    for i in range(1, len(images)):
        diff = (scores[i] - scores[i - 1]).reshape(20, 8).mean(1)
        delta = rng.choice(diff, (10000, 20)).mean(1)
        a, b = [np.asarray(im.convert("L")) < 128 for im in images[i - 1 : i + 1]]
        results[names[i]].update(
            chars_improved=int((diff > 0).sum()),
            delta_ci=np.quantile(delta, [0.025, 0.975]).tolist(),
            pooled_iou_previous=float((a & b).sum() / (a | b).sum()),
        )
    report = json.dumps(results, indent=2)
    (out / "summary.json").write_text(report)
    print(report)
