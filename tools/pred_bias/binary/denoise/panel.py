import csv
import cv2
from PIL import Image, ImageDraw, ImageFont
from tools.pred_bias.binary.build import ROOT
from .export import OUT
from tools.pred_bias.binary.ink import binarize

ids = "1023499 1114425 1008280 1024801 1024791 1018146 1025105 1120728 1017927 361482 1025254 1024678 1041691 1027516 1056633 381562 407742 402687 1052154 1117214".split()
rows = {r["img_id"]: r for r in csv.DictReader(open("data_audit/manifests/master.csv")) if r["img_id"] in ids}
quality = {r["img_id"]: r for r in csv.DictReader((OUT / "quality.csv").open())}
status = {"keep": "保留", "review": "待复核", "reject": "剔除"}
sheet = Image.new("RGB", (1600, 10 * 156), "#e8eff4")
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16, index=2)
for i, k in enumerate(ids):
    r = rows[k]
    raw = cv2.imread(r["raw_scan_path"])
    v2, _ = binarize(raw)
    v4, _ = binarize(raw, denoise=True)
    x, y = i % 2 * 800, i // 2 * 156
    m = quality[k]
    assert (cv2.imread(m["image_path"], 0) == v4).all()
    draw.text(
        (x + 8, y + 53),
        f"{k}  {m['character']}\n{status[m['status']]}\nIoU {float(m['iou']):.2f}",
        font=font,
        fill="#15394a",
    )
    for j, (label, pic) in enumerate(
        zip(
            ["原扫描", "Flux", "原图 v2", "降噪版"],
            [Image.fromarray(raw[:, :, ::-1]), Image.open(r["cleaned_path"]), Image.fromarray(v2), Image.fromarray(v4)],
        )
    ):
        draw.text((x + 120 + 168 * j, y), label, font=font, fill="#164954")
        sheet.paste(pic.resize((128, 128)), (x + 120 + 168 * j, y + 24))
sheet.save(ROOT.parent / "denoise.png")
