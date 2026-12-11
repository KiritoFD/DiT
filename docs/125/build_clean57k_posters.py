"""Render clean57k vs pair110 posters from already-generated eval PNGs."""
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/125"
ASSETS = DOC / "assets/clean57k_poster"
METRICS = DOC / "assets/clean57k_eval"
FONT = ROOT / "tools/fonts/SimHei.ttf"
ARMS = [("pair110", "pair110"), ("clean112500", "112500"), ("clean115000", "115000")]
SONG_KAI_SUPPORT = {"持": 1, "樂": 1, "穡": 0, "紈": 0, "荷": 1, "藏": 1, "調": 1, "輶": 0, "駭": 2}


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["img_id"]): row for row in csv.DictReader(stream)}


def load_image(path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError(f"Expected 256x256 PNG: {path} {image.size}")
        return image.convert("RGB")


def render(name, selected, title, subtitle):
    source = list(csv.DictReader((ROOT / "assets/new8_20261115/eval/eval_test200.csv").open(encoding="utf-8-sig")))
    data = {arm: load_rows(METRICS / f"eval_{file}.csv") for arm, file in ARMS}
    labels = ["GT"] + [label for _, label in ARMS]
    cell, label_w, gap, margin = 210, 235, 12, 24
    header_h, row_h, footer_h = 150, 258, 70
    width = margin * 2 + label_w + len(labels) * (cell + gap) - gap
    height = header_h + len(selected) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 30)
    body_font = ImageFont.truetype(str(FONT), 21)
    small_font = ImageFont.truetype(str(FONT), 16)
    draw.text((margin, 20), title, font=title_font, fill="#152238")
    draw.text((margin, 65), subtitle, font=body_font, fill="#536175")
    draw.text((margin, 100), "格下：SSIM / Ink-IoU / Frag；同一固定噪声、EMA、Heun50、CFG1。", font=small_font, fill="#65748b")
    x = margin + label_w
    colors = ["#152238", "#1b6b3a", "#a15c00", "#a02020"]
    for label, color in zip(labels, colors):
        label_x = x + (cell - draw.textlength(label, font=body_font)) / 2
        draw.text((label_x, 122), label, font=body_font, fill=color)
        x += cell + gap

    provenance = []
    for row_i, idx in enumerate(selected):
        row = source[idx]
        y = header_h + row_i * row_h
        if row_i == 0 or (source[selected[row_i - 1]]["calligrapher"], source[selected[row_i - 1]]["script"]) != (row["calligrapher"], row["script"]):
            draw.line((0, y, width, y), fill="#8fa0b5", width=2)
        label = f"{row['calligrapher']} · {row['script']} · {row['character']}\nidx={idx}  img={row['img_id']}"
        draw.multiline_text((margin, y + 35), label, font=body_font, fill="#152238", spacing=8)
        record = {"idx": idx, "img_id": int(row["img_id"]), "calligrapher": row["calligrapher"],
                  "script": row["script"], "character": row["character"]}
        if row["calligrapher"] == "宋徽宗":
            count = SONG_KAI_SUPPORT[row["character"]]
            status = "seen" if count else "unseen"
            draw.text((margin, y + 150), f"{status} · 本槽={count}", font=small_font,
                      fill="#1b6b3a" if count else "#a02020")
            record.update(training_status=status, exact_slot_count=count)
        gt_path = ASSETS / "pair110" / f"gt{idx}.png"
        gt = load_image(gt_path)
        x = margin + label_w
        canvas.paste(gt.resize((cell, cell), Image.Resampling.LANCZOS), (x, y + 10))
        draw.text((x + 60, y + 226), "GT", font=small_font, fill="#555555")
        x += cell + gap
        image_paths = {"GT": str(gt_path)}
        for arm, arm_label in ARMS:
            path = ASSETS / arm / f"g{idx}.png"
            image = load_image(path)
            if ImageChops.difference(gt, load_image(ASSETS / arm / f"gt{idx}.png")).getbbox():
                raise ValueError(f"GT mismatch at idx={idx} arm={arm}")
            canvas.paste(image.resize((cell, cell), Image.Resampling.LANCZOS), (x, y + 10))
            rec = data[arm][int(row["img_id"])]
            caption = f"{float(rec['ssim']):.3f} / {float(rec['ink_iou']):.3f} / {float(rec['frag_ratio']):.2f}"
            draw.text((x + 18, y + 226), caption, font=small_font, fill="#555555")
            image_paths[arm_label] = str(path)
            x += cell + gap
        provenance.append({**record, "images": image_paths})

    draw.text((margin, height - 45), "Display resize only; no crop, alignment, thresholding or stroke correction. eval200 is a reused diagnostic panel.",
              font=small_font, fill="#65748b")
    output = DOC / name
    canvas.save(output)
    output.with_suffix(".json").write_text(json.dumps({"title": title, "n": len(selected), "samples": provenance},
                                                       ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def main():
    source = list(csv.DictReader((ROOT / "assets/new8_20261115/eval/eval_test200.csv").open(encoding="utf-8-sig")))
    huizong = [i for i, row in enumerate(source) if row["calligrapher"] == "宋徽宗" and row["script"] == "楷"]
    hard = [i for i, row in enumerate(source) if row["calligrapher"] == "欧阳询" and row["script"] == "楷" and row["character"] in ("乘", "冠")]
    huaisu = [i for i, row in enumerate(source) if row["calligrapher"] == "怀素" and row["script"] == "草"]
    outputs = [
        render("clean57k_huizong_kai9_poster_20261206.png", huizong + hard,
               "Clean57k 专项后训练 · 宋徽宗楷书 9 例 + 乘/冠",
               "pair110 vs clean57k 112.5k / 115k；仅保留宋徽宗楷书评测项。"),
        render("clean57k_huaisu_poster_20261206.png", huaisu,
               "Clean57k 专项后训练 · 怀素草书全 25 例",
               "pair110 vs clean57k 112.5k / 115k；重点看碎裂、墨量与骨架变化。"),
    ]
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
