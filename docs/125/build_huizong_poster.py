"""Build the docs/125 Huizong eval and training-data posters from archived PNGs."""
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/125"
FONT = ROOT / "tools/fonts/SimHei.ttf"
ARMS = ["100k", "env103", "env110", "pair103", "pair110"]
EVAL_ZIPS = {arm: DOC / f"assets/huizong_eval_{arm}.zip" for arm in ARMS}
TRAIN_ZIP = DOC / "assets/huizong_train_panel.zip"
LABELS = ["GT", "100k Base", "env 103k", "env 110k", "pair 103k", "pair 110k"]
METRICS = ["ssim", "lpips", "ink_iou", "skel_iou", "frag_ratio", "soft_ink_ratio"]


def zip_csv(path, name):
    with zipfile.ZipFile(path) as archive:
        return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def zip_image(path, name):
    with zipfile.ZipFile(path) as archive:
        return Image.open(io.BytesIO(archive.read(name)))


def font(size):
    return ImageFont.truetype(str(FONT), size)


def fit(image, size):
    return image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def build_eval():
    source = list(csv.DictReader((ROOT / "assets/new8_20261115/eval/eval_test200.csv").open(encoding="utf-8-sig")))
    rows = [(i, row) for i, row in enumerate(source) if row["calligrapher"] == "宋徽宗" and row["script"] == "楷"]
    data = {}
    for arm in ARMS:
        batch = zip_csv(EVAL_ZIPS[arm], "eval_stdskel_batch.csv")
        data[arm] = {int(row["img_id"]): row for row in batch}
    support = {(95, "持"): 1, (96, "樂"): 1, (97, "穡"): 0, (98, "紈"): 0,
               (99, "荷"): 1, (100, "藏"): 1, (101, "調"): 1, (102, "輶"): 0,
               (103, "駭"): 2}
    tile, label_w, header_h, row_h, margin = 250, 250, 150, 300, 18
    width = label_w + 6 * (tile + margin) + margin
    height = header_h + len(rows) * row_h + 70
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 20), "宋徽宗 · eval200 楷书 9 例 · 100k vs std_envelope / pair", font=font(34), fill="black")
    draw.text((margin, 70), "同一源 CSV / 固定噪声 / EMA / Heun50 / CFG1；仅保留楷书 9 例。格下：SSIM / Ink-IoU。", font=font(20), fill="#444444")
    draw.text((margin, 105), "宋徽宗训练集样本单独列示；本 Poster 不包含草书评测项。", font=font(20), fill="#444444")
    x = label_w + margin
    for label in LABELS:
        draw.text((x + 35, 125), label, font=font(22), fill="black")
        x += tile + margin
    for row_i, (idx, row) in enumerate(rows):
        y = header_h + row_i * row_h
        draw.line((0, y, width, y), fill="#cccccc", width=1)
        label = f"{row['script']} · {row['character']}\nidx={idx} id={row['img_id']}"
        count = support[(idx, row["character"])]
        label += f"\n{'seen' if count else 'unseen'} · 精确格={count}"
        draw.multiline_text((margin, y + 55), label, font=font(21), fill="black", spacing=8)
        gt = zip_image(EVAL_ZIPS["100k"], f"gt{idx}.png")
        x = label_w + margin
        canvas.paste(fit(gt, tile), (x, y + 25))
        draw.text((x + 60, y + 278), "GT", font=font(18), fill="#555555")
        x += tile + margin
        for arm in ARMS:
            image = zip_image(EVAL_ZIPS[arm], f"g{idx}.png")
            canvas.paste(fit(image, tile), (x, y + 25))
            rec = data[arm][int(row["img_id"])]
            caption = f"{float(rec['ssim']):.3f} / {float(rec['ink_iou']):.3f}"
            draw.text((x + 55, y + 278), caption, font=font(18), fill="#555555")
            x += tile + margin
    draw.text((margin, height - 45), "Source: 3090/4090 archived eval200 PNG + eval_stdskel_batch.csv; no crop/alignment/threshold/stroke correction.", font=font(17), fill="#555555")
    out = DOC / "huizong_eval_kai9_20261205.png"
    canvas.save(out)
    return out


def build_train():
    with zipfile.ZipFile(TRAIN_ZIP) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    columns = [("原图 Source", "source"), ("早期 Klein", "early_klein"),
               ("当前训练目标", "target"), ("恢复候选 v2", "restored_v2")]
    tile, label_w, header_h, row_h, margin = 300, 250, 140, 345, 18
    width = label_w + 4 * (tile + margin) + margin
    height = header_h + len(manifest) * row_h + 70
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 20), "宋徽宗 · 训练集 9 例 · 原图 / Klein / 当前目标 / 恢复候选", font=font(32), fill="black")
    draw.text((margin, 70), "训练 GT 不是模型生成；v2 恢复候选尚未验收。用于检查数据管线和字形完整性。", font=font(20), fill="#444444")
    x = label_w + margin
    for label, _ in columns:
        draw.text((x + 55, 100), label, font=font(22), fill="black")
        x += tile + margin
    for row_i, row in enumerate(manifest):
        y = header_h + row_i * row_h
        draw.line((0, y, width, y), fill="#cccccc", width=1)
        iid = str(row["img_id"])
        label = f"楷 · {row['character']}\nid={iid}\ncohort={row['cohort']}\nseen · 训练集=1"
        draw.multiline_text((margin, y + 65), label, font=font(22), fill="black", spacing=8)
        x = label_w + margin
        for _, folder in columns:
            image = zip_image(TRAIN_ZIP, f"{folder}/{iid}.png")
            canvas.paste(fit(image, tile), (x, y + 20))
            x += tile + margin
    draw.text((margin, height - 45), "Source paths and IDs: assets/huizong_train_panel.zip:manifest.json. Display resize only; no alignment or stroke correction.", font=font(17), fill="#555555")
    out = DOC / "huizong_train_20261205.png"
    canvas.save(out)
    return out


def build_metrics():
    source = list(csv.DictReader((ROOT / "assets/new8_20261115/eval/eval_test200.csv").open(encoding="utf-8-sig")))
    selected = [(i, row) for i, row in enumerate(source) if row["calligrapher"] == "宋徽宗" and row["script"] == "楷"]
    data = {}
    for arm in ARMS:
        rows = zip_csv(EVAL_ZIPS[arm], "eval_stdskel_batch.csv")
        data[arm] = {int(row["img_id"]): row for row in rows}
    ids = [int(row["img_id"]) for _, row in selected]
    result = {"kai_9": {"n": len(ids), "means": {}, "wins_vs_100k": {}}}
    for arm in ARMS:
        result["kai_9"]["means"][arm] = {
            metric: float(np.mean([float(data[arm][iid][metric]) for iid in ids]))
            for metric in METRICS
        }
    for arm in ("env103", "env110", "pair103", "pair110"):
        wins = {}
        for metric in METRICS:
            better = (lambda a, b: a < b) if metric in ("lpips", "frag_ratio") else (lambda a, b: a > b)
            wins[metric] = sum(better(float(data[arm][iid][metric]), float(data["100k"][iid][metric])) for iid in ids)
        result["kai_9"]["wins_vs_100k"][arm] = wins
    out = DOC / "assets/metrics/huizong_summary_20261205.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build_metrics())
    print(build_eval())
    print(build_train())
