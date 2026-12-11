"""Render a pair110 vs Huizong-specific Qwen topology-mix model poster."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont

BASE = ROOT / "assets/flux-full"
RUN = BASE / "runs/S4_top8_flux_full_posttrain_1206_hz_qwen_topology_mix50"
PAIR = BASE / "runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/gpu_eval_110000"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
INDICES = list(range(95, 104))


def load_column(label, root, step):
    with (root / "eval_stdskel_batch.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {int(row["img_id"]): row for row in csv.DictReader(stream)}
    complete = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    if complete["identity"]["step"] != step:
        raise ValueError(f"Unexpected step in {root}")
    return {
        "label": label,
        "directory": root / "eval_samples_ctrl" / f"step{step:07d}" / "eval200fix",
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/125/assets/hz_qwen_posttrain_poster_20261206.png")
    parser.add_argument("--target-label", default="Qwen topology")
    args = parser.parse_args()
    run = args.run
    columns = [
        load_column("pair110 baseline", PAIR, 110000),
        load_column("mix50 · matched 115k", run / "gpu_eval_115000", 115000),
        load_column("matched + VAE9k", run / "gpu_eval_115000_vae9k", 115000),
    ]
    first = columns[0]
    records = [next(row for row in first["rows"].values() if int(row["idx"]) == idx) for idx in INDICES]
    labels = ["GT"] + [column["label"] for column in columns]
    cell, gap, margin, label_w = 230, 12, 24, 210
    header_h, row_h, footer_h = 140, 270, 58
    width = margin * 2 + label_w + len(labels) * (cell + gap) - gap
    height = header_h + len(records) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 28)
    body_font = ImageFont.truetype(str(FONT), 18)
    small_font = ImageFont.truetype(str(FONT), 14)
    draw.text((margin, 16), "宋徽宗楷书 · 专用后训练视觉对照", font=title_font, fill="#152238")
    draw.text((margin, 58), f"pair110 vs 50% 宋徽宗 mix（25% 原 GT + 25% {args.target_label}）· Heun50 / CFG1 / EMA", font=body_font, fill="#536175")
    draw.text((margin, 92), "eval200fix 是复用诊断面板；按原尺寸采样，展示缩放，不做裁切、配准或笔画修正。", font=small_font, fill="#65748b")
    x = margin + label_w
    for label in labels:
        tw = draw.textlength(label, font=body_font)
        draw.text((x + (cell - tw) / 2, 116), label, font=body_font, fill="#152238")
        x += cell + gap
    provenance = []
    for row_i, row in enumerate(records):
        idx = int(row["idx"])
        iid = int(row["img_id"])
        y = header_h + row_i * row_h
        draw.multiline_text((margin, y + 30), f"宋徽宗 · 楷 · {row['char']}\nimg={iid} · idx={idx}", font=body_font, fill="#152238", spacing=6)
        x = margin + label_w
        gt_path = first["directory"] / f"gt{idx}.png"
        with Image.open(gt_path) as image:
            gt = image.convert("RGB")
        canvas.paste(gt.resize((cell, cell), Image.Resampling.LANCZOS), (x, y + 8))
        x += cell + gap
        images = {"GT": str(gt_path)}
        for column in columns:
            image_path = column["directory"] / f"g{idx}.png"
            with Image.open(image_path) as image:
                generated = image.convert("RGB")
            if generated.size != gt.size:
                raise ValueError(f"Size mismatch for {image_path}: {generated.size} != {gt.size}")
            canvas.paste(generated.resize((cell, cell), Image.Resampling.LANCZOS), (x, y + 8))
            metric = column["rows"][iid]
            caption = f"S {float(metric['ssim']):.3f} / I {float(metric['ink_iou']):.3f} / F {float(metric['frag_ratio']):.2f} / Ink {float(metric['soft_ink_ratio']):.2f}"
            draw.text((x + 4, y + 240), caption, font=small_font, fill="#334155")
            images[column["label"]] = str(image_path)
            x += cell + gap
        provenance.append({"img_id": iid, "idx": idx, "character": row["char"], "images": images})
    draw.text((margin, height - 36), "GT 图像与三档输出属于同一固定输入；画质与完成度的判断结合图像和 per-row 指标，不以单个像素指标定优劣。", font=small_font, fill="#65748b")
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    output.with_suffix(".json").write_text(json.dumps({"title": "Song-Huizong Kai Qwen topology mix50 post-training", "samples": provenance}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
