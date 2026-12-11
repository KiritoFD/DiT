"""Screen grayscale ink dilation of Qwen topology targets against their original GTs."""
import csv
import json
import sys
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.posttrain_1205_special.diagnostics.flux_hz_prompt_sweep import image_metrics, summarize

BASE = ROOT / "assets/flux-full"
SELECTED = BASE / "hz_flux_repair_20261206/selected_breaks.csv"
QWEN = BASE / "hz_qwen21_topology_full_20261206/train256"
OUT = BASE / "hz_qwen_stroke_align_screen_20261206"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
RADII = tuple(range(13))


def ink_fraction(gray):
    return float(np.mean(gray < 128))


def dilate_gray(gray, radius):
    if radius == 0:
        return gray.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(gray, kernel, iterations=1)


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def render_poster(rows, metric_map):
    variants = ["qwen_raw", "area_match", "area_match_gt_union", "dilate1", "dilate2", "dilate3", "dilate4"]
    labels = ["GT"] + variants
    cell, gap, margin, label_w = 180, 8, 18, 142
    header_h, row_h, footer_h = 100, 216, 45
    width = margin * 2 + label_w + len(labels) * (cell + gap) - gap
    height = header_h + len(rows) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 22)
    body_font = ImageFont.truetype(str(FONT), 15)
    small_font = ImageFont.truetype(str(FONT), 12)
    draw.text((margin, 10), "Qwen 拓扑目标 · 与原 GT 对齐笔画粗细筛查", font=title_font, fill="#152238")
    draw.text((margin, 43), "固定膨胀：1–4px；area_match 在 0–12px 中取最接近原 GT 二值墨量的半径。", font=body_font, fill="#536175")
    x = margin + label_w
    for label in labels:
        tw = draw.textlength(label, font=body_font)
        draw.text((x + (cell - tw) / 2, 76), label, font=body_font, fill="#152238")
        x += cell + gap
    provenance = []
    for row_i, row in enumerate(rows):
        iid = int(row["img_id"])
        y = header_h + row_i * row_h
        draw.multiline_text((margin, y + 20), f"{row['character']} · {iid}\nrank={row['break_rank']}", font=body_font, fill="#152238", spacing=5)
        x = margin + label_w
        gt_path = Path(row["current_gt_copy"])
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        gt_rgb = Image.fromarray(gt).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(gt_rgb, (x, y + 6))
        x += cell + gap
        sample = {"img_id": iid, "character": row["character"], "images": {"GT": str(gt_path)}}
        for variant in variants:
            path = OUT / f"{iid}_{variant}.png"
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 6))
            rec = metric_map[(iid, variant)]
            caption = f"IoU {rec['ink_iou']:.2f} · F {rec['frag_ratio']:.2f} · ink {rec['soft_ink_ratio']:.2f}"
            draw.text((x + 2, y + cell + 10), caption, font=small_font, fill="#334155")
            sample["images"][variant] = str(path)
            x += cell + gap
        provenance.append(sample)
    draw.text((margin, height - 31), "墨量接近不代表笔画/字形正确；所有加粗变体均为筛查候选，不自动进入训练集。", font=small_font, fill="#65748b")
    canvas.save(OUT / "poster.png")
    save_json(OUT / "poster.json", {"title": OUT.name, "samples": provenance})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with SELECTED.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))[:10]
    if len(rows) != 10:
        raise ValueError(f"Expected ten samples, got {len(rows)}")
    records = []
    for row in rows:
        iid = int(row["img_id"])
        gt = cv2.imread(row["current_gt_copy"], cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise FileNotFoundError(row["current_gt_copy"])
        source_path = QWEN / f"{iid}_topology_close.png"
        qwen = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if qwen is None:
            raise FileNotFoundError(source_path)
        target_fraction = ink_fraction(gt)
        raw_fraction = ink_fraction(qwen)
        candidates = {radius: dilate_gray(qwen, radius) for radius in RADII}
        matched_radius = min(RADII, key=lambda radius: abs(ink_fraction(candidates[radius]) - target_fraction))
        variants = {"qwen_raw": candidates[0], **{f"dilate{radius}": candidates[radius] for radius in range(1, 5)},
                    "area_match": candidates[matched_radius],
                    "area_match_gt_union": np.minimum(gt, candidates[matched_radius])}
        for variant, image in variants.items():
            path = OUT / f"{iid}_{variant}.png"
            Image.fromarray(image).save(path, compress_level=1)
        records.append({
            "img_id": iid,
            "character": row["character"],
            "break_rank": int(row["break_rank"]),
            "current_gt": row["current_gt_copy"],
            "qwen_input": str(source_path),
            "gt_ink_fraction": target_fraction,
            "qwen_ink_fraction": raw_fraction,
            "matched_radius": matched_radius,
            "matched_ink_fraction": ink_fraction(candidates[matched_radius]),
            "variants": list(variants),
        })
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    metric_rows = []
    metric_map = {}
    for row in rows:
        iid = int(row["img_id"])
        for variant in ["qwen_raw", "dilate1", "dilate2", "dilate3", "dilate4", "area_match", "area_match_gt_union"]:
            path = OUT / f"{iid}_{variant}.png"
            rec = image_metrics(path, Path(row["current_gt_copy"]), lpips_fn)
            rec.update({"img_id": iid, "character": row["character"], "variant": variant,
                        "break_rank": int(row["break_rank"])})
            metric_rows.append(rec)
            metric_map[(iid, variant)] = rec
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    by_variant = {variant: summarize([r for r in metric_rows if r["variant"] == variant])
                  for variant in ["qwen_raw", "dilate1", "dilate2", "dilate3", "dilate4", "area_match", "area_match_gt_union"]}
    summary = {
        "protocol": {"n": len(rows), "source": "current training GT", "operation": "grayscale erosion equals black-ink dilation",
                     "radii": list(RADII), "adaptive_rule": "choose radius minimizing absolute binary ink-area difference to GT", "accepted": 0},
        "samples": records,
        "by_variant": by_variant,
    }
    save_json(OUT / "summary.json", summary)
    render_poster(rows, metric_map)
    print(json.dumps({"samples": records, "by_variant": by_variant}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
