"""Screen completed FLUX repair candidates and render a small review sample."""
import argparse
import csv
import json
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.posttrain_1205_special.diagnostics.flux_hz_prompt_sweep import image_metrics, summarize

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def render_current_vs_flux(rows, output):
    chosen = rows[:24]
    cell, gap, margin, label_w = 220, 10, 20, 185
    header_h, row_h, footer_h = 105, 255, 42
    width = margin * 2 + label_w + 2 * (cell + gap) - gap
    height = header_h + len(chosen) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 24)
    body_font = ImageFont.truetype(str(FONT), 17)
    small_font = ImageFont.truetype(str(FONT), 13)
    draw.text((margin, 12), "宋徽宗楷书断笔修复 · FLUX strict 采样筛查", font=title_font, fill="#152238")
    draw.text((margin, 48), "输入=当前训练 GT；只展示已完成候选；repair_like 需同时满足结构保持、墨量保留、无缺失、无错误合并。", font=body_font, fill="#536175")
    x = margin + label_w
    for label in ("当前训练 GT", "FLUX strict"):
        tw = draw.textlength(label, font=body_font)
        draw.text((x + (cell - tw) / 2, 78), label, font=body_font, fill="#152238")
        x += cell + gap
    provenance = []
    for row_i, row in enumerate(chosen):
        y = header_h + row_i * row_h
        iid = int(row["img_id"])
        draw.text((margin, y + 16), f"{row['character']} · rank={row['break_rank']} · score={row['break_score']:.2f}", font=body_font, fill="#152238")
        draw.text((margin, y + 46), f"img={iid}  cc {row['current_components']}→{row['pred_components']}", font=small_font, fill="#334155")
        draw.text((margin, y + 72), f"ret={row['ink_retention']:.2f} IoU={row['ink_iou']:.2f} miss={row['missing_components']} merge={row['merged_components']}", font=small_font, fill="#334155")
        status = "repair_like" if row["repair_like"] else ("unsafe" if row["unsafe"] else "no_repair")
        draw.text((margin, y + 98), status, font=small_font, fill="#1b6b3a" if row["repair_like"] else "#a02020")
        x = margin + label_w
        current = Image.open(row["current_gt"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(current, (x, y + 6))
        x += cell + gap
        candidate = Image.open(row["candidate"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(candidate, (x, y + 6))
        caption = f"S {row['ssim']:.3f} / I {row['ink_iou']:.3f} / F {row['frag_ratio']:.2f}"
        draw.text((x + 5, y + cell + 12), caption, font=small_font, fill="#334155")
        provenance.append({"img_id": iid, "character": row["character"], "status": status,
                           "current": row["current_gt"], "candidate": row["candidate"]})
    draw.text((margin, height - 30), "候选仅供筛查；未自动替换训练数据。", font=small_font, fill="#65748b")
    canvas.save(output)
    output.with_suffix(".json").write_text(json.dumps({"title": output.stem, "samples": provenance}, ensure_ascii=False, indent=2), encoding="utf-8")


def render_raw_rows(rows, output):
    chosen = [row for row in rows if int(row["raw_available"])][:16]
    if not chosen:
        return
    cell, gap, margin, label_w = 210, 10, 20, 180
    header_h, row_h, footer_h = 105, 250, 42
    width = margin * 2 + label_w + 3 * (cell + gap) - gap
    height = header_h + len(chosen) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 24)
    body_font = ImageFont.truetype(str(FONT), 17)
    small_font = ImageFont.truetype(str(FONT), 13)
    draw.text((margin, 12), "有原始 GT 的样本 · raw / current / FLUX strict", font=title_font, fill="#152238")
    draw.text((margin, 48), "用于判断候选是更接近原始 GT，还是仅保持当前训练 GT。", font=body_font, fill="#536175")
    x = margin + label_w
    for label in ("原始 GT", "当前训练 GT", "FLUX strict"):
        tw = draw.textlength(label, font=body_font)
        draw.text((x + (cell - tw) / 2, 78), label, font=body_font, fill="#152238")
        x += cell + gap
    for row_i, row in enumerate(chosen):
        y = header_h + row_i * row_h
        iid = int(row["img_id"])
        draw.text((margin, y + 16), f"{row['character']} · img={iid}", font=body_font, fill="#152238")
        draw.text((margin, y + 48), f"current→raw IoU {row['current_vs_raw_ink_iou']:.3f}", font=small_font, fill="#334155")
        draw.text((margin, y + 74), f"flux→raw IoU {row['raw_ref_ink_iou']:.3f}", font=small_font, fill="#334155")
        x = margin + label_w
        for path in (row["raw_gt"], row["current_gt"], row["candidate"]):
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 6))
            x += cell + gap
    draw.text((margin, height - 30), "raw 缺失的样本不在此图；完整指标见 metrics.csv。", font=small_font, fill="#65748b")
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-csv", type=Path, default=ROOT / "assets/flux-full/hz_flux_repair_20261206/selected_breaks.csv")
    parser.add_argument("--candidates", type=Path, default=ROOT / "assets/flux-full/hz_flux_repair_20261206/flux_candidates")
    parser.add_argument("--prompt", default="strict")
    parser.add_argument("--sample", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets/flux-full/hz_flux_repair_20261206/screen_strict")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_rows = list(csv.DictReader(args.selected_csv.open(encoding="utf-8-sig")))
    rows = []
    for row in source_rows:
        iid = int(row["img_id"])
        candidate = args.candidates / "train256" / f"{iid}_{args.prompt}.png"
        metadata = args.candidates / "metadata" / f"{iid}_{args.prompt}.json"
        if candidate.is_file() and metadata.is_file():
            rows.append(row)
    if not rows:
        raise ValueError("No completed candidates")
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    metric_rows = []
    for row in rows:
        iid = int(row["img_id"])
        current = Path(row["current_gt_copy"])
        candidate = args.candidates / "train256" / f"{iid}_{args.prompt}.png"
        rec = image_metrics(candidate, current, lpips_fn)
        rec.update({"img_id": iid, "character": row["character"], "calligrapher": row["calligrapher"], "script": row["script"],
                    "break_rank": int(row["break_rank"]), "break_score": float(row["break_score"]),
                    "current_components": int(row["components"]), "current_tiny_components_lt50": int(row["tiny_components_lt50"]),
                    "raw_available": int(row["raw_available"]), "current_gt": str(current), "candidate": str(candidate),
                    "raw_gt": row["raw_path"]})
        if int(row["raw_available"]):
            raw_rec = image_metrics(candidate, Path(row["raw_path"]), lpips_fn)
            current_raw_rec = image_metrics(current, Path(row["raw_path"]), lpips_fn)
            for key, value in raw_rec.items():
                rec[f"raw_ref_{key}"] = value
            for key, value in current_raw_rec.items():
                rec[f"current_vs_raw_{key}"] = value
        repair_like = (rec["pred_components"] < rec["current_components"] and rec["ink_iou"] >= 0.70
                       and rec["ink_retention"] >= 0.85 and rec["missing_components"] == 0 and rec["merged_components"] == 0)
        unsafe = (rec["ink_iou"] < 0.70 or rec["ink_retention"] < 0.85
                  or rec["missing_components"] > 0 or rec["merged_components"] > 0)
        rec["repair_like"] = int(repair_like)
        rec["unsafe"] = int(unsafe)
        metric_rows.append(rec)
    with (args.out_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    summary = summarize(metric_rows)
    summary.update({"completed": len(metric_rows), "repair_like": sum(row["repair_like"] for row in metric_rows),
                    "repair_like_frac": sum(row["repair_like"] for row in metric_rows) / len(metric_rows),
                    "unsafe": sum(row["unsafe"] for row in metric_rows),
                    "unsafe_frac": sum(row["unsafe"] for row in metric_rows) / len(metric_rows),
                    "raw_available": sum(row["raw_available"] for row in metric_rows)})
    save_json(args.out_dir / "summary.json", summary)
    sample_rows = (sorted([row for row in metric_rows if row["repair_like"]], key=lambda row: -row["break_score"])[:args.sample // 3]
                   + sorted([row for row in metric_rows if row["unsafe"]], key=lambda row: -row["break_score"])[:args.sample // 3]
                   + metric_rows[:args.sample - 2 * (args.sample // 3)])
    seen = set()
    sample_rows = [row for row in sample_rows if not (row["img_id"] in seen or seen.add(row["img_id"]))]
    render_current_vs_flux(sample_rows, args.out_dir / "poster_sample.png")
    render_raw_rows(metric_rows, args.out_dir / "poster_raw16.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
