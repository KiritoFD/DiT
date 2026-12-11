"""Run zero-touch geometric bridging on ten Song-Huizong break candidates."""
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

from tools.posttrain_1205_special.diagnostics.cv_geometric_bridge import geometric_bridge
from tools.posttrain_1205_special.diagnostics.flux_hz_prompt_sweep import image_metrics, summarize
from tools.posttrain_1205_special.diagnostics.run_hz_flux_repair import std_path

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def render_poster(rows, output):
    cell, gap, margin, label_w = 220, 10, 20, 185
    header_h, row_h, footer_h = 110, 260, 42
    labels = ["当前训练 GT", "CV 搭桥", "搭桥掩膜"]
    width = margin * 2 + label_w + len(labels) * (cell + gap) - gap
    height = header_h + len(rows) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 24)
    body_font = ImageFont.truetype(str(FONT), 17)
    small_font = ImageFont.truetype(str(FONT), 13)
    draw.text((margin, 12), "宋徽宗楷书断笔修复 · 零触碰几何搭桥", font=title_font, fill="#152238")
    draw.text((margin, 48), "只增加断口桥接墨迹；原图像素不变。STD 仅作合法笔画走廊门卫。", font=body_font, fill="#536175")
    x = margin + label_w
    for label in labels:
        tw = draw.textlength(label, font=body_font)
        draw.text((x + (cell - tw) / 2, 80), label, font=body_font, fill="#152238")
        x += cell + gap
    provenance = []
    for row_i, row in enumerate(rows):
        y = header_h + row_i * row_h
        iid = int(row["img_id"])
        draw.text((margin, y + 16), f"{row['character']} · rank={row['break_rank']} · score={row['break_score']:.2f}", font=body_font, fill="#152238")
        draw.text((margin, y + 48), f"img={iid}  cc {row['components_before']}→{row['components_after']}", font=small_font, fill="#334155")
        draw.text((margin, y + 74), f"bridges={row['bridges']} changed={row['changed_frac']:.4%}", font=small_font, fill="#334155")
        draw.text((margin, y + 100), f"Frag {row['frag_ratio']:.3f} / miss {row['missing_components']} / merge {row['merged_components']}", font=small_font, fill="#334155")
        x = margin + label_w
        current = Image.open(row["current_gt"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(current, (x, y + 6))
        x += cell + gap
        bridged = Image.open(row["bridged"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(bridged, (x, y + 6))
        x += cell + gap
        mask = Image.open(row["bridge_only"]).convert("L").resize((cell, cell), Image.Resampling.NEAREST)
        mask_rgb = Image.new("RGB", (cell, cell), "white")
        mask_rgb.paste((220, 30, 30), (0, 0), mask)
        canvas.paste(mask_rgb, (x, y + 6))
        provenance.append({"img_id": iid, "character": row["character"], "current": row["current_gt"],
                           "bridged": row["bridged"], "bridge_only": row["bridge_only"]})
    draw.text((margin, height - 30), "红色仅为新增桥接掩膜；最终输出是黑墨桥接，不是红色。", font=small_font, fill="#65748b")
    canvas.save(output)
    output.with_suffix(".json").write_text(json.dumps({"title": output.stem, "samples": provenance}, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-csv", type=Path, default=ROOT / "assets/flux-full/hz_flux_repair_20261206/selected_breaks.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets/flux-full/hz_flux_repair_20261206/cv_bridge_10")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-gap", type=int, default=12)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.selected_csv.open(encoding="utf-8-sig")))[:args.limit]
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    metric_rows = []
    for row in rows:
        iid = int(row["img_id"])
        current_path = Path(row["current_gt_copy"])
        current = np.asarray(Image.open(current_path).convert("L"))
        std = np.asarray(Image.open(std_path(row)).convert("L"))
        result = geometric_bridge(current, std, max_gap=args.max_gap)
        bridged_path = args.out_dir / f"{iid}_bridged.png"
        bridge_path = args.out_dir / f"{iid}_bridge_only.png"
        Image.fromarray(result.image, mode="L").save(bridged_path, compress_level=1)
        Image.fromarray(result.bridge_only, mode="L").save(bridge_path, compress_level=1)
        rec = image_metrics(bridged_path, current_path, lpips_fn)
        rec.update({"img_id": iid, "character": row["character"], "calligrapher": row["calligrapher"], "script": row["script"],
                    "break_rank": int(row["break_rank"]), "break_score": float(row["break_score"]),
                    "current_components": int(row["components"]), "current_gt": str(current_path),
                    "bridged": str(bridged_path), "bridge_only": str(bridge_path), **result.stats})
        metric_rows.append(rec)
        print(json.dumps({"img_id": iid, "character": row["character"], **result.stats}, ensure_ascii=False), flush=True)
    with (args.out_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    summary = summarize(metric_rows)
    summary.update({
        "rows": len(metric_rows),
        "components_reduced": sum(row["components_after"] < row["components_before"] for row in metric_rows),
        "components_equal": sum(row["components_after"] == row["components_before"] for row in metric_rows),
        "components_increased": sum(row["components_after"] > row["components_before"] for row in metric_rows),
        "total_bridges": sum(row["bridges"] for row in metric_rows),
        "all_only_darkened": all(row["only_darkened"] for row in metric_rows),
        "max_changed_frac": max(row["changed_frac"] for row in metric_rows),
        "mean_changed_frac": float(np.mean([row["changed_frac"] for row in metric_rows])),
        "max_gap": args.max_gap,
    })
    save_json(args.out_dir / "summary.json", summary)
    render_poster(metric_rows, args.out_dir / "poster.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
