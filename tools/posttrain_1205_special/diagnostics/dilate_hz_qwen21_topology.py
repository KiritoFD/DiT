"""Apply 1-pixel ink dilation to Qwen-Image-2.1 Turbo topology-close candidates."""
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

SOURCE = ROOT / "assets/flux-full/hz_qwen21_repair_20261206"
SELECTED = ROOT / "assets/flux-full/hz_flux_repair_20261206/selected_breaks.csv"
OUT = ROOT / "assets/flux-full/hz_qwen21_repair_20261206/dilate1"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
VARIANTS = ("topology_close", "topology_close_dilate1", "topology_close_dilate1_union")
LABELS = {
    "topology_close": "拓扑闭合原图",
    "topology_close_dilate1": "膨胀 1px",
    "topology_close_dilate1_union": "膨胀 1px + GT 取墨并集",
}


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot decode {path}")
    if gray.shape != (256, 256):
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return gray


def render_poster(rows, metric_map):
    cell, gap, margin, label_w = 230, 10, 20, 180
    header_h, row_h, footer_h = 110, 270, 42
    width = margin * 2 + label_w + 4 * (cell + gap) - gap
    height = header_h + len(rows) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 24)
    body_font = ImageFont.truetype(str(FONT), 17)
    small_font = ImageFont.truetype(str(FONT), 13)
    draw.text((margin, 12), "Qwen-Image-2.1 Turbo · 拓扑闭合候选 · 1px 像素膨胀", font=title_font, fill="#152238")
    draw.text((margin, 48), "膨胀作用于 256×256 墨迹：3×3 椭圆核灰度腐蚀；并集仅保留比 GT 更暗的像素。", font=body_font, fill="#536175")
    x = margin + label_w
    for label in ("当前训练 GT",) + tuple(LABELS[key] for key in VARIANTS):
        tw = draw.textlength(label, font=body_font)
        draw.text((x + (cell - tw) / 2, 78), label, font=body_font, fill="#152238")
        x += cell + gap
    provenance = []
    for row_i, row in enumerate(rows):
        y = header_h + row_i * row_h
        iid = int(row["img_id"])
        draw.text((margin, y + 16), f"{row['calligrapher']} · {row['script']} · {row['character']}", font=body_font, fill="#152238")
        draw.text((margin, y + 46), f"img={iid} rank={row['break_rank']} score={float(row['break_score']):.2f}", font=small_font, fill="#64748b")
        draw.text((margin, y + 72), f"current cc={row['components']} tiny={row['tiny_components_lt50']}", font=small_font, fill="#334155")
        x = margin + label_w
        sample = {"img_id": iid, "character": row["character"], "images": {"GT": row["current_gt_copy"]}}
        gt = Image.open(row["current_gt_copy"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(gt, (x, y + 6))
        x += cell + gap
        for key in VARIANTS:
            path = SOURCE / "train256" / f"{iid}_{key}.png" if key == "topology_close" else OUT / f"{iid}_{key}.png"
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 6))
            rec = metric_map[(iid, key)]
            caption = f"S {rec['ssim']:.3f} / I {rec['ink_iou']:.3f} / F {rec['frag_ratio']:.2f}"
            draw.text((x + 4, y + cell + 12), caption, font=small_font, fill="#334155")
            sample["images"][key] = str(path)
            x += cell + gap
        provenance.append(sample)
    draw.text((margin, height - 30), "1px 膨胀是候选后处理，不自动验收；重点看是否仅恢复笔宽，还是把字改成粗楷。", font=small_font, fill="#65748b")
    canvas.save(OUT / "poster.png")
    save_json(OUT / "poster.json", {"title": OUT.name, "samples": provenance})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with SELECTED.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))[:10]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilation_rows = []
    for row in rows:
        iid = int(row["img_id"])
        source = SOURCE / "train256" / f"{iid}_topology_close.png"
        gray = load_gray(source)
        dilated = cv2.erode(gray, kernel, iterations=1)
        dilated_path = OUT / f"{iid}_topology_close_dilate1.png"
        Image.fromarray(dilated).save(dilated_path, compress_level=1)
        gt = load_gray(row["current_gt_copy"])
        union = np.minimum(gt, dilated)
        union_path = OUT / f"{iid}_topology_close_dilate1_union.png"
        Image.fromarray(union).save(union_path, compress_level=1)
        changed = union != gt
        dilation_rows.append({
            "img_id": iid,
            "dilated": str(dilated_path),
            "union": str(union_path),
            "changed_pixels": int(changed.sum()),
            "changed_frac": float(changed.mean()),
            "only_darkened": bool(np.all(union <= gt)),
        })
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    metric_rows = []
    metric_map = {}
    for row, dilation_row in zip(rows, dilation_rows):
        iid = int(row["img_id"])
        for variant in VARIANTS:
            if variant == "topology_close":
                candidate = SOURCE / "train256" / f"{iid}_{variant}.png"
            elif variant == "topology_close_dilate1":
                candidate = dilation_row["dilated"]
            else:
                candidate = dilation_row["union"]
            rec = image_metrics(candidate, Path(row["current_gt_copy"]), lpips_fn)
            rec.update({
                "img_id": iid,
                "character": row["character"],
                "calligrapher": row["calligrapher"],
                "script": row["script"],
                "prompt_variant": variant,
                "break_rank": int(row["break_rank"]),
                "break_score": float(row["break_score"]),
                "current_components": int(row["components"]),
            })
            if variant == "topology_close_dilate1_union":
                rec.update({key: dilation_row[key] for key in ("changed_pixels", "changed_frac", "only_darkened")})
            rec["repair_like"] = int(
                rec["pred_components"] < rec["current_components"]
                and rec["ink_iou"] >= 0.70
                and rec["ink_retention"] >= 0.85
                and rec["missing_components"] == 0
            )
            metric_rows.append(rec)
            metric_map[(iid, variant)] = rec
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fieldnames = list(dict.fromkeys(key for row in metric_rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)
    by_variant = {variant: summarize([row for row in metric_rows if row["prompt_variant"] == variant]) for variant in VARIANTS}
    save_json(OUT / "summary.json", {
        "protocol": {
            "source": str(SOURCE),
            "source_variant": "topology_close",
            "operation": "cv2.erode(gray, 3x3 ellipse, iterations=1)",
            "equivalent": "dilate black ink by 1 pixel at 256x256",
            "rows": len(rows),
            "accepted": 0,
        },
        "by_variant": by_variant,
        "union": {
            "only_darkened_all": all(row["only_darkened"] for row in dilation_rows),
            "mean_changed_frac": float(np.mean([row["changed_frac"] for row in dilation_rows])),
            "max_changed_frac": float(np.max([row["changed_frac"] for row in dilation_rows])),
        },
    })
    render_poster(rows, metric_map)
    print(json.dumps(by_variant, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
