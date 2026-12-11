"""Targeted FLUX.2-Klein prompt sweep on the nine Song-Huizong Kai eval GT images."""
import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from diffusers import Flux2KleinPipeline

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import frag_ratio, mse, skel_iou, ssim
from src.eval.metrics_ink import ink_iou, ink_ssim
from tools.posttrain_1205_special.diagnostics.analyze_flux_raw import clean_mask

MODEL = Path("/root/Workspace/models/FLUX.2-klein-4B")
EVAL_CSV = ROOT / "assets/remote96_eval_20261121/eval/eval_test200.csv"
OUT = ROOT / "assets/flux-full/posttrain_1206/flux_hz_prompt_sweep"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def generic_prompt(row):
    return (
        "请参考输入图像，创作一幅图像质量更好的中国传统毛笔书法作品。\n"
        f"图像中的汉字是「{row['character']}」，书体为「{row['script']}书」。"
        "以原图为字形和书写风格依据，保持汉字正确、偏旁结构和必要的笔画连接关系，"
        "保留原作品的结体特点、运笔习惯和书法韵味。在此基础上进行图像质量优化，锐化和噪点去除："
        "允许笔画细节如飞白噪点与原图有所不同但不要改变字的结构，结果应当比原图更自然、更协调、更有表现力,减少破碎。"
        "画面只包含一个完整汉字，黑色墨迹、纯白背景，构图居中，留白自然，保留真实毛笔书写的质感。"
    )


def prompts(row):
    return {
        "generic": generic_prompt(row),
        "strict": (
            "严格修复输入书法图像中的断笔、虚断和灰雾，但不得改变汉字结构、字形、笔画位置、笔顺关系、书体和书写风格。"
            "只连接同一笔画因图像质量造成的断裂，填补自然孔隙，去除重影；不增删笔画，不移动笔画，不改写结体，不做美术化重绘。"
            "保持原图墨色、飞白和毛笔质感，纯白背景，单字居中。"
        ),
        "minimal": (
            "对输入图像做最小干预修复：只去除噪点、灰雾和轻微断口，保持每一个笔画的位置、长度、粗细、转折和相对关系不变；"
            "不得重绘、风格化或增删笔画。输出与输入结构尽可能一致，黑墨白底，单字居中。"
        ),
        "huizong": (
            f"输入为{row['calligrapher']}{row['script']}书单字。以原图为唯一字形依据，修复断笔和虚断，"
            "保留原书家的结体与笔意；只连接断口，不改变笔画走向、起收笔、穿插和留白，不增删笔画，不生成新的字形。"
            "保持原图墨色与飞白，黑墨白底，单字居中。"
        ),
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


def topology(pred_gray, gt_gray, min_area=16):
    pred = clean_mask(pred_gray, min_area)
    gt = clean_mask(gt_gray, min_area)
    pred_count, pred_labels, _, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    gt_count, gt_labels, _, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    pred_count -= 1
    gt_count -= 1
    intersection = int((pred & gt).sum())
    pred_area = int(pred.sum())
    gt_area = int(gt.sum())
    union = int((pred | gt).sum())
    missing = 0
    for label in range(1, gt_count + 1):
        component = gt_labels == label
        if int(component.sum()) >= 5 and float((component & pred).sum()) / float(component.sum()) < 0.25:
            missing += 1
    merged = 0
    for label in range(1, pred_count + 1):
        component = pred_labels == label
        ids, counts = np.unique(gt_labels[component], return_counts=True)
        merged += int(((ids > 0) & (counts >= 5)).sum() > 1)
    return {
        "gt_components": gt_count,
        "pred_components": pred_count,
        "frag_ratio": pred_count / gt_count if gt_count else (1.0 if pred_count == 0 else float(pred_count)),
        "ink_retention": intersection / gt_area if gt_area else 1.0,
        "ink_precision": intersection / pred_area if pred_area else 1.0,
        "ink_iou": intersection / union if union else 1.0,
        "missing_components": missing,
        "merged_components": merged,
    }


def image_metrics(pred_path, gt_path, lpips_fn):
    with Image.open(pred_path) as image:
        pred = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(gt_path) as image:
        gt = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    pred_gray = load_gray(pred_path)
    gt_gray = load_gray(gt_path)
    with torch.inference_mode():
        pt = torch.from_numpy(pred).permute(2, 0, 1)[None].cuda() * 2.0 - 1.0
        gt_t = torch.from_numpy(gt).permute(2, 0, 1)[None].cuda() * 2.0 - 1.0
        perceptual = float(lpips_fn(pt, gt_t).reshape(-1)[0])
    pred_ink = 1.0 - pred.mean(axis=2)
    gt_ink = 1.0 - gt.mean(axis=2)
    return {
        "ssim": float(ssim(pred, gt)),
        "mse": float(mse(pred, gt)),
        "lpips": perceptual,
        "ink_ssim": float(ink_ssim(pred, gt)),
        "ink_iou": float(ink_iou(pred, gt, thresh=0.5)),
        "skel_iou": float(skel_iou(pred, gt, thresh=0.5)),
        "frag_ratio": float(frag_ratio(pred, gt, thresh=0.5)),
        "soft_ink_ratio": float(pred_ink.mean() / max(float(gt_ink.mean()), 1e-6)),
        **topology(pred_gray, gt_gray),
    }


def summarize(rows):
    keys = ("ssim", "mse", "lpips", "ink_ssim", "ink_iou", "skel_iou", "frag_ratio",
            "soft_ink_ratio", "ink_retention", "ink_precision", "missing_components", "merged_components")
    out = {"n": len(rows), "mean": {}, "median": {}}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        out["mean"][key] = float(values.mean())
        out["median"][key] = float(np.median(values))
    out["component_reduced_frac"] = float(np.mean([row["pred_components"] < row["gt_components"] for row in rows]))
    out["component_increased_frac"] = float(np.mean([row["pred_components"] > row["gt_components"] for row in rows]))
    out["structure_preserved_frac"] = float(np.mean([
        row["ink_iou"] >= 0.70 and row["ink_retention"] >= 0.85 and row["missing_components"] == 0 for row in rows
    ]))
    out["repair_like_frac"] = float(np.mean([
        row["pred_components"] < row["gt_components"] and row["ink_iou"] >= 0.70
        and row["ink_retention"] >= 0.85 and row["missing_components"] == 0 for row in rows
    ]))
    return out


def render_poster(rows, metrics, output):
    order = ("generic", "strict", "minimal", "huizong")
    labels = {"generic": "通用提示词", "strict": "结构锁定修复", "minimal": "最小干预", "huizong": "宋徽宗专项"}
    selected = sorted(rows, key=lambda row: int(row["idx"]))
    cell, gap, margin, label_w = 210, 10, 20, 175
    header_h, row_h, footer_h = 110, 250, 42
    width = margin * 2 + label_w + (len(order) + 1) * (cell + gap) - gap
    height = header_h + len(selected) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 25)
    body_font = ImageFont.truetype(str(FONT), 18)
    small_font = ImageFont.truetype(str(FONT), 13)
    draw.text((margin, 14), "宋徽宗楷书 GT→FLUX：专项提示词 A/B", font=title_font, fill="#152238")
    draw.text((margin, 50), "同一 GT、同一 seed=90、4 步、guidance=1；只比较提示词，不使用模型推理结果。", font=body_font, fill="#536175")
    x = margin + label_w
    for label in ("GT",) + tuple(labels[key] for key in order):
        tw = draw.textlength(label, font=body_font)
        draw.text((x + (cell - tw) / 2, 82), label, font=body_font, fill="#152238")
        x += cell + gap
    provenance = []
    for row_i, row in enumerate(selected):
        y = header_h + row_i * row_h
        idx = int(row["idx"])
        draw.text((margin, y + 20), f"{row['calligrapher']} · {row['script']} · {row['character']}", font=body_font, fill="#152238")
        draw.text((margin, y + 52), f"idx={idx}  img={row['img_id']}", font=small_font, fill="#64748b")
        x = margin + label_w
        gt_path = ROOT / "data/selection_8writers/imgs" / f"{row['img_id']}.png"
        gt = Image.open(gt_path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(gt, (x, y + 6))
        x += cell + gap
        sample = {"idx": idx, "img_id": int(row["img_id"]), "character": row["character"], "images": {"GT": str(gt_path)}}
        for key in order:
            path = OUT / "train256" / f"{row['img_id']}_{key}.png"
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 6))
            rec = metrics[(int(row["img_id"]), key)]
            caption = f"S {rec['ssim']:.3f} / I {rec['ink_iou']:.3f} / F {rec['frag_ratio']:.2f}"
            draw.text((x + 5, y + cell + 12), caption, font=small_font, fill="#334155")
            sample["images"][key] = str(path)
            x += cell + gap
        provenance.append(sample)
    draw.text((margin, height - 30), "FLUX 输入是原始 GT；输出仍是候选，断笔修复必须同时满足结构保持、墨量保留和低缺失分量。", font=small_font, fill="#65748b")
    canvas.save(output)
    output.with_suffix(".json").write_text(json.dumps({"title": "Song-Huizong Kai FLUX prompt sweep", "samples": provenance}, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only-prompt", choices=("generic", "strict", "minimal", "huizong"))
    args = parser.parse_args()
    rows = list(csv.DictReader(EVAL_CSV.open(encoding="utf-8-sig")))
    rows = [dict(row, idx=idx) for idx, row in enumerate(rows)
            if row["calligrapher"] == "宋徽宗" and row["script"] == "楷"]
    if args.limit:
        rows = rows[:args.limit]
    for folder in ("native1024", "train256", "metadata"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    pipe = Flux2KleinPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    print("PIPELINE_READY", flush=True)
    for row in rows:
        iid = int(row["img_id"])
        gt_path = ROOT / "data/selection_8writers/imgs" / f"{iid}.png"
        source = ImageOps.pad(Image.open(gt_path).convert("RGB"), (1024, 1024), method=Image.Resampling.LANCZOS, color="white")
        for key, prompt in prompts(row).items():
            if args.only_prompt and key != args.only_prompt:
                continue
            stem = f"{iid}_{key}"
            metadata_path = OUT / "metadata" / f"{stem}.json"
            if metadata_path.exists():
                continue
            with torch.inference_mode():
                output = pipe(image=source, prompt=prompt, height=1024, width=1024,
                              num_inference_steps=4, guidance_scale=1.0, max_sequence_length=512,
                              generator=torch.Generator("cuda").manual_seed(90)).images[0]
            native = OUT / "native1024" / f"{stem}.png"
            small = OUT / "train256" / f"{stem}.png"
            output.save(native)
            output.resize((256, 256), Image.Resampling.LANCZOS).save(small)
            save_json(metadata_path, {"img_id": iid, "idx": int(row["idx"]), "character": row["character"],
                                      "calligrapher": row["calligrapher"], "script": row["script"],
                                      "prompt_variant": key, "prompt": prompt, "model": str(MODEL),
                                      "steps": 4, "guidance": 1.0, "seed": 90, "gt_path": str(gt_path),
                                      "native1024": str(native), "train256": str(small)})
            print("GENERATED", stem, flush=True)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    metric_rows = []
    metrics = {}
    for row in rows:
        iid = int(row["img_id"])
        gt_path = ROOT / "data/selection_8writers/imgs" / f"{iid}.png"
        for key in prompts(row):
            if args.only_prompt and key != args.only_prompt:
                continue
            pred_path = OUT / "train256" / f"{iid}_{key}.png"
            rec = image_metrics(pred_path, gt_path, lpips_fn)
            rec.update({"img_id": iid, "idx": int(row["idx"]), "character": row["character"],
                        "calligrapher": row["calligrapher"], "script": row["script"], "prompt_variant": key})
            metric_rows.append(rec)
            metrics[(iid, key)] = rec
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    by_prompt = {}
    for key in prompts(rows[0]):
        if args.only_prompt and key != args.only_prompt:
            continue
        by_prompt[key] = summarize([row for row in metric_rows if row["prompt_variant"] == key])
    report = {"protocol": {"model": str(MODEL), "steps": 4, "guidance": 1.0, "seed": 90,
                           "input": "original GT", "n": len(rows), "prompts": list(prompts(rows[0]))},
              "by_prompt": by_prompt}
    save_json(OUT / "summary.json", report)
    if not args.only_prompt:
        render_poster(rows, metrics, OUT / "poster_hz9.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
