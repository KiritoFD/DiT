"""Four-prompt Qwen-Image-2.1 Turbo repair screen on ten Song-Huizong Kai GT images."""
import csv
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from diffusers import QwenImage21Pipeline

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.posttrain_1205_special.diagnostics.flux_hz_prompt_sweep import image_metrics, summarize

MODEL = Path("/root/Workspace/xy/qwen-calli-20261023/model")
SELECTED = ROOT / "assets/flux-full/hz_flux_repair_20261206/selected_breaks.csv"
OUT = ROOT / "assets/flux-full/hz_qwen21_repair_20261206"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
PROMPTS = {
    "wire_weld": (
        "对输入图像做局部断笔焊接。先定位每一处因图像质量造成的断笔端点，"
        "只把本属同一笔画的断口用与原图最细笔画完全相同的线宽焊接起来，约2–3像素，"
        "保持原笔画轨迹、起收笔、粗细变化和锐利锋颖。不得加粗任何原有笔画，"
        "不得把字重绘成普通粗楷。保留所有点、撇、捺、钩以及原有像素，背景纯白，单字居中。"
    ),
    "topology_close": (
        "将输入图像中断裂、虚断的笔画拓扑强行闭合为同一个完整汉字。只修复连接关系，"
        "不改变字形结构、笔画位置、长短和书体。保持宋徽宗瘦金体极细、劲挺、硬锐的黑色线条，"
        "不得把笔画变粗、变圆、粘连成印刷体。保留飞白、顿折、尖锋和全部细节，黑墨白底。"
    ),
    "turbo_steps": (
        "分步修复：第一步找出所有断笔、虚断和相交处缺口；第二步只补齐缺失的连接拓扑；"
        "第三步锁定笔画宽度为原图最细笔画，约2–3像素；第四步核对所有点、钩、撇、捺和尖端均保留。"
        "输出结构完整但风格与输入完全一致的宋徽宗瘦金体，不做美术化重绘，不加粗，不改字。"
    ),
    "english_action": (
        "Repair only the broken strokes in the input Chinese calligraphy image. Locate every disconnected "
        "stroke endpoint and weld each gap with an ultra-thin wire stroke matching the original thinnest "
        "stroke width, approximately 2–3 pixels. Preserve every existing ink pixel, stroke path, dot, hook, "
        "taper, sharp tip, and Song-Huizong shoujin-style razor edge. Do not thicken, redraw, smooth, "
        "stylize, or turn the character into ordinary bold regular script. Keep the exact glyph topology "
        "and layout, black ink on a pure white background."
    ),
}
LABELS = {
    "wire_weld": "细铁线焊接版",
    "topology_close": "拓扑强行闭合版",
    "turbo_steps": "Turbo 分步指令版",
    "english_action": "英文强动作版",
    "max_ink_union": "四提示词取墨并集",
}


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_pixels(path):
    with Image.open(path) as image:
        return hashlib.sha256(np.asarray(image.convert("RGB")).tobytes()).hexdigest()


def prompt_text(variant, row):
    return f"输入图像是书法单字「{row['character']}」。{PROMPTS[variant]}"


def render_poster(rows, metric_map):
    cell, gap, margin, label_w = 210, 10, 20, 180
    variants = tuple(PROMPTS)
    columns = ("GT",) + variants + ("max_ink_union",)
    header_h, row_h, footer_h = 110, 250, 42
    width = margin * 2 + label_w + len(columns) * (cell + gap) - gap
    height = header_h + len(rows) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 24)
    body_font = ImageFont.truetype(str(FONT), 17)
    small_font = ImageFont.truetype(str(FONT), 13)
    draw.text((margin, 12), "宋徽宗楷书断笔修复 · Qwen-Image-2.1 Turbo 四提示词", font=title_font, fill="#152238")
    draw.text((margin, 48), "输入=当前训练 GT；8 步 / true_cfg=1 / seed=90；并集仅保留比 GT 更暗的像素。", font=body_font, fill="#536175")
    x = margin + label_w
    for key in columns:
        label = "当前训练 GT" if key == "GT" else LABELS[key]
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
        for key in variants + ("max_ink_union",):
            path = OUT / "train256" / f"{iid}_{key}.png"
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 6))
            rec = metric_map[(iid, key)]
            caption = f"S {rec['ssim']:.3f} / I {rec['ink_iou']:.3f} / F {rec['frag_ratio']:.2f}"
            draw.text((x + 4, y + cell + 12), caption, font=small_font, fill="#334155")
            sample["images"][key] = str(path)
            x += cell + gap
        provenance.append(sample)
    draw.text((margin, height - 30), "Frag 下降不等于修复成功；必须同时检查墨量保留、IoU、缺失分量与是否错误粘连。", font=small_font, fill="#65748b")
    canvas.save(OUT / "poster.png")
    save_json(OUT / "poster.json", {"title": OUT.name, "samples": provenance})


def main():
    for folder in ("native512", "train256", "metadata"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    with SELECTED.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))[:10]
    if len(rows) != 10:
        raise ValueError(f"Expected ten rows, got {len(rows)}")
    torch.set_num_threads(8)
    pipe = QwenImage21Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    sample_sigmas = list(pipe.config.sample_sigmas)
    total = len(rows) * len(PROMPTS)
    completed = 0
    began = time.monotonic()
    timings = []
    for row in rows:
        iid = int(row["img_id"])
        source_path = Path(row["current_gt_copy"])
        source = ImageOps.pad(Image.open(source_path).convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS, color="white")
        for variant in PROMPTS:
            stem = f"{iid}_{variant}"
            metadata_path = OUT / "metadata" / f"{stem}.json"
            native = OUT / "native512" / f"{stem}.png"
            small = OUT / "train256" / f"{stem}.png"
            if metadata_path.exists() and native.exists() and small.exists():
                completed += 1
                continue
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            call_began = time.monotonic()
            with torch.inference_mode():
                output = pipe(
                    image=source,
                    prompt=prompt_text(variant, row),
                    height=512,
                    width=512,
                    num_inference_steps=8,
                    true_cfg_scale=1.0,
                    generator=torch.Generator("cuda").manual_seed(90),
                ).images[0]
            torch.cuda.synchronize()
            seconds = time.monotonic() - call_began
            output.save(native, compress_level=1)
            output.resize((256, 256), Image.Resampling.LANCZOS).save(small, compress_level=1)
            save_json(metadata_path, {
                "img_id": iid,
                "character": row["character"],
                "calligrapher": row["calligrapher"],
                "script": row["script"],
                "prompt_variant": variant,
                "prompt": prompt_text(variant, row),
                "model": str(MODEL),
                "pipeline": "QwenImage21Pipeline",
                "steps": 8,
                "true_cfg_scale": 1.0,
                "seed": 90,
                "resolution": 512,
                "sample_sigmas": pipe.config.sample_sigmas,
                "input": str(source_path),
                "input_file_sha256": sha256_file(source_path),
                "input_pixel_sha256": sha256_pixels(source_path),
                "native": str(native),
                "train256": str(small),
                "seconds": seconds,
                "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
            })
            completed += 1
            timings.append(seconds)
            status = {
                "state": "running",
                "completed": completed,
                "total": total,
                "last": stem,
                "seconds_last": seconds,
                "seconds_per_image": float(np.mean(timings[-10:])),
                "elapsed_seconds": time.monotonic() - began,
                "remaining_seconds": (total - completed) * float(np.mean(timings[-10:])),
            }
            save_json(OUT / "progress.json", status)
            print(json.dumps(status, ensure_ascii=False), flush=True)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    union_rows = []
    for row in rows:
        iid = int(row["img_id"])
        gt = np.asarray(Image.open(row["current_gt_copy"]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
        candidates = [np.asarray(Image.open(OUT / "train256" / f"{iid}_{variant}.png").convert("RGB")) for variant in PROMPTS]
        union = np.minimum(gt, np.minimum.reduce(candidates))
        union_path = OUT / "train256" / f"{iid}_max_ink_union.png"
        Image.fromarray(union).save(union_path, compress_level=1)
        changed = np.any(union != gt, axis=2)
        union_rows.append({
            "img_id": iid,
            "changed_pixels": int(changed.sum()),
            "changed_frac": float(changed.mean()),
            "only_darkened": bool(np.all(union <= gt)),
            "union": str(union_path),
        })
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    metric_rows = []
    metric_map = {}
    for row, union_row in zip(rows, union_rows):
        iid = int(row["img_id"])
        for variant in tuple(PROMPTS) + ("max_ink_union",):
            candidate = OUT / "train256" / f"{iid}_{variant}.png"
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
                "current_tiny_components_lt50": int(row["tiny_components_lt50"]),
            })
            if variant == "max_ink_union":
                rec.update({key: union_row[key] for key in ("changed_pixels", "changed_frac", "only_darkened")})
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
    variants = tuple(PROMPTS) + ("max_ink_union",)
    by_variant = {variant: summarize([row for row in metric_rows if row["prompt_variant"] == variant]) for variant in variants}
    report = {
        "protocol": {
            "model": str(MODEL),
            "pipeline": "QwenImage21Pipeline",
            "steps": 8,
            "true_cfg_scale": 1.0,
            "seed": 90,
            "resolution": 512,
            "sample_sigmas": sample_sigmas,
            "input": "current training GT",
            "rows": len(rows),
            "prompts": PROMPTS,
            "accepted": 0,
        },
        "by_variant": by_variant,
        "union": {
            "only_darkened_all": all(row["only_darkened"] for row in union_rows),
            "mean_changed_frac": float(np.mean([row["changed_frac"] for row in union_rows])),
            "max_changed_frac": float(np.max([row["changed_frac"] for row in union_rows])),
        },
    }
    save_json(OUT / "summary.json", report)
    render_poster(rows, metric_map)
    save_json(OUT / "progress.json", {"state": "complete", "completed": total, "total": total, "elapsed_seconds": time.monotonic() - began})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
