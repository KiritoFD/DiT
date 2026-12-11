"""Generate FLUX.2-Klein stroke-repair candidates for selected Song-Huizong Kai GT rows."""
import argparse
import csv
import gc
import json
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from diffusers import Flux2KleinPipeline

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.posttrain_1205_special.diagnostics.flux_hz_prompt_sweep import image_metrics, summarize

MODEL = Path("/root/Workspace/models/FLUX.2-klein-4B")
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
STD_ROOT = ROOT / "assets/top8_merged_20261127/std_bbox64"
SCRIPT_IDS = {"楷": 0, "行": 3, "草": 8}
with (STD_ROOT / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
    STD_PATHS = {(int(row["script_id"]), row["character"]): STD_ROOT / row["path"]
                 for row in csv.DictReader(stream)}


class PairedKleinPipeline(Flux2KleinPipeline):
    @torch.no_grad()
    def prepare_image_latents(self, images, batch_size, generator, device, dtype):
        if not images or len(images) % batch_size:
            raise ValueError(f"Expected a fixed number of references per sample, got {len(images)} images for batch {batch_size}")
        refs_per_sample = len(images) // batch_size
        image = torch.cat(images, dim=0).to(device=device, dtype=dtype)
        latent = self._encode_vae_image(image, generator=None)
        packed_samples, id_samples = [], []
        for sample in range(batch_size):
            refs = [latent[sample * refs_per_sample + ref:sample * refs_per_sample + ref + 1]
                    for ref in range(refs_per_sample)]
            packed_samples.append(torch.cat([self._pack_latents(ref) for ref in refs], dim=1))
            id_samples.append(self._prepare_image_ids(refs))
        return torch.cat(packed_samples, dim=0).to(device), torch.cat(id_samples, dim=0).to(device)


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def std_path(row):
    return STD_PATHS[(SCRIPT_IDS[row["script"]], row["character"])]


def prompt_text(variant, row):
    character = row["character"]
    script = row["script"]
    writer = row["calligrapher"]
    if variant == "strict":
        return (
            "严格修复输入书法图像中的断笔、虚断和灰雾，但不得改变汉字结构、字形、笔画位置、笔顺关系、书体和书写风格。"
            "只连接同一笔画因图像质量造成的断裂，填补自然孔隙，去除重影；不增删笔画，不移动笔画，不改写结体，不做美术化重绘。"
            "保持原图墨色、飞白和毛笔质感，纯白背景，单字居中。"
        )
    if variant == "huizong":
        return (
            f"输入为{writer}{script}书单字「{character}」。以原图为唯一字形依据，修复断笔和虚断，保留{writer}的结体与笔意；"
            "只连接断口，不改变笔画走向、起收笔、穿插和留白，不增删笔画，不生成新的字形。"
            "保持原图墨色与飞白，黑墨白底，单字居中。"
        )
    if variant == "complete":
        return (
            f"输入图像是书法单字「{character}」，书体为「{script}书」，作者为{writer}。"
            "请以输入图为字形和书写风格依据，补全所有断开、虚断、缺失的笔画，输出一个完整、清晰、结构正确的相同汉字。"
            "必须保持原字的结构、笔顺、笔画相对位置和书体不变；只修复断笔和灰雾，不增删笔画，不改变字形，不做美术化重绘。"
            "保持原图墨色与飞白，黑墨白底，单字居中。"
        )
    if variant == "multiref":
        return (
            f"将图1中残损断裂的书法单字「{character}」修复为笔画完整、清晰连贯的{writer}瘦金体{script}书作品，"
            "纯白背景、实心浓黑墨迹、单字居中。"
            f"以图2中的完整字形「{character}」作为精确的笔画结构蓝图，对照图2将图1中所有断开、缺失和游离的偏旁笔画逐一连接补全，"
            "确保每个部首、点画和交叉穿插完整正确；以图1作为唯一的风格与位置依据，"
            f"严格继承图1的整体布局、{writer}瘦金体细劲笔宽、锐利尖锋、兰叶撇捺与顿折笔法，"
            "使补全后的墨迹与图1原有笔画自然融为一体、实黑清晰。"
        )
    if variant == "strong":
        return (
            f"一幅笔画完全连贯、结构严谨完整的{writer}瘦金体{script}书单字「{character}」，居中置于干净纯白背景上，通体为饱满实心的浓黑墨迹。"
            "以输入图的字形位置、部件比例、细劲笔宽和瘦金体尖锋笔意为基础，将输入图中所有断裂的白色缝隙彻底填黑接通，"
            f"把残缺的偏旁和分散的短笔顺势补全为结构正确的完整汉字「{character}」。"
            "每一根横画、竖画、撇捺与转折顿笔均连贯实心、锋颖锐利、墨色浓黑均匀。"
        )
    raise ValueError(variant)


def render_poster(rows, metric_map, output, raw=False, variants=("strict", "huizong")):
    chosen = [row for row in rows if not raw or int(row["raw_available"])][:30]
    if not chosen:
        raise ValueError("No rows for poster")
    variant_labels = {"strict": "FLUX strict", "huizong": "FLUX 宋徽宗", "complete": "FLUX 补全", "multiref": "FLUX 双图", "strong": "FLUX 强补全"}
    show_std = "multiref" in variants
    labels = (["原始 GT"] if raw else []) + ["当前训练 GT"] + (["STD 标准字形"] if show_std else []) + [variant_labels[variant] for variant in variants]
    cell, gap, margin, label_w = 210, 10, 20, 180
    header_h, row_h, footer_h = 105, 250, 42
    width = margin * 2 + label_w + len(labels) * (cell + gap) - gap
    height = header_h + len(chosen) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 24)
    body_font = ImageFont.truetype(str(FONT), 17)
    small_font = ImageFont.truetype(str(FONT), 13)
    draw.text((margin, 12), "宋徽宗楷书断笔修复 · FLUX 候选" + (" · 原始 GT 对照" if raw else ""), font=title_font, fill="#152238")
    draw.text((margin, 48), "输入=当前训练 GT；same seed=90 / 4 steps / guidance=1；候选不自动验收。", font=body_font, fill="#536175")
    x = margin + label_w
    for label in labels:
        tw = draw.textlength(label, font=body_font)
        draw.text((x + (cell - tw) / 2, 78), label, font=body_font, fill="#152238")
        x += cell + gap
    provenance = []
    for row_i, row in enumerate(chosen):
        y = header_h + row_i * row_h
        iid = int(row["img_id"])
        draw.text((margin, y + 16), f"{row['calligrapher']} · {row['script']} · {row['character']}", font=body_font, fill="#152238")
        draw.text((margin, y + 46), f"img={iid} rank={row['break_rank']} score={float(row['break_score']):.2f}", font=small_font, fill="#64748b")
        draw.text((margin, y + 72), f"current cc={row['components']} tiny={row['tiny_components_lt50']}", font=small_font, fill="#334155")
        x = margin + label_w
        sample = {"img_id": iid, "character": row["character"], "images": {}}
        if raw:
            path = Path(row["raw_path"])
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 6))
            sample["images"]["raw"] = str(path)
            x += cell + gap
        current = Path(row["current_gt_copy"])
        image = Image.open(current).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y + 6))
        sample["images"]["current"] = str(current)
        x += cell + gap
        if show_std:
            std = std_path(row)
            std_image = Image.open(std).convert("L").resize((cell, cell), Image.Resampling.LANCZOS)
            std_rgb = Image.fromarray(255 - np.asarray(std_image), mode="L").convert("RGB")
            canvas.paste(std_rgb, (x, y + 6))
            sample["images"]["std"] = str(std)
            x += cell + gap
        for variant in variants:
            path = OUTPUT / "train256" / f"{iid}_{variant}.png"
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 6))
            rec = metric_map[(iid, variant)]
            caption = f"cc {rec['pred_components']} / I {rec['ink_iou']:.2f} / miss {rec['missing_components']}"
            draw.text((x + 4, y + cell + 12), caption, font=small_font, fill="#334155")
            sample["images"][variant] = str(path)
            x += cell + gap
        provenance.append(sample)
    draw.text((margin, height - 30), "断笔修复需同时看连通块、墨量保留、IoU 与缺失分量；不能只用 Frag 判断。", font=small_font, fill="#65748b")
    canvas.save(output)
    output.with_suffix(".json").write_text(json.dumps({"title": output.stem, "samples": provenance}, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    global OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-csv", type=Path, default=ROOT / "assets/flux-full/hz_flux_repair_20261206/selected_breaks.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets/flux-full/hz_flux_repair_20261206/flux_candidates")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--prompts", nargs="+", choices=("strict", "huizong", "complete", "multiref", "strong"), default=["strict", "huizong"])
    args = parser.parse_args()
    OUTPUT = args.out_dir
    for folder in ("native", "train256", "metadata"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.selected_csv.open(encoding="utf-8-sig")))
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No selected rows")
    torch.set_num_threads(8)
    torch.cuda.set_per_process_memory_fraction(0.95)
    pipe = PairedKleinPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    prompt_embeds = {}
    with torch.inference_mode():
        for row in rows:
            iid = int(row["img_id"])
            for variant in args.prompts:
                embeds, _ = pipe.encode_prompt(prompt_text(variant, row), device="cuda", max_sequence_length=512)
                prompt_embeds[(iid, variant)] = embeds.detach()
    pipe.text_encoder = None
    pipe.tokenizer = None
    gc.collect()
    torch.cuda.empty_cache()
    print("PIPELINE_READY", flush=True)
    stop_requested = False

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    total = len(rows) * len(args.prompts)
    completed = 0
    timings = []
    began = time.monotonic()
    for variant in args.prompts:
        for start in range(0, len(rows), args.batch):
            if stop_requested:
                break
            batch = rows[start:start + args.batch]
            pending = [row for row in batch if not (OUTPUT / "metadata" / f"{row['img_id']}_{variant}.json").exists()]
            if not pending:
                completed += len(batch)
                continue
            images = []
            for row in pending:
                images.append(ImageOps.pad(Image.open(row["current_gt_copy"]).convert("RGB"), (args.resolution, args.resolution),
                                           method=Image.Resampling.LANCZOS, color="white"))
                if variant == "multiref":
                    std = Image.open(std_path(row)).convert("L").resize((args.resolution, args.resolution), Image.Resampling.LANCZOS)
                    images.append(Image.fromarray(255 - np.asarray(std), mode="L").convert("RGB"))
            generators = [torch.Generator("cuda").manual_seed(90) for _ in pending]
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            batch_began = time.monotonic()
            with torch.inference_mode():
                batch_prompt_embeds = torch.cat([prompt_embeds[(int(row["img_id"]), variant)] for row in pending], dim=0)
                outputs = pipe(image=images, prompt_embeds=batch_prompt_embeds,
                               height=args.resolution, width=args.resolution, num_inference_steps=4,
                               guidance_scale=1.0, max_sequence_length=512, generator=generators).images
            torch.cuda.synchronize()
            seconds = time.monotonic() - batch_began
            if len(outputs) != len(pending):
                raise ValueError(f"Output count mismatch: {len(outputs)} != {len(pending)}")
            for row, image in zip(pending, outputs):
                iid = int(row["img_id"])
                stem = f"{iid}_{variant}"
                native = OUTPUT / "native" / f"{stem}.png"
                small = OUTPUT / "train256" / f"{stem}.png"
                image.save(native, compress_level=1)
                image.resize((256, 256), Image.Resampling.LANCZOS).save(small, compress_level=1)
                save_json(OUTPUT / "metadata" / f"{stem}.json", {
                    "img_id": iid, "character": row["character"], "calligrapher": row["calligrapher"], "script": row["script"],
                    "prompt_variant": variant, "prompt": prompt_text(variant, row), "model": str(MODEL), "steps": 4,
                    "guidance": 1.0, "seed": 90, "resolution": args.resolution, "batch": len(pending),
                    "input": row["current_gt_copy"], "input_file_sha256": row["current_file_sha256"],
                    "input_pixel_sha256": row["current_pixel_sha256"], "native": str(native), "train256": str(small),
                    "references": ([row["current_gt_copy"], str(std_path(row))] if variant == "multiref" else [row["current_gt_copy"]]),
                    "batch_seconds": seconds, "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                })
            completed += len(pending)
            timings.append(seconds / len(pending))
            status = {
                "state": "stopped" if stop_requested else "running", "completed": completed, "total": total,
                "seconds_per_image": float(np.mean(timings[-10:])), "elapsed_seconds": time.monotonic() - began,
                "remaining_seconds": (total - completed) * float(np.mean(timings[-10:])),
                "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
            }
            save_json(OUTPUT / "progress.json", status)
            print(json.dumps(status), flush=True)
        if stop_requested:
            break
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    if stop_requested:
        print("STOPPED_AFTER_BATCH", flush=True)
        return
    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    metric_rows = []
    metric_map = {}
    for row in rows:
        iid = int(row["img_id"])
        current = Path(row["current_gt_copy"])
        for variant in args.prompts:
            candidate = OUTPUT / "train256" / f"{iid}_{variant}.png"
            rec = image_metrics(candidate, current, lpips_fn)
            rec.update({"img_id": iid, "character": row["character"], "calligrapher": row["calligrapher"],
                        "script": row["script"], "prompt_variant": variant, "raw_available": int(row["raw_available"]),
                        "break_rank": int(row["break_rank"]), "break_score": float(row["break_score"]),
                        "current_components": int(row["components"]),
                        "current_tiny_components_lt50": int(row["tiny_components_lt50"])})
            if int(row["raw_available"]):
                raw_rec = image_metrics(candidate, Path(row["raw_path"]), lpips_fn)
                current_raw_rec = image_metrics(current, Path(row["raw_path"]), lpips_fn)
                for key, value in raw_rec.items():
                    rec[f"raw_ref_{key}"] = value
                for key, value in current_raw_rec.items():
                    rec[f"current_vs_raw_{key}"] = value
            metric_rows.append(rec)
            metric_map[(iid, variant)] = rec
    with (OUTPUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    by_prompt = {variant: summarize([row for row in metric_rows if row["prompt_variant"] == variant]) for variant in args.prompts}
    best_rows = []
    repair_dir = OUTPUT / "repair_like"
    repair_dir.mkdir(exist_ok=True)
    for row in rows:
        iid = int(row["img_id"])
        candidates = [metric_map[(iid, variant)] for variant in args.prompts]
        def rank(rec):
            repair_like = (rec["pred_components"] < rec["current_components"] and rec["ink_iou"] >= 0.70
                           and rec["ink_retention"] >= 0.85 and rec["missing_components"] == 0)
            toward_raw = 0
            if rec["raw_available"]:
                toward_raw = int(rec["raw_ref_ink_iou"] > rec["current_vs_raw_ink_iou"] + 0.02
                                 and rec["raw_ref_missing_components"] <= rec["current_vs_raw_missing_components"])
            return (repair_like, toward_raw, rec["ink_iou"], rec["ssim"], -rec["lpips"],
                    -rec["missing_components"], -rec["merged_components"])
        best = max(candidates, key=rank)
        repair_like = (best["pred_components"] < best["current_components"] and best["ink_iou"] >= 0.70
                       and best["ink_retention"] >= 0.85 and best["missing_components"] == 0)
        destination = OUTPUT / "best_candidates" / f"{iid}.png"
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(OUTPUT / "train256" / f"{iid}_{best['prompt_variant']}.png", destination)
        repair_path = ""
        if repair_like:
            repair_path = str(repair_dir / f"{iid}.png")
            shutil.copy2(destination, repair_path)
        best_rows.append({
            "img_id": iid, "character": row["character"], "calligrapher": row["calligrapher"], "script": row["script"],
            "break_rank": int(row["break_rank"]), "break_score": float(row["break_score"]),
            "current_gt": row["current_gt_copy"], "raw_gt": row["raw_path"], "raw_available": int(row["raw_available"]),
            "selected_prompt": best["prompt_variant"], "repair_like": int(repair_like), "accepted": 0,
            "best_candidate": str(destination), "repair_like_candidate": repair_path,
            "ssim": best["ssim"], "lpips": best["lpips"], "ink_iou": best["ink_iou"], "skel_iou": best["skel_iou"],
            "frag_ratio": best["frag_ratio"], "soft_ink_ratio": best["soft_ink_ratio"],
            "pred_components": best["pred_components"], "missing_components": best["missing_components"],
            "merged_components": best["merged_components"], "ink_retention": best["ink_retention"],
        })
    with (OUTPUT / "best_candidates.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(best_rows[0]))
        writer.writeheader()
        writer.writerows(best_rows)
    report = {
        "protocol": {"model": str(MODEL), "steps": 4, "guidance": 1.0, "seed": 90,
                     "resolution": args.resolution, "batch": args.batch, "input": "current training GT",
                     "rows": len(rows), "prompts": args.prompts, "accepted": 0},
        "by_prompt": by_prompt,
        "best": {"rows": len(best_rows), "repair_like": sum(row["repair_like"] for row in best_rows),
                 "repair_like_frac": sum(row["repair_like"] for row in best_rows) / len(best_rows),
                 "selected_prompts": {variant: sum(row["selected_prompt"] == variant for row in best_rows) for variant in args.prompts}},
    }
    save_json(OUTPUT / "summary.json", report)
    if len(args.prompts) == 2:
        render_poster(rows, metric_map, OUTPUT / "poster_top30.png", raw=False, variants=tuple(args.prompts))
        raw_rows = [row for row in rows if int(row["raw_available"])]
        if raw_rows:
            render_poster(raw_rows, metric_map, OUTPUT / "poster_top30_raw.png", raw=True, variants=tuple(args.prompts))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
