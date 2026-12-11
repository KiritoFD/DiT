"""Generate 300 Qwen-Image-2.1 Turbo topology-close candidates with pre-encoded text/VAE and batch 2."""
import argparse
import csv
import gc
import json
import signal
import sys
import time
from itertools import groupby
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
from tools.posttrain_1205_special.diagnostics.run_hz_qwen21_repair import (
    MODEL,
    PROMPTS,
    prompt_text,
    save_json,
    sha256_file,
    sha256_pixels,
)

SELECTED = ROOT / "assets/flux-full/hz_flux_repair_20261206/selected_breaks.csv"
TRAIN_CSV = ROOT / "assets/flux-full/train.csv"
OUT = ROOT / "assets/flux-full/hz_qwen21_topology_300_20261206"
FULL_OUT = ROOT / "assets/flux-full/hz_qwen21_topology_full_20261206"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
VARIANT = "topology_close"
BATCH_SIZE = 2


def render_poster(rows, metric_map, title):
    chosen = rows[:30]
    columns, tile_w, tile_h, margin = 5, 320, 220, 20
    header_h, footer_h = 90, 36
    width = margin * 2 + columns * tile_w
    height = header_h + ((len(chosen) + columns - 1) // columns) * tile_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 24)
    body_font = ImageFont.truetype(str(FONT), 15)
    small_font = ImageFont.truetype(str(FONT), 12)
    draw.text((margin, 12), title, font=title_font, fill="#152238")
    draw.text((margin, 48), "输入=当前训练 GT；text/VAE 预编码；diffusion batch=2；8 步 / true_cfg=1 / seed=90。", font=body_font, fill="#536175")
    provenance = []
    for index, row in enumerate(chosen):
        iid = int(row["img_id"])
        x = margin + (index % columns) * tile_w
        y = header_h + (index // columns) * tile_h
        draw.text((x + 4, y + 4), f"{row['character']} · img={iid} · rank={row['break_rank']}", font=body_font, fill="#152238")
        gt = Image.open(row["current_gt_copy"]).convert("RGB").resize((150, 150), Image.Resampling.LANCZOS)
        candidate = Image.open(OUT / "train256" / f"{iid}_{VARIANT}.png").convert("RGB").resize((150, 150), Image.Resampling.LANCZOS)
        canvas.paste(gt, (x + 4, y + 28))
        canvas.paste(candidate, (x + 162, y + 28))
        rec = metric_map[iid]
        caption = f"S {rec['ssim']:.3f} / I {rec['ink_iou']:.3f} / F {rec['frag_ratio']:.2f} / miss {rec['missing_components']}"
        draw.text((x + 4, y + 184), caption, font=small_font, fill="#334155")
        provenance.append({"img_id": iid, "character": row["character"], "images": {"GT": row["current_gt_copy"], VARIANT: str(OUT / "train256" / f"{iid}_{VARIANT}.png")}})
    draw.text((margin, height - 26), "拓扑闭合候选仍为整字重画，不自动替换训练数据；Frag 下降必须结合墨量保留与缺失分量判断。", font=small_font, fill="#65748b")
    canvas.save(OUT / "poster_top30.png")
    save_json(OUT / "poster_top30.json", {"title": OUT.name, "samples": provenance})


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    OUT = FULL_OUT if args.full else OUT
    for folder in ("native512", "train256", "metadata"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    if args.full:
        with TRAIN_CSV.open(encoding="utf-8-sig", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["calligrapher"] == "宋徽宗" and row["script"] == "楷"]
        rows.sort(key=lambda row: (-int(row["components"]), -int(row["tiny_components_lt50"]), int(row["img_id"])))
        for rank, row in enumerate(rows, 1):
            row["current_gt_copy"] = row["image_path"]
            row["break_rank"] = str(rank)
            row["break_score"] = row["components"]
        expected = 1980
    else:
        with SELECTED.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = 300
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} rows, got {len(rows)}")
    for row in rows:
        if not Path(row["current_gt_copy"]).is_file():
            raise FileNotFoundError(row["current_gt_copy"])

    def complete(row):
        iid = row["img_id"]
        return (
            (OUT / "metadata" / f"{iid}_{VARIANT}.json").exists()
            and (OUT / "native512" / f"{iid}_{VARIANT}.png").exists()
            and (OUT / "train256" / f"{iid}_{VARIANT}.png").exists()
        )

    pending = [row for row in rows if not complete(row)]
    completed = len(rows) - len(pending)
    save_json(OUT / "progress.json", {"state": "starting", "completed": completed, "total": len(rows), "pending": len(pending)})
    stop_requested = False

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    sample_sigmas = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
    if pending:
        torch.set_num_threads(8)
        pipe = QwenImage21Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16, local_files_only=True)
        pipe.set_progress_bar_config(disable=True)
        sample_sigmas = list(pipe.config.sample_sigmas)
        sources = {}
        conditions = {}
        for row in pending:
            iid = int(row["img_id"])
            source = ImageOps.pad(Image.open(row["current_gt_copy"]).convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS, color="white")
            sources[iid] = source
            conditions[iid] = ImageOps.pad(source, (1024, 1024), method=Image.Resampling.LANCZOS, color="white")

        pipe.text_encoder.to("cuda")
        embeddings = {}
        masks = {}
        pads = {}
        text_began = time.monotonic()
        with torch.inference_mode():
            for index, row in enumerate(pending, 1):
                if stop_requested:
                    break
                iid = int(row["img_id"])
                emb, mask, pad = pipe.encode_prompt(prompt_text(VARIANT, row), image=[conditions[iid]], device="cuda")
                embeddings[iid] = emb.cpu()
                masks[iid] = mask.cpu() if mask is not None else None
                pads[iid] = pad.cpu()
                if index % 20 == 0 or index == len(pending):
                    save_json(OUT / "progress.json", {
                        "state": "text_encode",
                        "completed": completed,
                        "total": len(rows),
                        "phase_completed": index,
                        "phase_total": len(pending),
                        "elapsed_seconds": time.monotonic() - text_began,
                    })
                    print(json.dumps({"phase": "text_encode", "completed": index, "total": len(pending)}), flush=True)
        pipe.text_encoder.to("cpu")
        pipe.text_encoder = None
        del emb, mask, pad
        gc.collect()
        torch.cuda.empty_cache()
        if stop_requested:
            save_json(OUT / "progress.json", {"state": "stopped", "completed": completed, "total": len(rows)})
            print("STOPPED_AFTER_TEXT_ENCODE", flush=True)
            return

        pipe.vae.to("cuda")
        image_latents = {}
        vae_began = time.monotonic()
        with torch.inference_mode():
            for index, row in enumerate(pending, 1):
                if stop_requested:
                    break
                iid = int(row["img_id"])
                image = pipe.image_processor.preprocess(sources[iid].convert("RGBA"), width=1024, height=1024).unsqueeze(2).to(device="cuda", dtype=torch.bfloat16)
                encoded = pipe._encode_vae_image(image, None)
                image_latents[iid] = pipe._pack_latents(encoded, 1, 64, encoded.shape[3], encoded.shape[4]).cpu()
                if index % 50 == 0 or index == len(pending):
                    save_json(OUT / "progress.json", {
                        "state": "vae_encode",
                        "completed": completed,
                        "total": len(rows),
                        "phase_completed": index,
                        "phase_total": len(pending),
                        "elapsed_seconds": time.monotonic() - vae_began,
                    })
                    print(json.dumps({"phase": "vae_encode", "completed": index, "total": len(pending)}), flush=True)
        del image, encoded
        gc.collect()
        torch.cuda.empty_cache()
        pipe.vae.enable_slicing()
        pipe.transformer.to("cuda")
        if stop_requested:
            save_json(OUT / "progress.json", {"state": "stopped", "completed": completed, "total": len(rows)})
            print("STOPPED_AFTER_VAE_ENCODE", flush=True)
            return

        original_encode_prompt = pipe.encode_prompt
        original_prepare_latents = pipe.prepare_latents
        state = {}

        def cached_encode_prompt(prompt, image=None, device=None, num_images_per_prompt=1, prompt_embeds=None, prompt_embeds_mask=None, image_pad_mask=None):
            mask = state["mask"].to(device) if state["mask"] is not None else None
            return original_encode_prompt(
                prompt,
                image=None,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                prompt_embeds=state["emb"].to(device),
                prompt_embeds_mask=mask,
                image_pad_mask=state["pad"][:1].to(device),
            )

        def cached_prepare_latents(images, batch_size, num_channels_latents, height, width, dtype, device, generator, latents=None):
            target, _ = original_prepare_latents(None, batch_size, num_channels_latents, height, width, dtype, device, generator, latents)
            return target, state["image_latents"].to(device=device, dtype=dtype)

        pipe.encode_prompt = cached_encode_prompt
        pipe.prepare_latents = cached_prepare_latents
        diffusion_began = time.monotonic()
        batch_timings = []

        def layout_key(row):
            iid = int(row["img_id"])
            first_image_token = int(pads[iid][0].nonzero()[0, 0])
            return embeddings[iid].shape[1], first_image_token

        ordered = sorted(pending, key=lambda row: (*layout_key(row), int(row["break_rank"])))
        batches = []
        for _, group in groupby(ordered, key=layout_key):
            same_layout = list(group)
            batches.extend(same_layout[start:start + BATCH_SIZE] for start in range(0, len(same_layout), BATCH_SIZE))
        for batch in batches:
            if stop_requested:
                break
            ids = [int(row["img_id"]) for row in batch]
            state["emb"] = torch.cat([embeddings[iid] for iid in ids])
            state["mask"] = torch.cat([masks[iid] for iid in ids]) if masks[ids[0]] is not None else None
            state["pad"] = torch.cat([pads[iid] for iid in ids])
            state["image_latents"] = torch.cat([image_latents[iid] for iid in ids])
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            batch_began = time.monotonic()
            with torch.inference_mode():
                outputs = pipe(
                    image=sources[ids[0]],
                    prompt=None,
                    prompt_embeds=state["emb"],
                    prompt_embeds_mask=state["mask"],
                    height=512,
                    width=512,
                    num_inference_steps=8,
                    true_cfg_scale=1.0,
                    generator=[torch.Generator("cuda").manual_seed(90) for _ in batch],
                ).images
            torch.cuda.synchronize()
            batch_seconds = time.monotonic() - batch_began
            if len(outputs) != len(batch):
                raise ValueError(f"Output count mismatch: {len(outputs)} != {len(batch)}")
            for row, output in zip(batch, outputs):
                iid = int(row["img_id"])
                stem = f"{iid}_{VARIANT}"
                native = OUT / "native512" / f"{stem}.png"
                small = OUT / "train256" / f"{stem}.png"
                output.save(native, compress_level=1)
                output.resize((256, 256), Image.Resampling.LANCZOS).save(small, compress_level=1)
                source_path = Path(row["current_gt_copy"])
                save_json(OUT / "metadata" / f"{stem}.json", {
                    "img_id": iid,
                    "character": row["character"],
                    "calligrapher": row["calligrapher"],
                    "script": row["script"],
                    "prompt_variant": VARIANT,
                    "prompt": prompt_text(VARIANT, row),
                    "model": str(MODEL),
                    "pipeline": "QwenImage21Pipeline",
                    "steps": 8,
                    "true_cfg_scale": 1.0,
                    "seed": 90,
                    "resolution": 512,
                    "sample_sigmas": sample_sigmas,
                    "input": str(source_path),
                    "input_file_sha256": sha256_file(source_path),
                    "input_pixel_sha256": sha256_pixels(source_path),
                    "native": str(native),
                    "train256": str(small),
                    "batch_size": len(batch),
                    "batch_seconds": batch_seconds,
                    "seconds_per_image": batch_seconds / len(batch),
                    "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                    "text_vae_preencoded": True,
                })
            completed += len(batch)
            batch_timings.append(batch_seconds / len(batch))
            seconds_per_image = float(np.mean(batch_timings[-10:]))
            status = {
                "state": "stopping" if stop_requested else "diffusion",
                "completed": completed,
                "total": len(rows),
                "last_ids": ids,
                "seconds_last_batch": batch_seconds,
                "seconds_per_image": seconds_per_image,
                "elapsed_seconds": time.monotonic() - diffusion_began,
                "remaining_seconds": (len(rows) - completed) * seconds_per_image,
                "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
            }
            save_json(OUT / "progress.json", status)
            print(json.dumps(status, ensure_ascii=False), flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        if stop_requested:
            save_json(OUT / "progress.json", {"state": "stopped", "completed": completed, "total": len(rows)})
            print("STOPPED_AFTER_BATCH", flush=True)
            return

    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    metric_rows = []
    metric_map = {}
    for row in rows:
        iid = int(row["img_id"])
        candidate = OUT / "train256" / f"{iid}_{VARIANT}.png"
        rec = image_metrics(candidate, Path(row["current_gt_copy"]), lpips_fn)
        rec.update({
            "img_id": iid,
            "character": row["character"],
            "calligrapher": row["calligrapher"],
            "script": row["script"],
            "prompt_variant": VARIANT,
            "break_rank": int(row["break_rank"]),
            "break_score": float(row["break_score"]),
            "current_components": int(row["components"]),
            "current_tiny_components_lt50": int(row["tiny_components_lt50"]),
        })
        rec["repair_like"] = int(
            rec["pred_components"] < rec["current_components"]
            and rec["ink_iou"] >= 0.70
            and rec["ink_retention"] >= 0.85
            and rec["missing_components"] == 0
        )
        metric_rows.append(rec)
        metric_map[iid] = rec
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    summary = {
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
            "prompt_variant": VARIANT,
            "prompt": PROMPTS[VARIANT],
            "text_vae_preencoded": True,
            "diffusion_batch_size": BATCH_SIZE,
            "vae_slicing": True,
            "accepted": 0,
        },
        "metrics": summarize(metric_rows),
    }
    save_json(OUT / "summary.json", summary)
    render_poster(rows, metric_map, "宋徽宗楷书断笔 · Qwen-Image-2.1 Turbo 拓扑闭合全量 1,980 例" if args.full else "宋徽宗楷书断笔 · Qwen-Image-2.1 Turbo 拓扑闭合 300 例")
    save_json(OUT / "progress.json", {"state": "complete", "completed": len(rows), "total": len(rows)})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
