#!/usr/bin/env python3
"""Fixed-panel EMA diagnostics for clean7_pair stroke repair."""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw
from scipy.ndimage import convolve, distance_transform_edt, label
from skimage.metrics import structural_similarity
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.loss.flow_matching import FlowMatching
from src.unet.io import load
from src.utils.std_soft_glyph import StdSoftGlyphStore

CHECKPOINT = "runs/serve_incoming/runs/clean7_pair/S4/checkpoints/0050000.pt"
OUTPUT = "runs/stroke_repair/diagnostics"
VAE9K = "assets/flux-full/posttrain_1205/decoder_polish_10k/vae_0009000"
PANEL = "書其可人月者得作一二天地水龍後長無心年明"
CFG_SCALES = (0.5, 0.8, 1.0, 1.5, 2.0, 3.0)
HEUN_STEPS = (25, 50, 100)
THRESHOLDS = (0.15, 0.3, 0.5, 0.7)


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select_panel(rows, bank_root, target_slot, unseen_count=4):
    counts = Counter(r["character"] for r in rows)
    by_char = {}
    for row in rows:
        by_char.setdefault(row["character"], []).append(row)
    with (bank_root / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        available = {r["character"] for r in csv.DictReader(stream)}
    preferred = {r["character"] for r in rows if r["slot_name"] == target_slot}
    ordered = [c for c in PANEL if c in preferred and c in available]
    ordered += sorted(preferred & available - set(ordered), key=lambda c: (counts[c], c))
    unseen = sorted(available - preferred, key=lambda c: (counts[c], c))
    chars = list(dict.fromkeys(ordered[:16] + unseen[:unseen_count]))
    for c in ordered + unseen:
        if len(chars) == 20:
            break
        if c not in chars:
            chars.append(c)
    if len(chars) != 20:
        raise ValueError(f"Need 20 characters with STD glyphs, got {len(chars)}")
    selected = []
    for char in chars:
        pool = by_char[char]
        pool = sorted(pool, key=lambda r: (r["slot_name"] != target_slot,
                                           r["script"] != "楷", int(r["img_id"])))
        selected.append(pool[0])
    return selected


def load_gray(rows):
    images = []
    for row in rows:
        path = Path(row["image_path"])
        if not path.is_absolute():
            path = ROOT / path
        images.append(np.asarray(Image.open(path).convert("L"), dtype=np.uint8))
    if len({x.shape for x in images}) != 1:
        raise ValueError("Panel images have inconsistent shapes")
    return np.stack(images)


def to_vae_input(images):
    x = torch.from_numpy(images).to("cuda", torch.float32).div_(127.5).sub_(1)
    return x[:, None].expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


def encode(vae, images, cfg, microbatch):
    result = []
    with torch.inference_mode():
        for start in range(0, len(images), microbatch):
            x = to_vae_input(images[start:start + microbatch])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = vae.encode(x).latent_dist.mode().float()
            result.append(((z - cfg.vae_shift_factor) * cfg.vae_scaling_factor).cpu().numpy())
    return np.concatenate(result)


def decode(vae, latents, cfg, microbatch):
    result = []
    with torch.inference_mode():
        for start in range(0, len(latents), microbatch):
            z = torch.from_numpy(latents[start:start + microbatch]).to("cuda", torch.float32)
            z = z.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rgb = vae.decode(z / cfg.vae_scaling_factor + cfg.vae_shift_factor).sample.float()
            gray = rgb.mean(1).clamp(-1, 1).add_(1).mul_(127.5).round_().byte().squeeze(1)
            result.append(gray.permute(0, 2, 1).contiguous().cpu().numpy())
    return np.concatenate(result)


def load_vae(path):
    vae = AutoencoderKL.from_pretrained(path, local_files_only=True)
    return vae.to("cuda").eval().requires_grad_(False).to(memory_format=torch.channels_last)


def sample(model, cfg, bank, rows, noise, steps, scale, microbatch):
    writers = json.loads(Path(cfg.callig_remap_json).read_text())
    scripts = json.loads(Path(cfg.font_remap_json).read_text())
    conditions = []
    for row in rows:
        sid, wid = int(row["script_id"]), int(row["calligrapher_id"])
        g = bank.get(sid, row["character"], sigma=cfg.std_soft_eval_sigma).reshape(1, 64, 64)
        conditions.append((scripts[str(sid)], writers[str(wid)], g))
    fm = FlowMatching(num_steps=steps, sampler="heun")
    times = fm._schedule(steps, "cuda")
    output = []
    with torch.inference_mode():
        for start in range(0, len(rows), microbatch):
            stop = min(start + microbatch, len(rows))
            part = conditions[start:stop]
            script = torch.tensor([x[0] for x in part], device="cuda")
            writer = torch.tensor([x[1] for x in part], device="cuda")
            glyph = torch.stack([x[2] for x in part]).cuda().float()
            z = torch.from_numpy(noise[start:stop]).to("cuda", torch.float32)
            z = z.contiguous(memory_format=torch.channels_last)

            def velocity(x, t):
                kw = dict(y_script=script, y_callig=writer, g=glyph)
                if scale == 1.0:
                    return fm._v(model, x, t, kw, 4).float()
                paired = dict(y_script=script.repeat(2), g=glyph.repeat(2, 1, 1, 1),
                              y_callig=torch.cat([writer, torch.full_like(writer, model.num_writers)]))
                v = fm._v(model, torch.cat([x, x]), t.repeat(2), paired, 4).float()
                cond, null = v.chunk(2)
                return null + scale * (cond - null)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                for j in range(steps):
                    dt = times[j + 1] - times[j]
                    v1 = velocity(z, times[j].expand(stop - start))
                    v2 = velocity(z + dt * v1, times[j + 1].expand(stop - start))
                    z = z + dt * (0.5 * (v1 + v2))
            output.append(z.float().cpu().numpy())
    return np.concatenate(output)


def topology(mask):
    skel = skeletonize(mask)
    degree = convolve(skel.astype(np.int16), np.ones((3, 3), np.int16), mode="constant", cval=0) - skel
    _, components = label(mask)
    return skel, int((skel & (degree == 1)).sum()), int((skel & (degree >= 3)).sum()), int(components)


def compare(gt, pred):
    gm, pm = gt < 128, pred < 128
    gs, ge, gj, gc = topology(gm)
    ps, pe, pj, pc = topology(pm)
    union = int((gs | ps).sum())
    inter = int((gs & ps).sum())
    chamfer = 0.5 * (distance_transform_edt(~gs)[ps].mean() if ps.any() else 1.0
                     + distance_transform_edt(~ps)[gs].mean() if gs.any() else 1.0)
    return dict(
        mae=float(np.abs(gt.astype(np.float32) - pred.astype(np.float32)).mean() / 255),
        ssim=float(structural_similarity(gt, pred, data_range=255)),
        ink_iou=float((gm & pm).sum() / max(1, (gm | pm).sum())),
        soft_ink_ratio=float(pm.sum() / max(1, gm.sum())),
        skeleton_iou=float(inter / max(1, union)),
        chamfer=float(chamfer / max(gt.shape)),
        endpoint_density=float(pe / max(1, ps.sum())),
        branch_density=float(pj / max(1, ps.sum())),
        endpoint_delta=int(pe - ge),
        branch_delta=int(pj - gj),
        components=int(pc),
        frag_ratio=float(pc / max(1, gc)),
    )


def summarize(records):
    return {key: float(np.mean([r[key] for r in records])) for key in records[0] if key != "index"}


def save_sheet(images, path, title):
    thumb, cols = 128, 5
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("L", (cols * thumb, rows * (thumb + 18)), 255)
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 2), title, fill=0)
    for i, image in enumerate(images):
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 18) + 18
        sheet.paste(Image.fromarray(image).resize((thumb, thumb), Image.Resampling.NEAREST), (x, y))
        draw.text((x + 3, y + 3), str(i), fill=0)
    sheet.save(path)


def compatible_vae9k(path):
    path = Path(path)
    if not path.is_dir():
        return False, "not found"
    config = json.loads((path / "config.json").read_text())
    ok = config.get("latent_channels") == 4 and config.get("in_channels", 3) == 3 and config.get("out_channels", 3) == 3
    return ok, config


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--vae9k", default=VAE9K)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=90)
    args = parser.parse_args()
    if args.microbatch < 1 or not torch.cuda.is_available():
        raise ValueError("CUDA and positive microbatch are required")
    checkpoint, output = Path(args.checkpoint), Path(args.output)
    marker = json.loads(checkpoint.with_suffix(".pt.done").read_text())
    if marker["step"] != 50000 or marker["size"] != checkpoint.stat().st_size:
        raise ValueError("Checkpoint completion marker mismatch")
    model, cfg, ck = load(checkpoint, "cuda", use_ema=True)
    if ck["train_steps"] != 50000 or cfg.pair_fraction != 0.25:
        raise ValueError("Unexpected clean7_pair checkpoint identity")
    del ck
    model.requires_grad_(False).to(memory_format=torch.channels_last)
    bank = StdSoftGlyphStore(cfg.std_soft_root, preload=False)
    rows = select_panel(read_rows(cfg.data_csv), Path(cfg.std_soft_root), "宋徽宗_楷")
    gt = load_gray(rows)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    noise = torch.randn(len(rows), 4, 32, 32, device="cuda", generator=generator).cpu().numpy()
    output.mkdir(parents=True, exist_ok=True)
    vae = load_vae(cfg.vae_path)
    gt_latents = encode(vae, gt, cfg, args.microbatch)
    outputs = {"GT": gt, "D0_vae_roundtrip": decode(vae, gt_latents, cfg, args.microbatch)}
    np.save(output / "D0_gt_latents.npy", gt_latents)
    print("D0 complete", flush=True)
    latents = {}
    for scale in CFG_SCALES:
        name = f"D1_cfg{scale:.1f}"
        z = sample(model, cfg, bank, rows, noise, 50, scale, args.microbatch)
        latents[name] = z
        outputs[name] = decode(vae, z, cfg, args.microbatch)
        np.save(output / f"{name}_latents.npy", z)
        print(name, "complete", flush=True)
    for steps in HEUN_STEPS:
        name = f"D2_heun{steps}"
        if steps == 50:
            z = latents["D1_cfg1.0"]
        else:
            z = sample(model, cfg, bank, rows, noise, steps, 1.0, args.microbatch)
            np.save(output / f"{name}_latents.npy", z)
        outputs[name] = outputs["D1_cfg1.0"] if steps == 50 else decode(vae, z, cfg, args.microbatch)
        print(name, "complete", flush=True)
    base = outputs["D2_heun50"]
    for threshold in THRESHOLDS:
        outputs[f"D4_threshold{threshold:.2f}"] = np.where(base < threshold * 255, 0, 255).astype(np.uint8)
    d3 = {"status": "skipped", "path": str(args.vae9k)}
    ok, detail = compatible_vae9k(args.vae9k)
    if ok:
        del vae
        torch.cuda.empty_cache()
        vae9k = load_vae(args.vae9k)
        outputs["D3_vae9k"] = decode(vae9k, latents["D1_cfg1.0"], cfg, args.microbatch)
        d3.update(status="complete", config=detail)
        del vae9k
        torch.cuda.empty_cache()
        print("D3 complete", flush=True)
    else:
        d3["reason"] = detail
    methods = {}
    for name, images in outputs.items():
        np.save(output / f"{name}.npy", images)
        save_sheet(images, output / f"{name}.png", name)
        records = [dict(index=i, **compare(gt[i], images[i])) for i in range(len(rows))]
        methods[name] = {"summary": summarize(records), "samples": records}
    report = dict(
        checkpoint=str(checkpoint), marker=marker, weights="ema", seed=args.seed,
        microbatch=args.microbatch, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        selection="16 preferred-slot characters plus 4 deterministic characters unseen in that slot",
        characters=[dict(index=i, character=r["character"], slot=r["slot_name"], img_id=r["img_id"],
                         preferred_slot_seen=r["slot_name"] == "宋徽宗_楷") for i, r in enumerate(rows)],
        methods=methods, d3=d3,
    )
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps({"output": str(output), "peak_reserved_gib": report["peak_reserved_gib"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
