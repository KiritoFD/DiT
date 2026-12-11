"""5-minute diagnostic on 4090: STD input check + Writer/Full CFG + AutoGuidance (pair110 vs 50k) + pix_sharp 112.5k + VAE 9k."""
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.eval.decoder import _get_vae
from src.eval.in_mem_eval import _get_cache
from src.eval.metrics import frag_ratio, ssim
from src.eval.metrics_ink import ink_iou
from src.eval.sampler import build_diffusion, sample_latents
from src.unet.io import eval_args, load
from tools.posttrain_1203.evaluate import align_characters


class FullCondCFGModel(nn.Module):
    """Classifier-free guidance dropping both writer and script tokens in the unconditional branch."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.std_soft_cond = getattr(inner, "std_soft_cond", True)
        self.use_glyph_cond = getattr(inner, "use_glyph_cond", True)
        self.num_writers = inner.num_writers
        self.num_scripts = inner.num_scripts

    def forward_with_cfg(self, x, t, y_callig, y_char=None, cfg_scale=1.0, g=None, y_script=None, **kw):
        cond = self.inner(x, t, y_callig, y_char, g=g, y_script=y_script)
        if cfg_scale == 1.0:
            return cond
        uncond = self.inner(
            x, t,
            torch.full_like(y_callig, self.num_writers),
            y_char,
            g=g,
            y_script=torch.full_like(y_script, self.num_scripts) if y_script is not None else None,
        )
        return uncond + float(cfg_scale) * (cond - uncond)


class AutoGuidanceModel(nn.Module):
    """Karras AutoGuidance extrapolating strong model away from a weaker earlier checkpoint."""
    def __init__(self, strong, weak, w: float):
        super().__init__()
        self.strong = strong
        self.weak = weak
        self.w = float(w)
        self.std_soft_cond = getattr(strong, "std_soft_cond", True)
        self.use_glyph_cond = getattr(strong, "use_glyph_cond", True)

    def forward_with_cfg(self, x, t, y_callig, y_char=None, cfg_scale=1.0, g=None, y_script=None, **kw):
        vs = self.strong(x, t, y_callig, y_char, g=g, y_script=y_script)
        vw = self.weak(x, t, y_callig, y_char, g=g, y_script=y_script)
        return vs + self.w * (vs - vw)


def decode_to_rgb01_and_pil(vae, latents, sf: float, shift: float):
    imgs_np, pils = [], []
    for i in range(0, len(latents), 8):
        lat = latents[i:i + 8].to("cuda")
        dec = vae.decode(lat / sf + shift).sample.float().clamp(-1.0, 1.0)
        rgb01 = ((dec + 1.0) * 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
        for arr in rgb01:
            imgs_np.append(arr)
            pils.append(Image.fromarray((arr * 255.0).round().astype(np.uint8)))
    return imgs_np, pils


def main():
    root = _REPO_ROOT
    eval_csv = root / "assets/remote96_eval_20261121/eval/eval_test200.csv"
    pair110_ckpt = root / "assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt"
    ckpt_50k = root / "assets/flux-full/runs/S4_top8_flux_full/checkpoints/0050000.pt"
    pix112_ckpt = root / "assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_pixel_sharp_complete/checkpoints/0112500.pt"
    vae_9k = root / "assets/flux-full/posttrain_1205/decoder_polish_10k/vae_0009000"
    out_dir = root / "assets/flux-full/posttrain_1206/diag_cfg_ag"
    out_dir.mkdir(parents=True, exist_ok=True)

    with eval_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    model_110, cfg, _ = load(str(pair110_ckpt), "cuda", use_ema=True)
    model_110.eval().requires_grad_(False)
    aligned_csv, remap = align_characters(cfg.data_csv, rows, out_dir)
    cfg = replace(cfg, eval_csv=str(aligned_csv), char_remap_json=str(remap), eval_steps=50, eval_batch=16, output=str(out_dir))
    args = eval_args(cfg)

    panel = _get_cache(str(aligned_csv), 200, "", None, args)
    all_rows = panel["rows"]
    hz_indices = [i for i, r in enumerate(all_rows) if r["calligrapher"] == "宋徽宗" and r["script"] == "楷"]
    extra_indices = [0, 1, 19, 37, 77, 191]
    sel = hz_indices + extra_indices

    noise_sub = panel["noise"][sel]
    skel_sub = panel["skels_latent"][sel]
    conds_sub = [panel["conds"][i] for i in sel]
    hier_sub = tuple([ax[i] for i in sel] for ax in panel["hier_conds"]) if panel.get("hier_conds") is not None else None

    gt_np = []
    gt_pils = []
    for i in sel:
        g_arr = ((panel["gts"][i].clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy()
        gt_np.append(g_arr)
        gt_pils.append(Image.fromarray((g_arr * 255.0).round().astype(np.uint8)))

    diff = build_diffusion(50, "flow", {"t_sampler": "logit_normal", "sampler": "heun", "shift": 1.0})
    sf, shift = cfg.vae_scaling_factor, cfg.vae_shift_factor
    vae_base = _get_vae("cuda", cfg.vae_path, shift)
    vae_pol = _get_vae("cuda", str(vae_9k), shift)
    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)

    model_50, _, _ = load(str(ckpt_50k), "cuda", use_ema=True)
    model_50.eval().requires_grad_(False)
    model_pix, _, _ = load(str(pix112_ckpt), "cuda", use_ema=True)
    model_pix.eval().requires_grad_(False)

    sweeps = [
        ("pair110 CFG1.0", model_110, 1.0, vae_base),
        ("W-CFG 1.5", model_110, 1.5, vae_base),
        ("W-CFG 2.0", model_110, 2.0, vae_base),
        ("W-CFG 2.5", model_110, 2.5, vae_base),
        ("FullCFG 2.0", FullCondCFGModel(model_110), 2.0, vae_base),
        ("AG w=0.5", AutoGuidanceModel(model_110, model_50, 0.5), 1.0, vae_base),
        ("AG w=1.0", AutoGuidanceModel(model_110, model_50, 1.0), 1.0, vae_base),
        ("AG w=1.5", AutoGuidanceModel(model_110, model_50, 1.5), 1.0, vae_base),
        ("pix112.5k", model_pix, 1.0, vae_base),
        ("pair110+vae9k", model_110, 1.0, vae_pol),
    ]

    results = {}
    tiles = {}
    with torch.inference_mode():
        for name, mdl, cfg_s, vae_use in sweeps:
            lats = sample_latents(mdl, diff, noise_sub, conds_sub, cfg_s, 16, "cuda", skel=skel_sub, hier_conds=hier_sub)
            imgs_np, pils = decode_to_rgb01_and_pil(vae_use, lats, sf, shift)
            p_t = torch.from_numpy(np.stack(imgs_np)).permute(0, 3, 1, 2).cuda() * 2.0 - 1.0
            g_t = torch.from_numpy(np.stack(gt_np)).permute(0, 3, 1, 2).cuda() * 2.0 - 1.0
            lp_vals = lpips_fn(p_t, g_t).reshape(-1).cpu().tolist()

            row_scores = []
            for p_arr, g_arr, lp_v in zip(imgs_np, gt_np, lp_vals):
                p_ink = 1.0 - p_arr.mean(axis=2)
                g_ink = 1.0 - g_arr.mean(axis=2)
                row_scores.append({
                    "ssim": float(ssim(p_arr, g_arr)),
                    "lpips": float(lp_v),
                    "ink_iou": float(ink_iou(p_arr, g_arr, thresh=0.5)),
                    "frag_ratio": float(frag_ratio(p_arr, g_arr, thresh=0.5)),
                    "soft_ink_ratio": float(p_ink.mean() / max(g_ink.mean(), 1e-6)),
                })
            tiles[name] = pils
            results[name] = {
                "hz9_ssim": float(np.mean([row_scores[k]["ssim"] for k in range(len(hz_indices))])),
                "hz9_lpips": float(np.mean([row_scores[k]["lpips"] for k in range(len(hz_indices))])),
                "hz9_ink_iou": float(np.mean([row_scores[k]["ink_iou"] for k in range(len(hz_indices))])),
                "hz9_frag": float(np.mean([row_scores[k]["frag_ratio"] for k in range(len(hz_indices))])),
                "hz9_soft_ink": float(np.mean([row_scores[k]["soft_ink_ratio"] for k in range(len(hz_indices))])),
                "per_row": [
                    {
                        "idx": sel[k],
                        "char": all_rows[sel[k]]["character"],
                        "calligrapher": all_rows[sel[k]]["calligrapher"],
                        "script": all_rows[sel[k]]["script"],
                        **row_scores[k],
                    }
                    for k in range(len(sel))
                ],
            }
            print(
                f"{name:<15} | hz9 SSIM={results[name]['hz9_ssim']:.4f} LPIPS={results[name]['hz9_lpips']:.4f} "
                f"IoU={results[name]['hz9_ink_iou']:.4f} Frag={results[name]['hz9_frag']:.3f} SoftInk={results[name]['hz9_soft_ink']:.3f}",
                flush=True,
            )

    std_pils = []
    std_stats = {}
    for k, idx in enumerate(sel):
        g_arr = skel_sub[k, 0].numpy()
        std_stats[f"{all_rows[idx]['character']}_{all_rows[idx]['img_id']}"] = {
            "ink_mean": float(g_arr.mean()),
            "ink_max": float(g_arr.max()),
            "nonzero_frac": float((g_arr > 0.1).mean()),
        }
        img_u8 = np.clip((1.0 - g_arr) * 255.0, 0, 255).astype(np.uint8)
        std_pils.append(Image.fromarray(img_u8).convert("RGB").resize((256, 256), Image.Resampling.NEAREST))
    results["std_input_stats"] = std_stats

    font_p = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if not font_p.is_file():
        font_p = root / "tools/fonts/SimHei.ttf"
    tf = ImageFont.truetype(str(font_p), 24)
    bf = ImageFont.truetype(str(font_p), 17)
    sf_font = ImageFont.truetype(str(font_p), 13)

    col_names = ["GT", "STD In(64)"] + [s[0] for s in sweeps]
    cell, gap, margin, label_w = 176, 8, 20, 175
    header_h, row_h, footer_h = 110, cell + 34, 40
    W = margin * 2 + label_w + len(col_names) * (cell + gap) - gap
    H = header_h + len(sel) * row_h + footer_h
    canvas = Image.new("RGB", (W, H), "#f4f6f9")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 16), "Pair110 Zero-Training CFG / AutoGuidance Sweep + STD Input + pix112.5k + vae9k (15 chars, Heun50)", font=tf, fill="#152238")
    draw.text((margin, 48), "Bottom caption: SSIM / Ink-IoU / Frag | Green STD check shows raw 64x64 input condition completeness", font=sf_font, fill="#425466")

    for ci, cname in enumerate(col_names):
        x = margin + label_w + ci * (cell + gap)
        tw = draw.textlength(cname, font=bf)
        draw.text((x + (cell - tw) / 2, 78), cname, font=bf, fill="#152238")

    for ri, idx in enumerate(sel):
        y = header_h + ri * row_h
        r = all_rows[idx]
        draw.text((margin, y + 18), f"{r['calligrapher']}·{r['script']}", font=bf, fill="#152238")
        draw.text((margin, y + 46), f"{r['character']} (#{idx})", font=tf, fill="#0f172a")
        draw.text((margin, y + 84), f"img {r['img_id']}", font=sf_font, fill="#64748b")

        x = margin + label_w
        canvas.paste(gt_pils[ri].resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
        draw.rectangle((x, y, x + cell, y + cell), outline="#cbd5e1")
        draw.text((x + 6, y + cell + 4), "GT", font=sf_font, fill="#475569")
        x += cell + gap

        canvas.paste(std_pils[ri].resize((cell, cell), Image.Resampling.NEAREST), (x, y))
        draw.rectangle((x, y, x + cell, y + cell), outline="#94a3b8")
        st = std_stats[f"{r['character']}_{r['img_id']}"]
        draw.text((x + 6, y + cell + 4), f"mean:{st['ink_mean']:.3f}", font=sf_font, fill="#1b6b3a")
        x += cell + gap

        for sname, _, _, _ in sweeps:
            canvas.paste(tiles[sname][ri].resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
            draw.rectangle((x, y, x + cell, y + cell), outline="#cbd5e1")
            sc = results[sname]["per_row"][ri]
            draw.text((x + 4, y + cell + 4), f"{sc['ssim']:.3f}/{sc['ink_iou']:.3f}/{sc['frag_ratio']:.1f}", font=sf_font, fill="#334155")
            x += cell + gap

    poster_p = out_dir / "diag_cfg_autoguidance_15.png"
    canvas.save(poster_p)
    (out_dir / "diag_cfg_autoguidance_15.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DIAG_DONE", poster_p)


if __name__ == "__main__":
    main()
