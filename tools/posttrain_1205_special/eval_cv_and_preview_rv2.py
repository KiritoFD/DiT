"""Step 1: Evaluate cv_solidify_calligraphy on patch115k eval200 & preview restoration_v2 training target repair."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import lpips
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.eval.metrics import frag_ratio, mse, skel_iou, ssim
from src.eval.metrics_ink import ink_iou, ink_ssim
from tools.posttrain_1203.report.poster import rows_from, select_panel
from tools.posttrain_1205_special.cv_solidify import cv_solidify_calligraphy


def score_eval_dir(eval_dir: Path, step: int, apply_cv: bool, lpips_fn, out_png_dir: Path | None = None):
    batch_rows = list(csv.DictReader((eval_dir / "eval_stdskel_batch.csv").open(encoding="utf-8-sig")))
    sample_dir = eval_dir / "eval_samples_ctrl" / f"step{step:07d}" / "eval200fix"
    if out_png_dir is not None:
        out_png_dir.mkdir(parents=True, exist_ok=True)

    preds_rgb, gts_rgb, per_row = [], [], []
    for r in batch_rows:
        idx = int(r["idx"])
        with Image.open(sample_dir / f"gt{idx}.png") as im_g:
            g_arr = np.asarray(im_g.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(sample_dir / f"g{idx}.png") as im_p:
            if apply_cv:
                gray = np.asarray(im_p.convert("L"), dtype=np.uint8)
                sol = cv_solidify_calligraphy(gray, is_training_source=False)
                p_pil = Image.fromarray(sol, mode="L").convert("RGB")
                if out_png_dir is not None:
                    p_pil.save(out_png_dir / f"g{idx}.png")
                p_arr = np.asarray(p_pil, dtype=np.float32) / 255.0
            else:
                p_arr = np.asarray(im_p.convert("RGB"), dtype=np.float32) / 255.0
        preds_rgb.append(p_arr)
        gts_rgb.append(g_arr)

    with torch.inference_mode():
        lp_all = []
        for s in range(0, len(preds_rgb), 32):
            pt = torch.from_numpy(np.stack(preds_rgb[s:s + 32])).permute(0, 3, 1, 2).cuda() * 2.0 - 1.0
            gt = torch.from_numpy(np.stack(gts_rgb[s:s + 32])).permute(0, 3, 1, 2).cuda() * 2.0 - 1.0
            lp_all.extend(lpips_fn(pt, gt).reshape(-1).cpu().tolist())

    for r, p, g, lp in zip(batch_rows, preds_rgb, gts_rgb, lp_all):
        p_ink = 1.0 - p.mean(axis=2)
        g_ink = 1.0 - g.mean(axis=2)
        sir = float(p_ink.mean() / max(float(g_ink.mean()), 1e-6))
        per_row.append({
            "idx": int(r["idx"]),
            "img_id": int(r["img_id"]),
            "char": r["char"],
            "script": r["script"],
            "calligrapher": r["calligrapher"],
            "ssim": float(ssim(p, g)),
            "mse": float(mse(p, g)),
            "lpips": float(lp),
            "ink_ssim": float(ink_ssim(p, g)),
            "ink_iou": float(ink_iou(p, g, thresh=0.5)),
            "skel_iou": float(skel_iou(p, g, thresh=0.5)),
            "frag_ratio": float(frag_ratio(p, g, thresh=0.5)),
            "soft_ink_ratio": sir,
            "near_blank": float(p_ink.mean() < 0.01),
        })

    summary = {k: float(np.mean([x[k] for x in per_row])) for k in ("ssim", "lpips", "mse", "ink_ssim", "ink_iou", "skel_iou", "frag_ratio", "soft_ink_ratio", "near_blank")}
    by_slot = defaultdict(list)
    for x in per_row:
        by_slot[(x["calligrapher"], x["script"])].append(x)
    slot_summary = {
        f"{k[0]}/{k[1]}": {
            "n": len(v),
            "ssim": float(np.mean([x["ssim"] for x in v])),
            "lpips": float(np.mean([x["lpips"] for x in v])),
            "ink_iou": float(np.mean([x["ink_iou"] for x in v])),
            "frag_ratio": float(np.mean([x["frag_ratio"] for x in v])),
            "soft_ink_ratio": float(np.mean([x["soft_ink_ratio"] for x in v])),
        }
        for k, v in sorted(by_slot.items())
    }
    return summary, slot_summary, {x["img_id"]: x for x in per_row}


def main():
    root = _REPO_ROOT
    out_dir = root / "assets/flux-full/posttrain_1206/cv_step1_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)

    d110 = root / "assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/gpu_eval_110000"
    d115 = root / "assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_patchgan_lpips_clean57k/gpu_eval_115000"
    d115_v9 = root / "assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_patchgan_lpips_clean57k/gpu_eval_115000_vae9k"

    s_110, sl_110, b_110 = score_eval_dir(d110, 110000, False, lpips_fn)
    s_115, sl_115, b_115 = score_eval_dir(d115, 115000, False, lpips_fn)
    cv115_dir = out_dir / "patch115_cv_pngs"
    s_115cv, sl_115cv, b_115cv = score_eval_dir(d115, 115000, True, lpips_fn, cv115_dir)
    cv115v9_dir = out_dir / "patch115_v9_cv_pngs"
    s_115v9cv, sl_115v9cv, b_115v9cv = score_eval_dir(d115_v9, 115000, True, lpips_fn, cv115v9_dir)

    report = {
        "global": {
            "pair110": s_110,
            "patch115k": s_115,
            "patch115k+CV": s_115cv,
            "patch115k+vae9k+CV": s_115v9cv,
        },
        "slots": {
            "pair110": sl_110,
            "patch115k": sl_115,
            "patch115k+CV": sl_115cv,
            "patch115k+vae9k+CV": sl_115v9cv,
        },
    }
    print("=== STEP 1 GLOBAL (eval200, n=200) ===")
    for name, s in report["global"].items():
        print(f"{name:<20} SSIM={s['ssim']:.4f} LPIPS={s['lpips']:.4f} MSE={s['mse']:.4f} InkIoU={s['ink_iou']:.4f} SkelIoU={s['skel_iou']:.5f} Frag={s['frag_ratio']:.3f} SoftInk={s['soft_ink_ratio']:.4f}")
    print("\n=== STEP 1 KEY SLOTS ===")
    for slot in ("宋徽宗/楷", "颜真卿/楷", "怀素/草", "欧阳询/楷", "黄庭坚/行"):
        print(f"[{slot}]")
        for name in ("pair110", "patch115k", "patch115k+CV", "patch115k+vae9k+CV"):
            d = report["slots"][name][slot]
            print(f"  {name:<20} SSIM={d['ssim']:.4f} LPIPS={d['lpips']:.4f} IoU={d['ink_iou']:.4f} Frag={d['frag_ratio']:.2f} SoftInk={d['soft_ink_ratio']:.3f}")

    # Render Huizong 9-char poster comparing GT | pair110 | patch115k | patch115k+CV | patch115k+vae9k+CV
    font_p = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if not font_p.is_file():
        font_p = root / "tools/fonts/SimHei.ttf"
    tf = ImageFont.truetype(str(font_p), 22)
    rf = ImageFont.truetype(str(font_p), 24)
    bf = ImageFont.truetype(str(font_p), 17)
    sf_f = ImageFont.truetype(str(font_p), 13)

    cols = [
        ("GT", d110 / "eval_samples_ctrl/step0110000/eval200fix", "gt", None),
        ("pair110", d110 / "eval_samples_ctrl/step0110000/eval200fix", "g", b_110),
        ("patch115k", d115 / "eval_samples_ctrl/step0115000/eval200fix", "g", b_115),
        ("patch115k+CV", cv115_dir, "g", b_115cv),
        ("patch115+v9+CV", cv115v9_dir, "g", b_115v9cv),
    ]

    def make_poster(rows_sel, title, fname):
        cell, gap, margin, lw = 210, 10, 22, 175
        hh, rh, fh = 110, cell + 30, 36
        W = margin * 2 + lw + len(cols) * (cell + gap) - gap
        H = hh + len(rows_sel) * rh + fh
        canvas = Image.new("RGB", (W, H), "#f3f5f8")
        draw = ImageDraw.Draw(canvas)
        draw.text((margin, 16), title, font=tf, fill="#152238")
        draw.text((margin, 46), f"Global patch115k+CV: SSIM={s_115cv['ssim']:.4f} LPIPS={s_115cv['lpips']:.4f} IoU={s_115cv['ink_iou']:.4f} Frag={s_115cv['frag_ratio']:.2f} SoftInk={s_115cv['soft_ink_ratio']:.3f}", font=sf_f, fill="#425466")
        for ci, (lbl, _, _, _) in enumerate(cols):
            x = margin + lw + ci * (cell + gap)
            tw = draw.textlength(lbl, font=bf)
            draw.text((x + (cell - tw) / 2, 76), lbl, font=bf, fill="#152238")
        for ri, row in enumerate(rows_sel):
            y = hh + ri * rh
            idx, iid = row["idx"], row["img_id"]
            draw.text((margin, y + 24), f"{row['calligrapher']}", font=rf, fill="#152238")
            draw.text((margin, y + 60), f"{row['script']} · {row['character']}", font=rf, fill="#334155")
            draw.text((margin, y + 102), f"idx {idx} / {iid}", font=sf_f, fill="#64748b")
            for ci, (lbl, pdir, prefix, bmap) in enumerate(cols):
                x = margin + lw + ci * (cell + gap)
                im = Image.open(pdir / f"{prefix}{idx}.png").convert("RGB")
                canvas.paste(im.resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
                draw.rectangle((x, y, x + cell, y + cell), outline="#cbd5e1")
                if bmap is not None:
                    sc = bmap[iid]
                    cap = f"S:{sc['ssim']:.3f} I:{sc['ink_iou']:.3f} F:{sc['frag_ratio']:.1f} M:{sc['soft_ink_ratio']:.2f}"
                else:
                    cap = "GT reference"
                draw.text((x + 4, y + cell + 4), cap, font=sf_f, fill="#334155")
        canvas.save(out_dir / fname)

    all_110 = rows_from(d110 / "eval_stdskel_batch.csv")
    hz9 = sorted([r for r in all_110.values() if r["calligrapher"] == "宋徽宗" and r["script"] == "楷"], key=lambda r: r["idx"])
    make_poster(hz9, "Step 1: Inference CV Solidify on patch115k (Huizong 9 chars)", "poster_step1_cv_hz9.png")
    c20 = select_panel(all_110)
    make_poster(c20, "Step 1: Inference CV Solidify on patch115k (Common 20 panel)", "poster_step1_cv_c20.png")

    # Also test rv2_solid ink recovery on the same 12 samples (orig vs rv2 vs rv2_solid)
    rows57 = list(csv.DictReader((root / "assets/flux-full/clean_v2_57k/train.csv").open(encoding="utf-8-sig")))
    orig_map = {int(r["img_id"]): r["image_path"] for r in csv.DictReader((root / "assets/flux-full/train_weighted_50k.csv").open(encoding="utf-8-sig"))}
    samples = (
        [r for r in rows57 if r["calligrapher"] == "宋徽宗" and r["script"] == "楷" and r["v2_selected_origin"] == "restoration_v2"][:4]
        + [r for r in rows57 if r["calligrapher"] == "颜真卿" and r["script"] == "楷" and r["v2_selected_origin"] == "restoration_v2"][:4]
        + [r for r in rows57 if r["calligrapher"] == "怀素" and r["script"] == "草" and r["v2_selected_origin"] == "restoration_v2"][:4]
    )
    W_s, H_s = 640, len(samples) * 140 + 42
    cv_strip = Image.new("RGB", (W_s, H_s), "white")
    dr_s = ImageDraw.Draw(cv_strip)
    dr_s.text((10, 10), "orig(left) | rv2(mid) | rv2_solid CV(right)", font=bf, fill="black")
    for i, r in enumerate(samples):
        y = 38 + i * 140
        im_o = Image.open(orig_map[int(r["img_id"])]).convert("L").resize((128, 128))
        im_n = Image.open(r["image_path"]).convert("L").resize((128, 128))
        raw_n = np.asarray(Image.open(r["image_path"]).convert("L"), dtype=np.uint8)
        sol_n = cv_solidify_calligraphy(raw_n, is_training_source=True)
        im_s = Image.fromarray(sol_n, mode="L").resize((128, 128))
        mo = 1.0 - np.asarray(im_o).mean() / 255.0
        mn = 1.0 - np.asarray(im_n).mean() / 255.0
        ms = 1.0 - (sol_n.mean() / 255.0)
        cv_strip.paste(im_o.convert("RGB"), (180, y))
        cv_strip.paste(im_n.convert("RGB"), (326, y))
        cv_strip.paste(im_s.convert("RGB"), (472, y))
        dr_s.text((10, y + 36), f"{r['img_id']} ({r['character']})\no:{mo:.3f}\nrv2:{mn:.3f}\nsol:{ms:.3f}", font=sf_f, fill="black")
    cv_strip.save(out_dir / "rv2_solid_vs_orig_12.png")

    (out_dir / "step1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("STEP1_AND_RV2_PREVIEW_DONE")


if __name__ == "__main__":
    main()
