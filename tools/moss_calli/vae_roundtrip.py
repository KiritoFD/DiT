"""T2: FLUX.2 VAE round-trip on real grayscale calligraphy.

灰度 PNG -> RGB 复制 -> [-1,1] -> encode().latent_dist.mode() -> pack2
-> BN norm -> BN denorm -> unpack2 -> decode() -> 对比原图。
报告 PSNR / SSIM / Ink-IoU(Otsu) / pack-unpack 恒等误差。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    # 单通道 SSIM，7x7 uniform window, 简化实现（与 eval 口径不同，仅 T2 sanity）
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    k = torch.ones(1, 1, 7, 7, device=a.device) / 49.0
    mu_a = torch.nn.functional.conv2d(a, k, padding=3)
    mu_b = torch.nn.functional.conv2d(b, k, padding=3)
    va = torch.nn.functional.conv2d(a * a, k, padding=3) - mu_a ** 2
    vb = torch.nn.functional.conv2d(b * b, k, padding=3) - mu_b ** 2
    cov = torch.nn.functional.conv2d(a * b, k, padding=3) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2))
    return float(s.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--images", nargs="*", default=[], help="PNG paths (ignored when --csv given)")
    ap.add_argument("--csv", default=None, help="csv containing image_path column; --images then is ignored count-wise")
    ap.add_argument("--data-root", default=None, help="root that image_path is relative to (default: csv parent's parent)")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from diffusers import AutoencoderKLFlux2
    from src.moss_calli.vae_contract import encode_moss, decode_moss, pack2, unpack2, bn_norm, bn_denorm

    device = a.device
    vae = AutoencoderKLFlux2.from_pretrained(str(Path(a.model_dir) / "vae"), torch_dtype=torch.float32).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    paths = []
    if a.csv:
        import csv
        with open(a.csv, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        rng = np.random.default_rng(a.seed)
        idx = rng.choice(len(rows), min(a.n, len(rows)), replace=False)
        root = Path(a.data_root) if a.data_root else Path(a.csv).resolve().parent.parent
        for i in idx:
            p = Path(rows[int(i)]["image_path"])
            paths.append(p if p.is_absolute() else root / p)
    else:
        paths = [Path(p) for p in a.images[: a.n]]

    imgs, metas = [], []
    for p in paths:
        im = Image.open(p).convert("L")
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        imgs.append(arr)
        metas.append(p.name)
    x = torch.from_numpy(np.stack(imgs))[:, None].repeat(1, 3, 1, 1).to(device)  # [B,3,256,256] in [-1,1]

    z_norm = encode_moss(vae, x)                       # [B,128,16,16]
    # pack/unpack 恒等校验（绕过 BN）
    z_raw = vae.encode(x).latent_dist.mode()
    ident = (unpack2(pack2(z_raw)) - z_raw).abs().max().item()
    rec = decode_moss(vae, z_norm)[:, :1]              # 取 R 通道
    rec01 = ((rec + 1) / 2).clamp(0, 1)
    gt01 = ((x[:, :1] + 1) / 2).clamp(0, 1)

    mse = ((rec01 - gt01) ** 2).flatten(1).mean(1)
    psnr = (-10 * torch.log10(mse.clamp_min(1e-12))).cpu().numpy()
    ssim = float(_ssim(rec01, gt01))
    # ink IoU (Otsu-ish: 固定阈值 0.5 于 0-1 空间)
    ink_pred = (rec01 < 0.5).float()
    ink_gt = (gt01 < 0.5).float()
    inter = (ink_pred * ink_gt).flatten(1).sum(1)
    union = ((ink_pred + ink_gt) > 0).float().flatten(1).sum(1)
    iou = (inter / union.clamp_min(1)).cpu().numpy()

    rep = {
        "vae_dir": str(Path(a.model_dir) / "vae"),
        "n": len(imgs),
        "pack_unpack_max_abs": ident,
        "psnr_mean": float(psnr.mean()), "psnr_min": float(psnr.min()),
        "ssim": ssim,
        "ink_iou_mean": float(iou.mean()), "ink_iou_min": float(iou.min()),
        "z_norm_shape": list(z_norm.shape),
        "z_norm_finite": bool(torch.isfinite(z_norm).all()),
        "sample": metas[:5],
    }
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
