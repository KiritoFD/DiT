"""Losses for S10-cali-BW (VAE.md sections 5-7).

All image tensors are (B,1,256,256) in [-1,1] unless noted. LPIPS inputs are
RGB-replicated. FFT / LPIPS / Sobel math runs in FP32.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .prune import ink_weight_map

EPS_CHARB = 2 / 255


# ------------------------------------------------------------------ pixel
def pixel_loss(pred, target, weight):
    """Weighted Charbonnier: E[w * sqrt(d^2 + eps^2)]."""
    d = pred.float() - target.float()
    return (weight.float() * torch.sqrt(d * d + EPS_CHARB ** 2)).mean()


# ------------------------------------------------------------------ LPIPS
def to_rgb3(x):
    return x.float().clamp(-1, 1).repeat_interleave(3, dim=1)


def lpips_global(lp, pred, target, size=512):
    """LPIPS-Alex on images upscaled to `size` (perceptual scale only)."""
    p = F.interpolate(to_rgb3(pred), size, mode="bilinear", align_corners=False)
    t = F.interpolate(to_rgb3(target), size, mode="bilinear", align_corners=False)
    return lp(p, t).mean()


def sample_crop_centers(ink, bs, device, generator=None):
    """Per-sample 128x128 crop centers: 50% uniform, 50% ink-proportional.

    ink: (B,1,256,256) soft ink in [0,1]. Returns (B,2) int centers (cy,cx).
    """
    B = ink.shape[0]
    H = W = ink.shape[-1]
    c = 128
    lo, hi = c // 2, H - c // 2 - 1
    uni = torch.randint(lo, hi + 1, (B, 2), device=device,
                        generator=generator)
    # ink-proportional centers for ALL samples, then per-sample coin flip
    small = F.adaptive_avg_pool2d(ink.float(), 16).flatten(1)      # (B,256)
    small = small / small.sum(dim=1, keepdim=True).clamp_min(1e-8)
    pick = torch.multinomial(small, 1, generator=generator).squeeze(1)
    jit = torch.randint(-7, 8, (B, 2), device=device, generator=generator)
    cell = torch.stack([(pick // 16) * 16 + 8 + jit[:, 0],
                        (pick % 16) * 16 + 8 + jit[:, 1]], 1)
    ink_centers = cell.clamp(min=lo, max=hi)
    use_ink = (torch.rand(B, device=device, generator=generator) < 0.5)
    return torch.where(use_ink.view(-1, 1), ink_centers,
                       uni.clamp(min=lo, max=hi))


def lpips_local(lp, pred, target, ink, generator=None, crop=128, size=256):
    """LPIPS on identical 128px crops of pred/target, upscaled to `size`."""
    centers = sample_crop_centers(ink, pred.shape[0], pred.device, generator)
    B = pred.shape[0]
    out_p, out_t = [], []
    half = crop // 2
    for i in range(B):
        cy, cx = int(centers[i, 0]), int(centers[i, 1])
        y0, y1 = cy - half, cy + half
        x0, x1 = cx - half, cx + half
        out_p.append(pred[i:i + 1, :, y0:y1, x0:x1])
        out_t.append(target[i:i + 1, :, y0:y1, x0:x1])
    p = F.interpolate(to_rgb3(torch.cat(out_p)), size, mode="bilinear",
                      align_corners=False)
    t = F.interpolate(to_rgb3(torch.cat(out_t)), size, mode="bilinear",
                      align_corners=False)
    return lp(p, t).mean()


# ------------------------------------------------------------------ edge
def _sobel_kernels(device, dtype):
    k = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                     device=device, dtype=dtype) / 8.0
    return torch.stack((k, k.t()))[:, None]      # (2,1,3,3)


def edge_loss(pred, target):
    """Multi-scale Sobel L1 at scales {1,2,4} — VAE.md 7.1 / objectives.py."""
    kernels = _sobel_kernels(pred.device, torch.float32)
    total = pred.new_zeros(())
    for scale in (1, 2, 4):
        p = pred.float(); t = target.float()
        if scale > 1:
            p = F.avg_pool2d(p, scale)
            t = F.avg_pool2d(t, scale)
        total = total + F.l1_loss(
            F.conv2d(p, kernels, padding=1),
            F.conv2d(t, kernels, padding=1)) / 3
    return total


# ------------------------------------------------------------------ HF topband
def _radial_radius(h, w, device, dtype):
    """Census convention: r = sqrt((dy/(H/2))^2+(dx/(W/2))^2), NOT renormalized."""
    yy = torch.arange(h, device=device, dtype=dtype).view(-1, 1) - h / 2
    xx = torch.arange(w, device=device, dtype=dtype).view(1, -1) - w / 2
    return torch.sqrt((yy / (h / 2)) ** 2 + (xx / (w / 2)) ** 2)


def band_fraction(x, r_cut=0.5):
    """Fraction of FFT energy with r > r_cut — identical to hf_losses.py."""
    g = x.float()
    if g.shape[1] > 1:
        g = g.mean(dim=1, keepdim=True)
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    F = torch.fft.fftshift(torch.abs(torch.fft.fft2(g, norm="ortho")) ** 2,
                           dim=(-2, -1))
    r = _radial_radius(g.shape[-2], g.shape[-1], g.device, g.dtype)
    tot = F.sum(dim=(-2, -1), keepdim=True) + 1e-12
    return (F * (r > r_cut).to(F.dtype)).sum(dim=(-2, -1), keepdim=True) / tot


def hf_topband_loss(pred, target, r_cut=0.5):
    return F.l1_loss(band_fraction(pred, r_cut), band_fraction(target, r_cut))


# ------------------------------------------------------------------ ink map
def soft_ink(x, inverted):
    """m in [0,1]: 1-g normal, g inverted (VAE.md 2.2). x in [-1,1]."""
    g = (x.float() + 1.0) * 0.5
    return torch.where(inverted.view(-1, 1, 1, 1).bool(), g, 1.0 - g)
