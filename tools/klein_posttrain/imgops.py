# -*- coding: utf-8 -*-
"""imgops.py — Klein 后训练工具共用的图像算子（SSIM / 墨迹 / Sobel / 高斯模糊）。

约定: 图像张量一律 (N,3,H,W) float、[-1,1]（与训练/VAE 解码一致）；
灰度/墨迹图 (N,1,H,W) float、[0,1]。CPU 侧（manifest 筛选）另有 numpy 变体。
"""
import numpy as np
import torch
from torch.nn import functional as F

_LUMA_W = (0.299, 0.587, 0.114)


def luma01(x):
    """[-1,1] RGB -> [0,1] luminance (N,1,H,W)。"""
    w = x.new_tensor(list(_LUMA_W)).view(1, 3, 1, 1)
    return ((x * .5 + .5) * w).sum(1, keepdim=True)


def grad_mag(g):
    """Sobel 梯度幅值。g: (N,1,H,W) [0,1] 灰度。"""
    kx = g.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3) / 8.
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(F.pad(g, (1, 1, 1, 1), mode='replicate'), kx)
    gy = F.conv2d(F.pad(g, (1, 1, 1, 1), mode='replicate'), ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def _gauss_kernel(sigma, device, dtype):
    ksize = int(2 * round(3 * sigma) + 1)
    x = torch.arange(ksize, device=device, dtype=torch.float64) - (ksize - 1) / 2
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return (k / k.sum()).to(dtype)


def gauss_blur(img, sigma):
    """可分离高斯模糊; sigma<=0 恒等。img: (N,C,H,W)。"""
    if sigma <= 1e-3:
        return img
    k = _gauss_kernel(sigma, img.device, img.dtype)
    c = img.shape[1]
    pad = k.numel() // 2
    img = F.conv2d(F.pad(img, (pad, pad, 0, 0), mode='replicate'),
                   k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    img = F.conv2d(F.pad(img, (0, 0, pad, pad), mode='replicate'),
                   k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return img


_SSIM_WIN = 11
_SSIM_SIGMA = 1.5


def _ssim_window(device, dtype):
    coords = torch.arange(_SSIM_WIN, device=device, dtype=torch.float64) - (_SSIM_WIN - 1) / 2
    g = torch.exp(-coords * coords / (2 * _SSIM_SIGMA * _SSIM_SIGMA))
    k = torch.outer(g, g)
    return (k / k.sum()).to(dtype).view(1, 1, _SSIM_WIN, _SSIM_WIN)


def ssim_pair(a, b, data_range=1.0):
    """逐样本 SSIM（高斯窗 11x11 sigma1.5, 标准 c1/c2）。a,b: (N,1,H,W) [0,1]。返回 (N,)。"""
    k = _ssim_window(a.device, a.dtype)
    pad = _SSIM_WIN // 2
    mu_a = F.conv2d(a, k, padding=pad)
    mu_b = F.conv2d(b, k, padding=pad)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    s_a = F.conv2d(a * a, k, padding=pad) - mu_a2
    s_b = F.conv2d(b * b, k, padding=pad) - mu_b2
    s_ab = F.conv2d(a * b, k, padding=pad) - mu_ab
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    m = ((2 * mu_ab + c1) * (2 * s_ab + c2)) / ((mu_a2 + mu_b2 + c1) * (s_a + s_b + c2))
    return m.mean(dim=(1, 2, 3))


def ink_iou_t(luma_a, luma_b, thresh=0.5):
    """二值墨迹 IoU（亮背景暗墨迹）。输入 luma (N,1,H,W) [0,1]。返回 (N,)。"""
    ma = (luma_a < thresh).float()
    mb = (luma_b < thresh).float()
    inter = (ma * mb).sum(dim=(1, 2, 3))
    union = ma.sum(dim=(1, 2, 3)) + mb.sum(dim=(1, 2, 3)) - inter
    return inter / (union + 1e-6)


def luma_np(img_u8):
    """uint8 RGB HWC -> float32 [0,1] 灰度 HW。"""
    a = img_u8.astype(np.float32) / 255.
    return a[..., 0] * _LUMA_W[0] + a[..., 1] * _LUMA_W[1] + a[..., 2] * _LUMA_W[2]


def ink_iou_np(gt_u8, k_u8, thresh=127.5):
    """CPU 二值墨迹 IoU + 双方墨量（uint8 RGB；luma 以 0-255 尺度与 thresh 比较）。"""
    mg = luma_np(gt_u8) * 255. < thresh
    mk = luma_np(k_u8) * 255. < thresh
    inter = float((mg & mk).sum())
    union = float((mg | mk).sum())
    return (inter / union if union else 1.0), float(mg.mean()), float(mk.mean())
