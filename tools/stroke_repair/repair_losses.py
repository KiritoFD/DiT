"""Confidence-masked stroke, edge and safe-background losses in FP32."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def repair_masks(ink):
    gray = (np.clip(ink, 0, 1) * 255).astype(np.uint8)
    binary = (gray > 64).astype(np.uint8)
    from skimage.morphology import skeletonize
    skeleton = skeletonize(binary > 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    radius = torch.from_numpy(distance[skeleton > 0]).float()
    thin_radius = float(radius.median()) if len(radius) else 1.0
    sk = torch.from_numpy(skeleton).float()[None, None]
    width = torch.from_numpy(distance).float()[None, None]
    thin_weight = sk * torch.exp(-width.square() / (2 * max(thin_radius, 0.75) ** 2))
    core = F.max_pool2d(sk, 3, stride=1, padding=1)
    uncertain = F.max_pool2d(core, 5, stride=1, padding=2) * (1 - F.max_pool2d(core, 3, stride=1, padding=1))
    edge = F.max_pool2d(core, 3, stride=1, padding=1) + F.max_pool2d(-core, 3, stride=1, padding=1)
    safe_bg = (1 - F.max_pool2d(core, 7, stride=1, padding=3)).clamp(0, 1)
    return thin_weight, edge, safe_bg, uncertain


def stack_masks(images):
    return tuple(torch.cat(parts).cuda() for parts in zip(*(repair_masks(x) for x in images)))


def blur(x, sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel /= kernel.sum()
    kernel = (kernel[:, None] * kernel[None, :])[None, None]
    return F.conv2d(F.pad(x.float(), (radius,) * 4, mode="reflect"), kernel)


def repair_losses(pred, target, masks, tau=0.72):
    thin, edge, safe_bg, _ = masks
    thin_loss = (thin * (tau - pred).clamp_min(0).square()).sum() / thin.sum().clamp_min(1)
    edge_loss = sum((edge * (blur(pred, s) - blur(target, s)).abs()).sum() / edge.sum().clamp_min(1)
                    for s in (0.5, 1.0, 2.0)) / 3
    extra_loss = (safe_bg * pred.square()).sum() / safe_bg.sum().clamp_min(1)
    mass = (pred.mean((1, 2, 3)) - target.mean((1, 2, 3))).square().mean()
    return thin_loss, edge_loss, extra_loss + 0.1 * mass
