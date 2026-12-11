"""Static-guide, first-order losses for Huizong Kai and cursive post-training."""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.morphology import skeletonize


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    kernel2d = torch.outer(kernel, kernel).view(1, 1, 2 * radius + 1, 2 * radius + 1)
    return F.conv2d(F.pad(x, (radius, radius, radius, radius), mode="replicate"), kernel2d)


def _gradient(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = 0.5 * (x[:, :, :, 2:] - x[:, :, :, :-2])
    gy = 0.5 * (x[:, :, 2:, :] - x[:, :, :-2, :])
    return F.pad(gx, (1, 1, 0, 0), mode="replicate"), F.pad(gy, (0, 0, 1, 1), mode="replicate")


def ink_to_tensor(image: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    ink = 1.0 - image.astype(np.float32) / 255.0
    return torch.from_numpy(ink).unsqueeze(0).unsqueeze(0).to(device)


def tensor_to_ink(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().squeeze().numpy()


@dataclass
class StaticGuide:
    ridge: torch.Tensor
    tangent_x: torch.Tensor
    tangent_y: torch.Tensor
    tip: torch.Tensor
    envelope: torch.Tensor
    reference: torch.Tensor


def build_static_guide(reference: torch.Tensor, tip_percentile: float = 90.0) -> StaticGuide:
    """Build all non-differentiable guides from a clean reference ink image."""
    if reference.ndim == 3:
        reference = reference.unsqueeze(1)
    reference = reference.float()
    with torch.no_grad():
        smooth = _gaussian_blur(reference, 1.0)
        gx, gy = _gradient(smooth)
        j_xx = _gaussian_blur(gx * gx, 3.0)
        j_xy = _gaussian_blur(gx * gy, 3.0)
        j_yy = _gaussian_blur(gy * gy, 3.0)
        theta = 0.5 * torch.atan2(2.0 * j_xy, j_xx - j_yy + 1e-6)
        tangent_x, tangent_y = -torch.sin(theta), torch.cos(theta)

        binary = (reference > 0.25).float()
        skeleton = torch.from_numpy(skeletonize(binary[0, 0].cpu().numpy() > 0.5)).float().to(reference.device)
        distance = cv2.distanceTransform((binary[0, 0].cpu().numpy() > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        thin = torch.from_numpy((distance > 0) & (distance <= 3.0)).float().to(reference.device)
        ridge = thin

        high = torch.abs(_gaussian_blur(reference, 0.7) - _gaussian_blur(reference, 2.0))
        threshold = torch.quantile(high.flatten(1), tip_percentile / 100.0, dim=1).view(-1, 1, 1, 1)
        tip = (high >= threshold).float() * (high / (high.amax(dim=(2, 3), keepdim=True) + 1e-6))
        tip = 1.0 + 3.0 * tip.clamp(0.0, 1.0)

        envelope = F.max_pool2d(binary, kernel_size=21, stride=1, padding=10)
    return StaticGuide(ridge, tangent_x, tangent_y, tip, envelope, reference)


def build_batched_static_guide(
    reference: torch.Tensor, ridge: torch.Tensor, tip_percentile: float = 90.0
) -> StaticGuide:
    """Vectorized GPU version of build_static_guide taking precomputed ridge masks [B, 1, H, W]."""
    if reference.ndim == 3:
        reference = reference.unsqueeze(1)
    if ridge.ndim == 3:
        ridge = ridge.unsqueeze(1)
    reference = reference.float()
    ridge = ridge.float()
    with torch.no_grad():
        smooth = _gaussian_blur(reference, 1.0)
        gx, gy = _gradient(smooth)
        j_xx = _gaussian_blur(gx * gx, 3.0)
        j_xy = _gaussian_blur(gx * gy, 3.0)
        j_yy = _gaussian_blur(gy * gy, 3.0)
        theta = 0.5 * torch.atan2(2.0 * j_xy, j_xx - j_yy + 1e-6)
        tangent_x, tangent_y = -torch.sin(theta), torch.cos(theta)

        binary = (reference > 0.25).float()
        high = torch.abs(_gaussian_blur(reference, 0.7) - _gaussian_blur(reference, 2.0))
        threshold = torch.quantile(high.flatten(1), tip_percentile / 100.0, dim=1).view(-1, 1, 1, 1)
        tip = (high >= threshold).float() * (high / (high.amax(dim=(2, 3), keepdim=True) + 1e-6))
        tip = 1.0 + 3.0 * tip.clamp(0.0, 1.0)
        envelope = F.max_pool2d(binary, kernel_size=21, stride=1, padding=10)
    return StaticGuide(ridge, tangent_x, tangent_y, tip, envelope, reference)


def slender_continuity_loss(pred: torch.Tensor, guide: StaticGuide) -> torch.Tensor:
    gx, gy = _gradient(pred)
    tangent_derivative = gx * guide.tangent_x + gy * guide.tangent_y
    return (guide.ridge * tangent_derivative.square()).sum() / (guide.ridge.sum() + 1e-6)


def slender_tip_loss(pred: torch.Tensor, guide: StaticGuide) -> torch.Tensor:
    gx, gy = _gradient(pred)
    ref_gx, ref_gy = _gradient(guide.reference)
    return (guide.tip * (torch.abs(gx - ref_gx) + torch.abs(gy - ref_gy))).mean()


def slender_struct_loss(pred: torch.Tensor, guide: StaticGuide) -> torch.Tensor:
    return slender_continuity_loss(pred, guide) + 0.05 * slender_tip_loss(pred, guide)


def _soft_erosion(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    return -F.max_pool2d(-x, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)


def slender_width_metric(pred: torch.Tensor) -> torch.Tensor:
    return sum(
        _soft_erosion(pred, kernel_size).mean() / (pred.mean() + 1e-6)
        for kernel_size in (3, 5, 7)
    ) / 3.0


def slender_width_loss(pred: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    residual = pred.new_zeros(())
    for kernel_size in (5, 7):
        pred_ratio = _soft_erosion(pred, kernel_size).mean() / (pred.mean() + 1e-6)
        ref_ratio = _soft_erosion(reference, kernel_size).mean() / (reference.mean() + 1e-6)
        residual = residual + (pred_ratio - ref_ratio).square()
    return residual + (pred.mean() - reference.mean()).square()


def huizong_kai_losses(pred: torch.Tensor, guide: StaticGuide) -> tuple[torch.Tensor, torch.Tensor]:
    return slender_struct_loss(pred, guide), slender_width_loss(pred, guide.reference)


_RADON_CACHE: dict[tuple, torch.Tensor] = {}
_GABOR_CACHE: dict[tuple, torch.Tensor] = {}


def _radon_kernel(
    device: torch.device, dtype: torch.dtype, height: int, width: int, num_angles: int, num_bins: int
) -> torch.Tensor:
    key = (str(device), str(dtype), height, width, num_angles, num_bins)
    cached = _RADON_CACHE.get(key)
    if cached is not None:
        return cached
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([xx.reshape(-1), yy.reshape(-1)])
    angles = torch.linspace(0.0, math.pi * (1.0 - 1.0 / num_angles), num_angles, device=device, dtype=dtype)
    directions = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
    projections = directions @ coords
    bins = torch.linspace(-1.42, 1.42, num_bins, device=device, dtype=dtype)
    delta = float((bins[1] - bins[0]).detach().cpu())
    kernel = (1.0 - (projections.unsqueeze(1) - bins.view(1, -1, 1)).abs() / delta).clamp_min(0.0)
    kernel_flat = kernel.reshape(num_angles * num_bins, height * width)
    _RADON_CACHE[key] = kernel_flat
    return kernel_flat


def radon_cdf_swd_loss(pred: torch.Tensor, reference: torch.Tensor, num_angles: int = 32, num_bins: int = 64) -> torch.Tensor:
    batch, _, height, width = pred.shape
    kernel = _radon_kernel(pred.device, pred.dtype, height, width, num_angles, num_bins)
    pred_hist = (pred.reshape(batch, -1) @ kernel.t()).reshape(batch, num_angles, num_bins)
    ref_hist = (reference.reshape(batch, -1) @ kernel.t()).reshape(batch, num_angles, num_bins)
    pred_pmf = pred_hist / (pred_hist.sum(dim=-1, keepdim=True) + 1e-6)
    ref_pmf = ref_hist / (ref_hist.sum(dim=-1, keepdim=True) + 1e-6)
    return F.mse_loss(torch.cumsum(pred_pmf, dim=-1), torch.cumsum(ref_pmf, dim=-1))


def _gabor_bank(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), str(dtype))
    cached = _GABOR_CACHE.get(key)
    if cached is not None:
        return cached
    kernels = []
    size = 15
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    for sigma in (2.0, 4.0, 8.0):
        for angle_index in range(8):
            angle = math.pi * angle_index / 8.0
            xr = xx * math.cos(angle) + yy * math.sin(angle)
            yr = -xx * math.sin(angle) + yy * math.cos(angle)
            envelope = torch.exp(-(xr.square() / (2.0 * sigma * sigma) + yr.square() / (2.0 * 4.0 * sigma * sigma)))
            wave = torch.cos(2.0 * math.pi * xr / (2.5 * sigma))
            kernel = envelope * wave
            kernel = kernel - kernel.mean()
            kernels.append(kernel / (kernel.norm() + 1e-6))
    bank = torch.stack(kernels).unsqueeze(1)
    _GABOR_CACHE[key] = bank
    return bank


def gabor_swd_loss(pred: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    bank = _gabor_bank(pred.device, pred.dtype)
    pred_response = F.conv2d(F.pad(pred, (7, 7, 7, 7), mode="replicate"), bank)
    ref_response = F.conv2d(F.pad(reference, (7, 7, 7, 7), mode="replicate"), bank)
    pred_sorted = pred_response.flatten(2).sort(dim=-1).values
    ref_sorted = ref_response.flatten(2).sort(dim=-1).values
    return F.mse_loss(pred_sorted, ref_sorted)


def _soft_opening(x: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    return F.max_pool2d(_soft_erosion(x, kernel_size), kernel_size=kernel_size, stride=1, padding=kernel_size // 2)


def cursive_flow_clean_loss(pred: torch.Tensor, guide: StaticGuide) -> tuple[torch.Tensor, torch.Tensor]:
    flow = slender_continuity_loss(pred, guide)
    top_hat = (pred - _soft_opening(pred)).clamp_min(0.0)
    outside = 1.0 - guide.envelope
    speckle = ((0.5 + 0.5 * outside) * top_hat).mean()
    return flow, speckle


def cursive_losses(pred: torch.Tensor, guide: StaticGuide) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rhythm = radon_cdf_swd_loss(pred, guide.reference) + gabor_swd_loss(pred, guide.reference)
    flow, speckle = cursive_flow_clean_loss(pred, guide)
    return rhythm, flow, speckle
