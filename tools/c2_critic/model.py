"""C2 three-branch critic.

The model consumes the Sprint 1 batch contract:

``geom`` and ``std_geom`` are ``[B, 5, 128, 128]`` fields ordered as
``[I, S, U_tilde, V_tilde, D]``; ``image`` is ``[B, 1, 256, 256]``.

The geometry branch has a strict difference bottleneck.  Its head receives
only ``[f_target - f_std, f_target * f_std]``.  The target and standard
features cannot reach the head through a skip connection.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(max(1, min(8, cout // 4)), cout),
        nn.SiLU(),
    )


class _FieldEncoder(nn.Module):
    def __init__(self, channels: tuple[int, ...], out_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        cin = 3
        for i, cout in enumerate(channels):
            layers.append(_block(cin, cout, 2 if i else 1))
            cin = cout
        self.body = nn.Sequential(*layers)
        self.projection = nn.Linear(channels[-1] * 2, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        pooled = torch.cat((h.float().mean((2, 3)), h.float().amax((2, 3))), dim=1)
        return F.silu(self.projection(pooled))


class GeometryBranch(nn.Module):
    """結体 branch with the required target-versus-STD difference bottleneck."""

    def __init__(self, num_slots: int, num_attrs: int, dim: int = 128):
        super().__init__()
        self.encoder = _FieldEncoder((32, 64, 96), dim)
        self.fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.SiLU())
        self.slot_head = nn.Linear(dim, num_slots)
        self.attr_head = nn.Linear(dim, num_attrs)

    def forward(self, target_s: torch.Tensor, std_s: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h, w = target_s.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=target_s.device, dtype=target_s.dtype),
            torch.linspace(-1, 1, w, device=target_s.device, dtype=target_s.dtype),
            indexing="ij",
        )
        coords = torch.stack((xx, yy)).expand(b, -1, -1, -1)
        target = torch.cat((target_s, coords), dim=1)
        standard = torch.cat((std_s, coords), dim=1)
        f_target = self.encoder(target)
        f_std = self.encoder(standard)
        strict = torch.cat((f_target - f_std, f_target * f_std), dim=1)
        embedding = F.normalize(self.fuse(strict), dim=-1)
        return {
            "embedding": embedding,
            "slot_logits": self.slot_head(embedding),
            "attr": self.attr_head(embedding),
        }


class DirectionBranch(nn.Module):
    """筆勢 branch over soft skeleton and vector direction fields."""

    def __init__(self, num_slots: int, num_attrs: int, dim: int = 128):
        super().__init__()
        self.stage1 = _block(3, 32)
        self.stage2 = _block(32, 64, 2)
        self.stage3 = _block(64, 96, 2)
        self.projection = nn.Linear((32 + 64 + 96) * 2, dim)
        self.slot_head = nn.Linear(dim, num_slots)
        self.attr_head = nn.Linear(dim, num_attrs)

    def forward(self, fields: torch.Tensor) -> dict[str, torch.Tensor]:
        h1 = self.stage1(fields)
        h2 = self.stage2(h1)
        h3 = self.stage3(h2)
        pooled = torch.cat(
            tuple(torch.cat((h.float().mean((2, 3)), h.float().amax((2, 3))), 1)
                  for h in (h1, h2, h3)), 1)
        embedding = F.normalize(F.silu(self.projection(pooled)), dim=-1)
        return {
            "embedding": embedding,
            "slot_logits": self.slot_head(embedding),
            "attr": self.attr_head(embedding),
        }


def _patch_centers(geom: torch.Tensor) -> torch.Tensor:
    """Return four direction and four high-curvature centers in [-1, 1]."""
    ink = geom[:, 1].float().clamp_min(0)
    theta = torch.atan2(geom[:, 3].float(), geom[:, 2].float())
    # U/V encode cos(2θ)/sin(2θ), so the four principal directions span 2π.
    angles = geom.new_tensor((0.0, 1.5707963267948966, 3.141592653589793, 4.71238898038469))
    direction_score = ink[:, None] * (1 + torch.cos(theta[:, None] - angles[None, :, None, None]))
    coords = torch.linspace(-1, 1, geom.shape[-1], device=geom.device, dtype=geom.dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    coord_flat = torch.stack((xx, yy), -1).reshape(1, -1, 2)
    direction_weight = direction_score.flatten(2)
    direction_centers = (direction_weight[..., None] * coord_flat[:, None]).sum(2)
    direction_centers = direction_centers / direction_weight.sum(2, keepdim=True).clamp_min(1e-6)

    lap = F.avg_pool2d(ink[:, None], 3, stride=1, padding=1) - ink[:, None]
    curvature = (lap.abs() * ink[:, None]).flatten(1)
    indices = curvature.topk(4, dim=1, largest=True, sorted=False).indices
    high_centers = coord_flat.expand(geom.shape[0], -1, -1).gather(
        1, indices[..., None].expand(-1, -1, 2))
    return torch.cat((direction_centers, high_centers), dim=1)


def extract_brush_patches(
    image: torch.Tensor, geom: torch.Tensor, patch_size: int = 48
) -> torch.Tensor:
    """Differentiably crop eight local brush/geometry patches.

    Four centers are weighted orientation buckets and four are high-curvature
    locations.  The brush encoder pools each patch without absolute position.
    """
    centers = _patch_centers(geom)
    axis = torch.linspace(-patch_size / 2, patch_size / 2, patch_size,
                          device=image.device, dtype=image.dtype) * (2 / (image.shape[-1] - 1))
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((xx, yy), -1)
    grid = centers[:, :, None, None] + offsets[None, None]
    b, n, ph, pw, _ = grid.shape
    image_patches = F.grid_sample(
        image[:, None].expand(-1, n, -1, -1, -1).reshape(b * n, 1, image.shape[-2], image.shape[-1]),
        grid.reshape(b * n, ph, pw, 2), mode="bilinear", padding_mode="zeros", align_corners=True)
    local = geom[:, 1:5].unsqueeze(1).expand(-1, n, -1, -1, -1).reshape(
        b * n, 4, geom.shape[-2], geom.shape[-1])
    local_patches = F.grid_sample(local, grid.reshape(b * n, ph, pw, 2),
                                  mode="bilinear", padding_mode="zeros", align_corners=True)
    return torch.cat((image_patches, local_patches), dim=1).reshape(b, n, 5, ph, pw)


class BrushBranch(nn.Module):
    """筆法 branch with eight unordered local patch descriptors."""

    def __init__(self, num_slots: int, num_attrs: int, dim: int = 128, patch_size: int = 48):
        super().__init__()
        self.patch_size = patch_size
        self.body = nn.Sequential(_block(5, 32, 2), _block(32, 64, 2), _block(64, 96, 2))
        self.projection = nn.Linear(96 * 2, dim)
        self.slot_head = nn.Linear(dim, num_slots)
        self.attr_head = nn.Linear(dim, num_attrs)

    def forward(self, image: torch.Tensor, geom: torch.Tensor) -> dict[str, torch.Tensor]:
        patches = extract_brush_patches(image, geom, self.patch_size)
        b, n, c, h, w = patches.shape
        features = self.body(patches.reshape(b * n, c, h, w))
        pooled = torch.cat((features.float().mean((2, 3)), features.float().std((2, 3), unbiased=False)), dim=1)
        pooled = pooled.reshape(b, n, -1).mean(1)
        embedding = F.normalize(F.silu(self.projection(pooled)), dim=-1)
        return {
            "embedding": embedding,
            "slot_logits": self.slot_head(embedding),
            "attr": self.attr_head(embedding),
        }


class C2Critic(nn.Module):
    """Three physically separated writer/style branches."""

    def __init__(self, num_slots: int, num_scripts: int, num_attrs: int = 24, dim: int = 128):
        super().__init__()
        if num_slots < 2 or num_scripts < 1 or num_attrs < 1:
            raise ValueError("C2 dimensions must be positive and provide at least two slots")
        self.num_slots = num_slots
        self.num_scripts = num_scripts
        self.num_attrs = num_attrs
        self.register_buffer("attr_mean", torch.zeros(num_attrs))
        self.register_buffer("attr_scale", torch.ones(num_attrs))
        self.geometry = GeometryBranch(num_slots, num_attrs, dim)
        self.direction = DirectionBranch(num_slots, num_attrs, dim)
        self.brush = BrushBranch(num_slots, num_attrs, dim)

    def set_attr_stats(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        if mean.shape != (self.num_attrs,) or scale.shape != (self.num_attrs,):
            raise ValueError("attribute statistics must match num_attrs")
        self.attr_mean.copy_(mean)
        self.attr_scale.copy_(scale.clamp_min(1e-4))

    def forward(self, geom: torch.Tensor, std_geom: torch.Tensor, image: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        if geom.ndim != 4 or geom.shape[1:] != (5, 128, 128):
            raise ValueError(f"geom must be [B,5,128,128], got {tuple(geom.shape)}")
        if std_geom.shape != geom.shape:
            raise ValueError("std_geom must have the same shape as geom")
        if image.ndim != 4 or image.shape[1:] != (1, 256, 256):
            raise ValueError(f"image must be [B,1,256,256], got {tuple(image.shape)}")
        if geom.device != std_geom.device or geom.device != image.device:
            raise ValueError("C2 inputs must share a device")
        target = geom.float()
        standard = std_geom.float()
        return {
            "G": self.geometry(target[:, 1:2], standard[:, 1:2]),
            "T": self.direction(target[:, 1:4]),
            "B": self.brush(image.float(), target),
        }
