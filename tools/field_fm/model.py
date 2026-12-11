from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequency = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        phase = t.float()[:, None] * frequency[None]
        return self.net(torch.cat((phase.sin(), phase.cos()), dim=1))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels * 2)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        scale, shift = self.time(F.silu(t)).chunk(2, dim=1)
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(h))


class FieldUNet(nn.Module):
    def __init__(self, channels: int, base: int = 64):
        super().__init__()
        assert channels in (1, 5)
        assert base % 32 == 0
        time_dim = 128
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 6
        self.time = TimeEmbedding(time_dim)
        self.input = nn.Conv2d(channels, c1, 3, padding=1)
        self.enc1 = ResidualBlock(c1, c1, time_dim)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = ResidualBlock(c2, c2, time_dim)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.enc3 = ResidualBlock(c3, c3, time_dim)
        self.down3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)
        self.mid = ResidualBlock(c4, c4, time_dim)
        self.up3 = nn.Conv2d(c4 + c3, c3, 3, padding=1)
        self.dec3 = ResidualBlock(c3, c3, time_dim)
        self.up2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.dec2 = ResidualBlock(c2, c2, time_dim)
        self.up1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.dec1 = ResidualBlock(c1, c1, time_dim)
        self.output = nn.Conv2d(c1, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.time(t)
        e1 = self.enc1(self.input(x), te)
        e2 = self.enc2(self.down1(e1), te)
        e3 = self.enc3(self.down2(e2), te)
        h = self.mid(self.down3(e3), te)
        h = self.dec3(self.up3(torch.cat((F.interpolate(h, size=e3.shape[-2:], mode="nearest"), e3), 1)), te)
        h = self.dec2(self.up2(torch.cat((F.interpolate(h, size=e2.shape[-2:], mode="nearest"), e2), 1)), te)
        h = self.dec1(self.up1(torch.cat((F.interpolate(h, size=e1.shape[-2:], mode="nearest"), e1), 1)), te)
        return self.output(F.silu(h))
