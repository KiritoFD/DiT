"""MOSS-Calli 条件模块：Glyph CNN / Writer R2+I1 / Script / Null 语义。

- GlyphEncoder：g[B,1,64,64] -> 三尺度金字塔 (64@32², 128@16², 192@8²)，
  与 S4 Representation(kind=2) 的 local conv 输入通道约定一致。
- StyleInjector：I1 空间 AdaGN 的 token 网格版本。输入 h 为 [B,256,dim]
  token 序列，内部 reshape 成 [B,dim,16,16] 做与 S4 I1 相同的
  local conv -> (gamma,beta)，再 reshape 回 token。输出层零初始化 +
  gain buffer=1；Null Writer（valid=False）残差严格为零。
- ScriptCondition：Script-ID -> dim 嵌入 -> 零初始化 Linear 并入时间向量。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GlyphEncoder(nn.Module):
    """64x64 软字形 -> (64@32², 128@16², 192@8²) 金字塔 + 16² 内容特征。"""

    pyr_channels = (64, 128, 192)
    content_channels = 128                     # pyramid[1] 通道数

    def __init__(self):
        super().__init__()
        c0, c1, c2 = self.pyr_channels
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.SiLU(),      # 32²
            nn.Conv2d(32, c0, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c0, c0, 3, padding=1), nn.SiLU(),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c0, c1, 3, stride=2, padding=1), nn.SiLU(),     # 16²
            nn.Conv2d(c1, c1, 3, padding=1), nn.SiLU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.SiLU(),     # 8²
            nn.Conv2d(c2, c2, 3, padding=1), nn.SiLU(),
        )

    def forward(self, g):
        if g.ndim == 3:
            g = g[:, None]
        f0 = self.stem(g)                        # [B,64,32,32]
        f1 = self.down1(f0)                      # [B,128,16,16]
        f2 = self.down2(f1)                      # [B,192,8,8]
        return (f0, f1, f2)


class ScriptCondition(nn.Module):
    """Script-ID -> dim，经零初始化 Linear 并入共享时间向量。"""

    def __init__(self, num_scripts, dim):
        super().__init__()
        self.embed = nn.Embedding(num_scripts + 1, dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.proj.weight)         # 初始严格无影响
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, script):
        return self.proj(self.embed(script.long()))


class StyleInjector(nn.Module):
    """I1 空间调制的 token 版：h[B,256,C] <-> [B,C,16,16]。

    与 S4 Injection(kind=1) 同构：local conv(cat(h, std, style_field))
    -> (gamma, beta)，delta = gamma*h + beta，gain*valid 硬掩码。
    差异：输出 conv 零初始化（doc §5），gain buffer=1。
    """

    def __init__(self, channels, std_channels, style_channels=64):
        super().__init__()
        self.channels = channels
        self.register_buffer('gain', torch.tensor(1.0))
        self.local = nn.Sequential(
            nn.Conv2d(channels + std_channels + style_channels, 64, 1), nn.SiLU(),
            nn.Conv2d(64, channels * 2, 3, padding=1),
        )
        # 零初始化输出层：初始 delta=0，W_out 先学、上游梯度随后建立
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        self.record = False
        self.last = {}

    def forward(self, h, style_field, valid, std):
        """h: [B,256,C] token；style_field: [B,64,16,16]；std: [B,S,16,16]；
        valid: [B] bool（False=Null Writer -> delta 严格为零）。"""
        b, n, c = h.shape
        side = int(n ** 0.5)
        hm = h.transpose(1, 2).reshape(b, c, side, side)
        f = style_field.to(hm.dtype)
        if f.shape[-2:] != (side, side):
            f = F.interpolate(f.float(), size=(side, side),
                              mode='bilinear', align_corners=False).to(hm.dtype)
        gamma, beta = self.local(torch.cat((hm, std.to(hm.dtype), f), 1)).chunk(2, 1)
        delta = (gamma * hm + beta) * self.gain.to(hm.dtype)
        delta = delta * valid[:, None, None, None].to(hm.dtype)
        if self.record:
            self.last.update(
                delta_rms=float(delta.float().square().mean().sqrt()),
                spatial_variance=float(delta.float().var((-1, -2)).mean()))
        out = (hm + delta).flatten(2).transpose(1, 2)
        return out
