"""NoTextMOSS：删除文本分支的 MOSS 图像主干 + S4 书法条件。

_RMSNorm / _situ / _rotate / _attention / _Block / _RoPE / 时间嵌入路径逐行
移植自官方 pipeline_moss_image.py（OpenMOSS-Team/MOSS-Image-Base,
revision 见 pretrained_models/moss_image_base_minimal/asset_source.json）。
与原版的差异仅有：
  * 无 text_embedder / encoder_hidden_states / 每样本文本循环；
    图像 token 固定 16x16=256，整 batch 一次向量化前向；
  * video_embedder 输出加 glyph 内容投影 P_g（零初始化）；
  * 在 style_sites 指定的 block 后插入 S4 空间风格注入；
  * Script-ID 经零初始化适配层并入时间向量；Writer-ID 只走 S4 路径。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.unet.style.representations import Representation
from .conditions import GlyphEncoder, ScriptCondition, StyleInjector


# ---------------------------------------------------------------- primitives
# 以下五个定义与官方 pipeline_moss_image.py 保持逐行一致，不要"顺手优化"。
class _RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def _situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _rotate(x, rope):
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _attention(q, k, v, rope, heads):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = _rotate(q.reshape(shape), rope).transpose(1, 2)
    k = _rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v).transpose(1, 2).flatten(2)


class _Block(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            name: nn.Linear(dim, dim, bias=False) for name in ('q', 'k', 'v', 'o')
        })
        self.proj['ffn_up_gate'] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj['ffn_down'] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x, rope, modulation):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        dtype = self.proj['q'].weight.dtype
        y = y.to(dtype)
        q = self.q_norm(self.proj['q'](y).unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(self.proj['k'](y).unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj['o'](_attention(q, k, self.proj['v'](y), rope, self.heads)) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj['ffn_up_gate'](y.to(dtype)).chunk(2, -1)
        return x + self.proj['ffn_down'](_situ(hidden, gate)) * gate_f[:, None]


class _RoPE(nn.Module):
    def __init__(self, head_dim, base):
        super().__init__()
        self.num_bands = head_dim // 8
        self.base = base
        self.register_buffer('bands', self._default_bands(torch.device('cpu')))

    def _default_bands(self, device):
        exponent = torch.arange(self.num_bands, device='cpu', dtype=torch.float32) / self.num_bands
        return (1 / (self.base ** exponent)).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # .float() cannot recover frequencies already rounded by .to(bf16).
        self.bands = self._default_bands(self.bands.device)
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # Frequencies are derived constants; retain the key for checkpoint compatibility.
        self.bands = self._default_bands(self.bands.device)

    def forward(self, height, width, text_length, device):
        if self.bands.dtype != torch.float32:
            self.bands = self._default_bands(device)
        h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
        image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1).flatten(0, 1).float()
        image[:, 2] -= (height - 1) / 2
        image[:, 3] -= (width - 1) / 2
        text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
        text[:, 1] = torch.arange(text_length, device=device)
        phase = torch.cat((image, text), 0).unsqueeze(-1) * self.bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


# ------------------------------------------------------------------- model
class NoTextMOSS(nn.Module):
    """MOSS 图像主干（无文本）+ Glyph 内容 + S4 风格条件 + Script 条件。

    forward(z_t, t, g, writer, script)：
      z_t    [B,128,16,16]  BN 归一化后的 packed FLUX.2 latent（FM 目标空间）
      t      [B] 或 scalar  物理时间 t∈[0,1]，内部乘 1000 送入时间嵌入
      g      [B,1,64,64]    软标准字形（内容条件，始终存在）
      writer [B] long       Writer-ID；num_writers 行 = Null Writer
      script [B] long       Script-ID；num_scripts 行 = Null/丢弃行
    输出 v [B,128,16,16] 速度场（v* = eps - z0）。
    """

    latent_channels = 128
    img_hw = 16
    img_tokens = img_hw * img_hw          # 256

    def __init__(self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42,
                 freq_dim=256, rope_base=10000.0,
                 num_writers=11, num_scripts=13,
                 style_sites=(15, 27, 39),
                 drop_all=0.05, drop_writer=0.08, drop_script=0.08):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError('Require dim divisible by heads, head_dim divisible by 8, and even freq_dim.')
        self.dim, self.ffn_dim, self.num_heads = dim, ffn_dim, num_heads
        self.num_layers = num_layers
        self.num_writers, self.num_scripts = num_writers, num_scripts
        self.drop_all, self.drop_writer, self.drop_script = drop_all, drop_writer, drop_script
        self.style_sites = tuple(sorted(style_sites))
        self.gradient_checkpointing = False
        if any(not 0 <= s < num_layers for s in self.style_sites):
            raise ValueError('style_sites out of range')

        # ---- 原始 MOSS 图像主干（state_dict key 与官方一致）----
        self.video_embedder = nn.Linear(self.latent_channels, dim)
        self.rope = _RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, self.latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

        # ---- 新条件模块（FRESH，不继承 MOSS 权重）----
        self.glyph = GlyphEncoder()
        # 内容投影：16x16 glyph 特征 -> token，零初始化（P_g）
        self.glyph_content = nn.Linear(self.glyph.content_channels, dim, bias=False)
        nn.init.zeros_(self.glyph_content.weight)
        # 单一 R2 表征（Writer 表跨 site 共享）+ 每 site 一个 I1 空间注入器
        self.style_rep = Representation(2, num_writers)
        self.style_inj = nn.ModuleList([
            StyleInjector(dim, self.glyph.pyr_channels[1]) for _ in self.style_sites])
        # Script 条件：零初始化适配层并入时间向量
        self.script = ScriptCondition(num_scripts, dim)

    # ------------------------------------------------------------ helpers
    def _time_vec(self, t, batch, dtype, device):
        times = torch.as_tensor(t, device=device, dtype=torch.float32).reshape(-1)
        times = times.expand(batch) * 1000.0  # 物理 t∈[0,1] -> MOSS timestep [0,1000]
        half = self.time_embedding[0].in_features // 2
        freq = 10000 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
        return self.time_embedding(embedding.to(dtype)).float()

    def forward(self, z_t, t, g, writer, script, condition_dropped=False):
        if z_t.ndim != 4 or z_t.shape[1] != self.latent_channels:
            raise ValueError('z_t must be [B,128,16,16]')
        b = z_t.shape[0]
        if z_t.shape[-2] != self.img_hw or z_t.shape[-1] != self.img_hw:
            raise ValueError(f'expected 16x16 tokens, got {tuple(z_t.shape[-2:])}')

        dtype = self.video_embedder.weight.dtype
        time = self._time_vec(t, b, dtype, z_t.device)

        # 训练期条件 Dropout（S4 语义；eval 不触发）
        if self.training and not condition_dropped:
            dev = z_t.device
            all_drop = torch.rand(b, device=dev) < self.drop_all
            wd = all_drop | (torch.rand(b, device=dev) < self.drop_writer)
            sd = all_drop | (torch.rand(b, device=dev) < self.drop_script)
            writer = torch.where(wd, torch.full_like(writer, self.num_writers), writer)
            script = torch.where(sd, torch.full_like(script, self.num_scripts), script)

        # Script -> 时间向量（零初始化，初始无影响）
        time = time + self.script(script).to(time.dtype)

        mod = self.shared_block_modulation(time.to(self.shared_block_modulation.weight.dtype)).view(b, 6, -1)
        head = self.video_head_modulation(time.to(self.video_head_modulation.weight.dtype)).view(b, 2, -1)

        # 视频 token + glyph 内容
        video = self.video_embedder(z_t.flatten(2).transpose(1, 2).to(dtype).contiguous())
        pyramid = self.glyph(g.to(dtype))         # [(64,32²),(128,16²),(192,8²)]
        content = self.glyph_content(
            pyramid[1].flatten(2).transpose(1, 2).to(dtype))
        x = video + content

        rope = self.rope(self.img_hw, self.img_hw, 0, z_t.device).to(video.dtype)

        # 单一风格状态；三个 site 的 fields 都重采样到 16x16 token 网格
        state = self.style_rep(writer, pyramid, g)
        fields16 = tuple(F.interpolate(f.float(), size=(self.img_hw, self.img_hw),
                                       mode='bilinear', align_corners=False)
                         for f in state.fields)
        std16 = pyramid[1]                          # [B,128,16,16]
        site_of_layer = {s: i for i, s in enumerate(self.style_sites)}

        for i, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, rope, mod, use_reentrant=False)
            else:
                x = layer(x, rope, mod)
            if i in site_of_layer:
                j = site_of_layer[i]
                x = self.style_inj[j](x, fields16[j], state.valid, std16)

        x = self.final_norm_video(x.to(self.final_norm_video.weight.dtype))
        x = x * (1 + head[:, 1, None]) + head[:, 0, None]
        x = self.final_linear_video(x.to(self.final_linear_video.weight.dtype))
        return x.transpose(1, 2).reshape(b, self.latent_channels, self.img_hw, self.img_hw)
