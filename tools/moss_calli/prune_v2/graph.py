"""Frozen image-only backbone with slice-equivalent structured gates."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from src.moss_calli.model import _Block, _RoPE, _RMSNorm, _situ, _attention


class ImageOnly(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, heads=24, layers=42):
        super().__init__()
        self.dim, self.ffn_dim, self.heads = dim, ffn_dim, heads
        self.video_embedder = nn.Linear(128, dim)
        self.rope = _RoPE(dim // heads, 10000.)
        self.time_embedding = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, dim * 6)
        self.layers = nn.ModuleList([_Block(dim, ffn_dim, heads) for _ in range(layers)])
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, 128, bias=False)
        self.video_head_modulation = nn.Linear(dim, dim * 2)

    def forward(self, z, t, masks=None, content=None, checkpointing=False, observer=None,
                canonical=True):
        if masks is not None and canonical:
            if not torch.is_grad_enabled():
                return canonical_forward(self, z, t, masks, content)
            surrogate = self.forward(z, t, masks, content, checkpointing, observer, canonical=False)
            # Output STE keeps all structural logits in the backward surrogate;
            # its hard forward uses the same GEMM shapes as physical slicing.
            with torch.no_grad():
                exact = canonical_forward(self, z, t, masks, content)
            return exact + (surrogate - surrogate.detach())
        b = z.shape[0]
        dtype = self.video_embedder.weight.dtype
        if masks is None:
            residual = torch.ones(self.dim, device=z.device)
        else:
            residual = masks['I']
        freq = 10000 ** (-torch.arange(128, device=z.device, dtype=torch.float64) / 128)
        phase = t.double().reshape(-1, 1) * 1000 * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).to(dtype)
        time = self.time_embedding[0](emb) * residual
        time = self.time_embedding[2](F.silu(time).to(dtype))
        time = (time if dtype == torch.float64 else time.float()) * residual
        mod = self.shared_block_modulation(time.to(dtype)).reshape(b, 6, -1) * residual
        head = self.video_head_modulation(time.to(dtype)).reshape(b, 2, -1) * residual
        x = self.video_embedder(z.flatten(2).transpose(1, 2).to(dtype))
        if content is not None:
            x = x + content.to(dtype)
        x = x * residual
        if observer is not None:
            for name, value in [('image_input', x), ('time', time), ('modulation', mod), ('head_modulation', head)]:
                observer.top(name, value)
        rope = self.rope(z.shape[2], z.shape[3], 0, z.device).to(dtype)
        for i, block in enumerate(self.layers):
            if masks is None:
                hg = torch.ones(self.heads, device=z.device)
                fg = torch.ones(self.ffn_dim, device=z.device)
                lg = torch.ones((), device=z.device)
            else:
                hg, fg, lg = masks['H'][i], masks['J'][i], masks['L'][i]
            # Binary excluded layers are exact identity in evaluation.
            if not torch.is_grad_enabled() and lg.item() == 0:
                continue
            def run(value, module, heads_gate, ffn_gate, layer_gate):
                shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(1)
                y = (masked_norm(value, module.norm1, residual) * (1 + scale_a[:, None])
                     + shift_a[:, None]) * residual
                y = y.to(dtype)
                q = head_norm(module.proj['q'](y).unflatten(-1, (self.heads, -1)), module.q_norm).flatten(2)
                k = head_norm(module.proj['k'](y).unflatten(-1, (self.heads, -1)), module.k_norm).flatten(2)
                attention = _attention(q, k, module.proj['v'](y), rope, self.heads)
                attention = attention * heads_gate.repeat_interleave(self.dim // self.heads)
                a = module.proj['o'](attention.to(dtype)) * gate_a[:, None] * residual
                middle = (value + a) * residual
                y = (masked_norm(middle, module.norm2, residual) * (1 + scale_f[:, None])
                     + shift_f[:, None]) * residual
                up, gate = module.proj['ffn_up_gate'](y.to(dtype)).chunk(2, -1)
                activation = _situ(up, gate)
                f = module.proj['ffn_down']((activation * ffn_gate).to(dtype)) * gate_f[:, None] * residual
                if observer is not None:
                    observer(i, value, middle + f, attention, activation, a, f, gate_a, gate_f)
                return (value + layer_gate * (a + f)) * residual
            # Pass module explicitly: checkpoint recomputation must not bind the last loop block.
            if checkpointing and torch.is_grad_enabled():
                x = checkpoint(run, x, block, hg, fg, lg, use_reentrant=False)
            else:
                x = run(x, block, hg, fg, lg)
        x = masked_norm(x, self.final_norm_video, residual)
        x = (x * (1 + head[:, 1, None]) + head[:, 0, None]) * residual
        if observer is not None:
            observer.top('final_head_input', x)
        return self.final_linear_video(x.to(dtype)).transpose(1, 2).reshape_as(z)


def masked_norm(x, norm, mask):
    x32 = x if x.dtype == torch.float64 else x.float()
    rms = (x32.square() * mask).sum(-1, keepdim=True) / mask.sum().clamp_min(1)
    return (x32 * torch.rsqrt(rms + 1e-6)).to(x.dtype) * norm.weight


def head_norm(x, norm):
    if x.dtype == torch.float64:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * norm.weight
    return norm(x)


@torch.no_grad()
def canonical_forward(model, z, t, masks, content=None):
    """Evaluate the original W0 using selected submatrices, with no new weights.

    Matching contraction dimensions matters: full-width zero-filled BF16 GEMMs
    can amplify reduction rounding despite exact real-arithmetic equivalence.
    This path shares the dense candidate's exact contraction shapes. The full
    zero-filled graph remains a straight-through backward surrogate only.
    """
    device, dtype = z.device, model.video_embedder.weight.dtype
    ids = {k: (v > .5).nonzero().flatten() for k, v in masks.items() if k in ('L', 'I')}
    ri = ids['I']
    n, b = ri.numel(), z.shape[0]
    one = torch.ones(n, device=device, dtype=torch.float64 if dtype == torch.float64 else torch.float32)

    def linear(x, module, rows=None, cols=None):
        w, bias = module.weight, module.bias
        if cols is not None and cols.numel() != w.shape[1]:
            w = w.index_select(1, cols)
        if rows is not None and rows.numel() != w.shape[0]:
            w = w.index_select(0, rows)
            if bias is not None:
                bias = bias.index_select(0, rows)
        return F.linear(x.to(dtype), w.contiguous(), bias)

    def norm(x, module):
        xf = x if dtype == torch.float64 else x.float()
        denom = (xf.square() * one).sum(-1, keepdim=True) / one.sum()
        return (xf * torch.rsqrt(denom + 1e-6)).to(x.dtype) * module.weight[ri]

    freq = 10000 ** (-torch.arange(128, device=device, dtype=torch.float64) / 128)
    phase = t.double().reshape(-1, 1) * 1000 * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).to(dtype)
    time = linear(emb, model.time_embedding[0], ri) * one
    time = linear(F.silu(time), model.time_embedding[2], ri, ri)
    time = (time if dtype == torch.float64 else time.float()) * one
    rows6 = torch.cat([ri + k * model.dim for k in range(6)])
    rows2 = torch.cat([ri + k * model.dim for k in range(2)])
    mod = linear(time, model.shared_block_modulation, rows6, ri).reshape(b, 6, n) * one
    head = linear(time, model.video_head_modulation, rows2, ri).reshape(b, 2, n) * one
    x = linear(z.flatten(2).transpose(1, 2), model.video_embedder, ri)
    if content is not None:
        x = x + content[..., ri].to(dtype)
    x = x * one
    rope = model.rope(z.shape[2], z.shape[3], 0, device).to(dtype)
    for i in ids['L'].tolist():
        block = model.layers[i]
        hi = (masks['H'][i] > .5).nonzero().flatten()
        ji = (masks['J'][i] > .5).nonzero().flatten()
        ar = (hi[:, None] * 128 + torch.arange(128, device=device)).flatten()
        sa, ca, ga, sf, cf, gf = mod.unbind(1)
        y = (norm(x, block.norm1) * (1 + ca[:, None]) + sa[:, None]) * one
        q = head_norm(linear(y, block.proj['q'], ar, ri).unflatten(-1, (hi.numel(), 128)), block.q_norm).flatten(2)
        k = head_norm(linear(y, block.proj['k'], ar, ri).unflatten(-1, (hi.numel(), 128)), block.k_norm).flatten(2)
        v = linear(y, block.proj['v'], ar, ri)
        attention = _attention(q, k, v, rope, hi.numel())
        # Dense graph applies FP32 unit gates before the output projection.
        attention = attention * torch.ones(ar.numel(), device=device, dtype=one.dtype)
        a = linear(attention, block.proj['o'], ri, ar) * ga[:, None] * one
        middle = (x + a) * one
        y = (norm(middle, block.norm2) * (1 + cf[:, None]) + sf[:, None]) * one
        jr = torch.cat((ji, ji + model.ffn_dim))
        up, gate = linear(y, block.proj['ffn_up_gate'], jr, ri).chunk(2, -1)
        activation = _situ(up, gate) * torch.ones(ji.numel(), device=device, dtype=one.dtype)
        f = linear(activation, block.proj['ffn_down'], ri, ji) * gf[:, None] * one
        x = (x + (a + f)) * one
    x = norm(x, model.final_norm_video)
    x = (x * (1 + head[:, 1, None]) + head[:, 0, None]) * one
    return linear(x, model.final_linear_video, cols=ri).transpose(1, 2).reshape_as(z)


class Gates(nn.Module):
    def __init__(self, scores):
        super().__init__()
        self.logits = nn.ParameterDict({k: nn.Parameter(v.float().clone()) for k, v in scores.items()})

    def forward(self, progress=1., train_masks=True):
        targets = {'L': 30, 'I': 896, 'H': 7, 'J': 2432}
        result = {}
        for k, logits in self.logits.items():
            count = round(logits.shape[-1] + progress * (targets[k] - logits.shape[-1]))
            if k == 'L':
                # Six local seven-layer groups, each finally retaining five blocks.
                v = logits.reshape(6, 7)
                keep = round(7 + progress * (5 - 7))
            else:
                v, keep = logits, count
            idx = v.topk(keep, dim=-1, sorted=False).indices
            hard = torch.zeros_like(v).scatter_(-1, idx, 1)
            soft = v.sigmoid()
            mask = hard + (soft - soft.detach()) if train_masks else hard
            result[k] = mask.reshape_as(logits)
        return result

    def indices(self):
        m = self(1., False)
        return {k: (v.nonzero().flatten().tolist() if k in ('L', 'I') else
                    [r.nonzero().flatten().tolist() for r in v]) for k, v in m.items()}


class GlyphBridge(nn.Module):
    def __init__(self, dim=3072):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(32, 128, 3, 2, 1), nn.SiLU())
        self.proj = nn.Linear(128, dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, glyph):
        return self.proj(self.cnn(glyph).flatten(2).transpose(1, 2))
