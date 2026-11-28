"""Structured channel pruning of the SD-VAE decoder -> S10-BW.

Ported from WEAVE_VAE/tools/vae_suite/decoder_prune.py with these changes:
  * no hardcoded WEAVE paths; the A0 decoder is passed in;
  * taylor_importance consumes ALL calibration samples (WEAVE defaulted to
    n_batches*bs = 16 regardless of the requested calib count);
  * calibration loss is ink-weighted Charbonnier + 0.5 * multi-scale Haar
    (VAE.md section 4.2), on single-channel targets;
  * conv_out is merged to ONE grayscale channel by the exact linear
    projection  W_gray = 0.299 W_R + 0.587 W_G + 0.114 W_B  (bias likewise),
    instead of copying RGB weights.

Architecture fact (measured, sd-vae-ft-ema): the diffusers Decoder has exactly
4 channel streams because block widths are uniform inside each up_block:

    stream A : mid_block out == up_blocks[0] in/out   (A0: 512)
    stream B : up_blocks[1] out                       (A0: 512)
    stream C : up_blocks[2] out                       (A0: 256)
    stream D : up_blocks[3] out                       (A0: 128)

`block_out_channels=[c0,c1,c2,c3]` is FORWARD order, the decoder reverses it:
    c3 -> stream A, c2 -> stream B, c1 -> stream C, c0 -> stream D.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.autoencoders.vae import Decoder

S10_WIDTHS = [64, 128, 192, 256]          # forward order c0..c3
A0_WIDTHS = [128, 256, 512, 512]
A0_SRC = {"A": 512, "B": 512, "C": 256, "D": 128}
GRAY_W = (0.299, 0.587, 0.114)


# ---------------------------------------------------------------- architecture
def make_plan(dec):
    """List of (path, kind, in_stream, out_stream). kind in {conv,norm,linear}."""
    plan = [("conv_in", "conv", None, "A")]

    for j, r in enumerate(dec.mid_block.resnets):
        plan += [(f"mid_block.resnets.{j}.norm1", "norm", "A", None),
                 (f"mid_block.resnets.{j}.conv1", "conv", "A", "A"),
                 (f"mid_block.resnets.{j}.norm2", "norm", "A", None),
                 (f"mid_block.resnets.{j}.conv2", "conv", "A", "A")]
        if getattr(r, "conv_shortcut", None) is not None:
            plan.append((f"mid_block.resnets.{j}.conv_shortcut", "conv", "A", "A"))

    if getattr(dec.mid_block, "attentions", None):
        plan += [("mid_block.attentions.0.group_norm", "norm", "A", None),
                 ("mid_block.attentions.0.to_q", "linear", "A", "A"),
                 ("mid_block.attentions.0.to_k", "linear", "A", "A"),
                 ("mid_block.attentions.0.to_v", "linear", "A", "A"),
                 ("mid_block.attentions.0.to_out.0", "linear", "A", "A")]

    streams_in = ["A", "A", "B", "C"]
    streams_out = ["A", "B", "C", "D"]
    for i, blk in enumerate(dec.up_blocks):
        si, so = streams_in[i], streams_out[i]
        for j, r in enumerate(blk.resnets):
            ji = si if j == 0 else so
            plan += [(f"up_blocks.{i}.resnets.{j}.norm1", "norm", ji, None),
                     (f"up_blocks.{i}.resnets.{j}.conv1", "conv", ji, so),
                     (f"up_blocks.{i}.resnets.{j}.norm2", "norm", so, None),
                     (f"up_blocks.{i}.resnets.{j}.conv2", "conv", so, so)]
            if getattr(r, "conv_shortcut", None) is not None:
                plan.append((f"up_blocks.{i}.resnets.{j}.conv_shortcut", "conv", ji, so))
        if getattr(blk, "upsamplers", None):
            plan.append((f"up_blocks.{i}.upsamplers.0.conv", "conv", so, so))

    plan += [("conv_norm_out", "norm", "D", None),
             ("conv_out", "conv", "D", None)]
    return plan


def get_module(root, path):
    m = root
    for part in path.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


class StudentDecoder(nn.Module):
    """post_quant_conv + decoder, matching AutoencoderKL.decode()'s contract.

    The decoder output is ONE grayscale channel; decode_bw() replicates it to
    3 channels for downstream compatibility.
    """

    def __init__(self, post_quant_conv, decoder):
        super().__init__()
        self.post_quant_conv = post_quant_conv
        self.decoder = decoder

    def forward(self, z):
        return self.decoder(self.post_quant_conv(z))

    def decode_bw(self, z):
        y = self.forward(z)
        return y.repeat_interleave(3, dim=1)


def build_decoder(widths, layers_per_block=2, norm_groups=32, out_channels=1):
    return Decoder(in_channels=4, out_channels=out_channels,
                   up_block_types=["UpDecoderBlock2D"] * 4,
                   block_out_channels=widths, layers_per_block=layers_per_block,
                   norm_num_groups=norm_groups, act_fn="silu",
                   mid_block_add_attention=True)


# ------------------------------------------------------------------- Haar
def haar_bands(x, levels=3):
    """Multi-scale Haar high-pass bands, same construction as WEAVE."""
    outs = []
    for _ in range(levels):
        a = x[:, :, 0::2, 0::2]; b = x[:, :, 1::2, 0::2]
        c = x[:, :, 0::2, 1::2]; d = x[:, :, 1::2, 1::2]
        ll = (a + b + c + d) * 0.5
        lh = (a - b + c - d) * 0.5
        hl = (a + b - c - d) * 0.5
        hh = (a - b - c + d) * 0.5
        outs.append((lh, hl, hh))
        x = ll
    return outs


def ink_weight_map(x, inverted, ink_mean_global, sigma=1.0):
    """w = 1/2 + 1/2 * G_sigma(m) / p  (VAE.md 5.1).

    x: (B,1,H,W) in [-1,1]; g=(x+1)/2; m = 1-g normal, g inverted.
    Returns w broadcastable to x, computed in FP32.
    """
    g = (x.float() + 1.0) * 0.5
    m = torch.where(inverted.view(-1, 1, 1, 1).bool(), g, 1.0 - g)
    # separable gaussian blur sigma=1, k=7 (matches repo lowpass convention)
    k = 7
    xs = torch.arange(k, device=x.device, dtype=torch.float32) - (k - 1) / 2
    w1 = torch.exp(-(xs ** 2) / (2 * sigma ** 2))
    w1 = (w1 / w1.sum()).view(1, 1, 1, k)
    c = m.shape[1]
    m = F.conv2d(F.pad(m, (k // 2, k // 2, 0, 0), mode="reflect"),
                 w1.expand(c, 1, 1, k), groups=c)
    m = F.conv2d(F.pad(m, (0, 0, k // 2, k // 2), mode="reflect"),
                 w1.transpose(-1, -2).expand(c, 1, k, 1), groups=c)
    p = max(float(ink_mean_global), 1e-4)
    w = 0.5 + 0.5 * m / p
    return w.clamp(0.25, 8.0)


# ---------------------------------------------------------------- importance
def taylor_importance(dec, plan, calib_z, calib_x, calib_w, device,
                      bs=4, pre=None):
    """Accumulate |sum(W*dW)| per output channel, grouped by stream.

    `pre` must be the post_quant_conv module. Consumes ALL calibration samples.
    Loss = ink-weighted Charbonnier + 0.5 * multi-scale Haar L1 (VAE.md 4.2).
    z is the RAW (unscaled) latent; x is (B,1,256,256) in [-1,1]; calib_w is the
    per-sample ink weight map (B,1,256,256).
    """
    acc = {s: torch.zeros(A0_SRC[s], device=device) for s in A0_SRC}
    dec = dec.to(device).train()
    try:
        dec.enable_gradient_checkpointing()
    except Exception:
        pass
    torch.cuda.empty_cache()

    n = len(calib_z)
    for bi in range(0, n, bs):
        z = calib_z[bi:bi + bs].to(device)
        x = calib_x[bi:bi + bs].to(device)
        w = calib_w[bi:bi + bs].to(device)
        if pre is not None:
            z = pre(z)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = dec(z).float()
            diff = out - x
            l_ch = (w * torch.sqrt(diff * diff + (2 / 255) ** 2)).mean()
            l_hf = 0.0
            for s_out, s_tgt in zip(haar_bands(out), haar_bands(x)):
                for a, b in zip(s_out, s_tgt):
                    l_hf = l_hf + (a - b).abs().mean() / (b.abs().mean().detach() + 1e-6)
            loss = l_ch + 0.5 * l_hf
        dec.zero_grad(set_to_none=True)
        loss.backward()

        for path, kind, si, so in plan:
            if kind == "conv":
                m = get_module(dec, path)
                if m.weight.grad is not None and so is not None:
                    acc[so] += (m.weight * m.weight.grad).sum(dim=(1, 2, 3)).abs().detach()
            elif kind == "norm":
                m = get_module(dec, path)
                if m.weight.grad is not None and si is not None:
                    acc[si] += (m.weight * m.weight.grad).abs().detach()
        del z, x, w, out, diff, loss
        torch.cuda.empty_cache()
        if (bi // bs) % 16 == 0:
            print(f"    importance {bi + bs}/{n}", flush=True)
    dec.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return {k: v.cpu() for k, v in acc.items()}


# ---------------------------------------------------------------- prune + inherit
def _select_idx(importance, widths, seed=0):
    """importance: {stream: tensor} or None (random). Returns {stream: LongTensor}."""
    tgt = {"A": widths[3], "B": widths[2], "C": widths[1], "D": widths[0]}
    g = torch.Generator().manual_seed(seed)
    idx = {}
    for s in A0_SRC:
        k, n = tgt[s], A0_SRC[s]
        if k >= n:
            idx[s] = torch.arange(n)
        elif importance is None:
            idx[s] = torch.sort(torch.randperm(n, generator=g)[:k]).values
        else:
            imp = importance[s]
            idx[s] = torch.sort(torch.topk(imp, k, largest=True).indices).values
    return idx


def _copy_module(mo, mn, path, kind, si, so, idx):
    io = idx[so] if so is not None else None
    ii = idx[si] if si is not None else None
    io_u = io if (io is not None and mo.weight.shape[0] == A0_SRC[so]) else None
    if kind == "conv":
        w = mo.weight
        ii_u = ii if (ii is not None and w.shape[1] == A0_SRC[si]) else None
        wn = w
        if io_u is not None:
            wn = wn[io_u]
        if ii_u is not None:
            wn = wn[:, ii_u]
        mn.weight.copy_(wn)
        if mo.bias is not None:
            mn.bias.copy_(mo.bias if io_u is None else mo.bias[io_u])
    elif kind == "norm":
        w = mo.weight
        ii_u = ii if (ii is not None and w.numel() == A0_SRC[si]) else None
        mn.weight.copy_(w if ii_u is None else w[ii_u])
        mn.bias.copy_(mo.bias if ii_u is None else mo.bias[ii_u])
    elif kind == "linear":
        w = mo.weight
        ii_u = ii if (ii is not None and w.shape[1] == A0_SRC[si]) else None
        wn = w
        if io_u is not None:
            wn = wn[io_u]
        if ii_u is not None:
            wn = wn[:, ii_u]
        mn.weight.copy_(wn)
        if mo.bias is not None:
            mn.bias.copy_(mo.bias if io_u is None else mo.bias[io_u])


def prune_decoder(dec_a0, widths, importance=None, seed=0, gray_out=True):
    """Rebuild at target widths, copy weights along selected indices.

    gray_out=True builds a 1-channel conv_out via the exact luminance merge.
    """
    idx = _select_idx(importance, widths, seed)
    plan = make_plan(dec_a0)
    new = build_decoder(widths, out_channels=1 if gray_out else 3)

    with torch.no_grad():
        for path, kind, si, so in plan:
            mo = get_module(dec_a0, path)
            mn = get_module(new, path)
            if path == "conv_out" and gray_out:
                # exact linear projection of the RGB output onto luminance
                w = mo.weight  # (3, C, 3, 3)
                wg = sum(GRAY_W[i] * w[i:i + 1] for i in range(3))  # (1,C,3,3)
                ii = idx["D"]
                if w.shape[1] == A0_SRC["D"]:
                    wg = wg[:, ii]
                mn.weight.copy_(wg)
                if mo.bias is not None:
                    bg = sum(GRAY_W[i] * mo.bias[i:i + 1] for i in range(3))
                    mn.bias.copy_(bg)
                continue
            _copy_module(mo, mn, path, kind, si, so, idx)

    meta = {
        "widths_forward": widths,
        "stream_target": {"A": widths[3], "B": widths[2],
                          "C": widths[1], "D": widths[0]},
        "stream_source": A0_SRC,
        "channel_index": {s: idx[s].tolist() for s in idx},
        "layers_per_block": 2,
        "norm_num_groups": 32,
        "mid_block_add_attention": True,
        "out_channels": 1 if gray_out else 3,
        "gray_merge": GRAY_W if gray_out else None,
        "params": sum(p.numel() for p in new.parameters()),
    }
    return new, meta
