"""FLUX.2 VAE latent 契约：encode -> pack -> BN；decode 逆过程。

与 docs/Moss §4.1 逐条对应：
  灰度 PNG -> 复制 RGB -> [-1,1] -> AutoencoderKLFlux2.encode().latent_dist.mode()
  -> [B,32,32,32] -> 2x2 pack -> [B,128,16,16] -> VAE.bn running stats 归一化
绝不使用 SD-VAE 的 scaling_factor=0.18215；不使用 .sample()；
VAE 必须 eval() 且不参与训练（BN running stats 冻结）。
"""
from __future__ import annotations

import torch


def pack2(z: torch.Tensor) -> torch.Tensor:
    """[B,32,H,W] -> [B,128,H/2,W/2]，与 MOSS/FLUX.2 一致的 2x2 patchify。"""
    b, c, h, w = z.shape
    assert c == 32 and h % 2 == 0 and w % 2 == 0
    return z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def unpack2(z: torch.Tensor) -> torch.Tensor:
    """[B,128,h,w] -> [B,32,2h,2w]，pack2 的逆。"""
    b, c, h, w = z.shape
    assert c == 128
    return z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)


def _bn_stats(vae, ref: torch.Tensor):
    bn = vae.bn
    mean = bn.running_mean.view(1, -1, 1, 1).to(ref)
    std = (bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1).to(ref)
    return mean, std


def bn_norm(z_packed: torch.Tensor, vae) -> torch.Tensor:
    """pack 后的 [B,128,16,16] -> BN 归一化（训练/缓存使用的 z0）。"""
    mean, std = _bn_stats(vae, z_packed)
    return (z_packed - mean) / std


def bn_denorm(z_norm: torch.Tensor, vae) -> torch.Tensor:
    mean, std = _bn_stats(vae, z_norm)
    return z_norm * std + mean


@torch.no_grad()
def encode_moss(vae, images_rgb_minus1_1: torch.Tensor) -> torch.Tensor:
    """[B,3,256,256] in [-1,1] -> [B,128,16,16] BN-normalized packed latent。

    vae: AutoencoderKLFlux2，必须 eval()。返回 FP32（缓存时再转 fp16）。
    """
    assert vae.training is False, "VAE must be eval() to freeze BN stats"
    z = vae.encode(images_rgb_minus1_1.float()).latent_dist.mode()
    return bn_norm(pack2(z), vae)


@torch.no_grad()
def decode_moss(vae, z_norm_packed: torch.Tensor):
    """[B,128,16,16] BN-normalized -> [B,3,256,256] in [-1,1]（未 clamp）。"""
    assert vae.training is False
    z = unpack2(bn_denorm(z_norm_packed, vae))
    return vae.decode(z).sample


def latent_contract(vae, vae_dir) -> dict:
    """写入 latent_contract.json 所需的契约字段（不含权重 hash，由调用方补）。"""
    bn = vae.bn
    return {
        "vae_class": type(vae).__name__,
        "vae_dir": str(vae_dir),
        "raw_latent": "[B,32,32,32] from AutoencoderKLFlux2.encode().latent_dist.mode()",
        "packed": "pack2 -> [B,128,16,16]",
        "bn": "z_norm = (z_pack - running_mean) / sqrt(running_var + eps), eps=%g"
              % float(vae.config.batch_norm_eps),
        "bn_running_mean_sha256_note": "见 cache_latents 写盘时的逐值记录",
        "scaling_factor": None,
        "shift": 0.0,
        "polarity": "灰度复制 RGB，[-1,1]，不反色不二值化",
    }
