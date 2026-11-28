"""Evaluation, speed benchmark and export for S10-cali-BW (VAE.md section 9)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .losses import edge_loss, hf_topband_loss, lpips_global, soft_ink
from .prune import S10_WIDTHS, StudentDecoder, build_decoder
from .train import Cache, evaluate


def _build_pqc(sd, device):
    pqc = torch.nn.Conv2d(sd["weight"].shape[1], sd["weight"].shape[0],
                          sd["weight"].shape[2], bias="bias" in sd)
    pqc.weight.data.copy_(sd["weight"])
    if "bias" in sd:
        pqc.bias.data.copy_(sd["bias"])
    return pqc.to(device)


def load_student(ckpt_path, device="cuda", use_ema=True):
    """Load a stage/final checkpoint. use_ema picks ema_state_dict when present."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    dec = build_decoder(S10_WIDTHS, out_channels=1)
    pqc = _build_pqc(ck["post_quant_conv"], device)
    student = StudentDecoder(pqc, dec).to(device)
    if use_ema and "ema_state_dict" in ck:
        student.load_state_dict(ck["ema_state_dict"])
    else:
        dec.load_state_dict(ck["state_dict"])
        pqc.load_state_dict(ck["post_quant_conv"])
    student.eval()
    return student, ck


def eval_roundtrip(cache, ckpt_path, device="cuda", split="val",
                   max_n=4096, bs=16, out_json=None, tag=""):
    import lpips
    student, ck = load_student(ckpt_path, device, use_ema=True)
    lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    for p in lp.parameters():
        p.requires_grad_(False)
    split_id = {"train": 0, "val": 1, "test": 2}[split]
    idx = np.flatnonzero(cache.meta["split"] == split_id)
    # fixed eval subset: deterministic stride sample
    if len(idx) > max_n:
        idx = idx[np.linspace(0, len(idx) - 1, max_n).astype(int)]
    t0 = time.time()
    metrics = evaluate(student, cache, idx, lp, device, bs=bs, max_n=max_n)
    metrics["ckpt"] = str(ckpt_path)
    metrics["tag"] = tag
    metrics["split"] = split
    metrics["n"] = int(len(idx))
    metrics["sec"] = round(time.time() - t0, 1)
    del student, lp
    torch.cuda.empty_cache()
    if out_json:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "a") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
    return metrics


@torch.no_grad()
def eval_baseline_sd(cache, vae_path, device="cuda", split="val",
                     max_n=2048, bs=16, out_json=None):
    """Original SD decoder on the same val latents (VAE.md 9.1)."""
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32)
    vae = vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    for p in lp.parameters():
        p.requires_grad_(False)
    split_id = {"train": 0, "val": 1, "test": 2}[split]
    idx = np.flatnonzero(cache.meta["split"] == split_id)
    if len(idx) > max_n:
        idx = idx[np.linspace(0, len(idx) - 1, max_n).astype(int)]
    acc = {k: [] for k in ("l1", "psnr", "ssim", "lpips", "edge", "hf")}
    for i in range(0, len(idx), bs):
        b = cache.get(idx[i:i + bs])
        x = b["x"].to(device); z = b["z"].to(device)
        # x is gray 1ch -> rgb3; z raw -> decoder(pqc(z))
        xr = x.repeat_interleave(3, dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = vae.decoder(vae.post_quant_conv(z)).float().clamp(-1, 1)
        yg = 0.299 * y[:, 0:1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:3]
        d = (yg - x).abs()
        acc["l1"].append(float(d.mean()))
        mse = ((yg - x) ** 2).mean(dim=(1, 2, 3))
        acc["psnr"].append(float((10 * torch.log10(4.0 /
                            mse.clamp_min(1e-10))).mean()))
        a, bb = (yg + 1) / 2, (x + 1) / 2
        C1, C2 = 1e-4, 9e-4
        ma, mb = F.avg_pool2d(a, 11, 1, 5), F.avg_pool2d(bb, 11, 1, 5)
        maa, mbb, mab = ma * ma, mb * mb, ma * mb
        sa = F.avg_pool2d(a * a, 11, 1, 5) - maa
        sb = F.avg_pool2d(bb * bb, 11, 1, 5) - mbb
        sab = F.avg_pool2d(a * bb, 11, 1, 5) - mab
        ssim = ((2 * mab + C1) * (2 * sab + C2)) / \
               ((maa + mbb + C1) * (sa + sb + C2))
        acc["ssim"].append(float(ssim.mean()))
        acc["lpips"].append(float(lpips_global(lp, yg, x).detach()))
        acc["edge"].append(float(edge_loss(yg, x).detach()))
        from .losses import band_fraction
        acc["hf"].append(float((band_fraction(yg) -
                                band_fraction(x)).abs().mean()))
        del b, x, z, y, yg, xr
        torch.cuda.empty_cache()
    out = {k: round(float(np.mean(v)), 5) for k, v in acc.items()}
    out.update({"ckpt": "sd_vae_original", "split": split, "n": int(len(idx))})
    if out_json:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "a") as f:
            f.write(json.dumps(out) + "\n")
    del vae, lp
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def bench_speed(cache, ckpt_path, vae_path, device="cuda", n=64):
    """256x256 decode latency: original vs S10-BW (VAE.md 9.4)."""
    from diffusers import AutoencoderKL
    student, _ = load_student(ckpt_path, device, use_ema=True)
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32)
    vae = vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    idx = np.asarray(cache.sp["val_idx"][:n])
    b = cache.get(idx)
    z = b["z"].to(device)

    def timeit(fn, iters=20, warmup=3):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / iters

    res = {}
    for bs in (1, 8, 16):
        zz = z[:bs]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t_s10 = timeit(lambda: student(zz))
            t_sd = timeit(lambda: vae.decoder(vae.post_quant_conv(zz)))
            t_bw = timeit(lambda: student.decode_bw(zz))
        res[f"bs{bs}"] = {
            "s10_ms": round(t_s10 * 1e3, 2),
            "s10_decode_bw_ms": round(t_bw * 1e3, 2),
            "sd_ms": round(t_sd * 1e3, 2),
            "speedup": round(t_sd / t_s10, 2),
        }
    res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    torch.cuda.reset_peak_memory_stats()
    del student, vae
    torch.cuda.empty_cache()
    return res


def export_final(cache, ckpt_path, out_dir, device="cuda"):
    """Deliverable: EMA student + config + loader contract (VAE.md section 10)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    student, ck = load_student(ckpt_path, device, use_ema=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in
                       student.state_dict().items()},
        "config": {"arch": "s10_cali_bw", "widths": S10_WIDTHS,
                   "out_channels": 1, "latent": "raw unscaled 4x32x32",
                   "scaling_factor": 0.18215, "shift_factor": 0.0,
                   "decode": "y1 = decoder(post_quant_conv(z_raw)); "
                             "rgb = y1.repeat(3)"},
        "meta": ck.get("meta", {}),
        "ink_p": ck.get("ink_p"),
        "lambdas": ck.get("lambdas"),
        "stage": ck.get("stage"), "update": ck.get("update"),
    }
    torch.save(payload, out_dir / "s10_cali_bw_final.pt")
    man = json.loads((cache.dir / "cache_manifest.json").read_text())
    (out_dir / "export_manifest.json").write_text(json.dumps({
        "model": "s10_cali_bw_final.pt",
        "data_manifest": man,
        "vae_sha256": ck.get("vae_sha256") or man.get("encoder_hash"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[export] -> {out_dir}", flush=True)
    return out_dir
