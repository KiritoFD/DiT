"""S10-cali-BW trainer: P0 prune -> P1 recover -> P2 perceptual -> P3 detail.

Single-process, single-GPU. Effective batch fixed at 64; microbatch auto
drops on OOM. All stage transitions are unconditional (VAE.md section 10).
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .losses import (band_fraction, edge_loss, hf_topband_loss,
                     lpips_global, lpips_local, pixel_loss, soft_ink,
                     to_rgb3)
from .prune import (A0_SRC, S10_WIDTHS, StudentDecoder, build_decoder,
                    get_module, haar_bands, ink_weight_map, make_plan,
                    prune_decoder, taylor_importance)
from .sampler import ThreeStreamSampler

STAGES = {
    #            updates  dec_lr   pqc_lr   lp_g  lp_l  aux(λe,λh) ramp
    "p1": dict(updates=4000,  dec_lr=1e-4,  pqc_lr=1e-5,  lp_g=0.0,  lp_l=0.0,
               warmup=100, lpips_ramp=0,   aux_ramp=0),
    "p2": dict(updates=12000, dec_lr=2e-5,  pqc_lr=2e-6,  lp_g=0.5,  lp_l=0.25,
               warmup=100, lpips_ramp=500, aux_ramp=0),
    "p3": dict(updates=4000,  dec_lr=5e-6,  pqc_lr=5e-7,  lp_g=0.5,  lp_l=0.25,
               warmup=100, lpips_ramp=0,   aux_ramp=400),
}
AUX_LAMBDAS = {"p3": ("edge", "hf")}     # resolved at P3 start by grad calib


# ------------------------------------------------------------------ caches
class Cache:
    """mmap-backed image/latent/metadata store."""

    def __init__(self, data_dir, device="cuda"):
        self.dir = Path(data_dir)
        self.device = device
        self.meta = np.load(self.dir / "meta.npz", allow_pickle=False)
        self.sp = json.loads((self.dir / "split.json").read_text())
        n = self.n
        self.images = np.memmap(self.dir / "images_u8.bin", np.uint8, "r",
                                shape=(n, D.SIZE, D.SIZE))
        self.latents = np.memmap(self.dir / "latents_f16.bin", np.float16,
                                 "r", shape=(n, *D.LAT))
        self.hashes = np.memmap(self.dir / "img_hash.bin", np.uint8, "r",
                                shape=(n, 16))
        self.ink_mean = np.memmap(self.dir / "ink_mean.bin", np.float32, "r",
                                  shape=(n,))

    @property
    def n(self):
        return int(self.meta["img_id"].shape[0])

    def get(self, idx):
        """idx: int or array -> dict of tensors (CPU)."""
        idx = np.atleast_1d(np.asarray(idx, np.int64))
        a = np.stack([np.ascontiguousarray(self.images[i]) for i in idx])
        g = torch.from_numpy(a).float() / 255.0
        x = (2 * g - 1).unsqueeze(1)                       # (B,1,256,256)
        z = torch.from_numpy(
            np.stack([np.ascontiguousarray(self.latents[i]) for i in idx])
        ).float().view(-1, *D.LAT)
        inv = torch.from_numpy(self.meta["is_inverted"][idx].copy())
        ink_mean = torch.from_numpy(self.ink_mean[idx].astype(np.float32))
        return {"x": x, "z": z, "inverted": inv, "ink_mean": ink_mean,
                "idx": idx}


# ------------------------------------------------------------------ model
def build_student(p0_ckpt, device):
    ck = torch.load(p0_ckpt, map_location="cpu", weights_only=False)
    dec = build_decoder(S10_WIDTHS, out_channels=1)
    dec.load_state_dict(ck["state_dict"])
    sd = ck["post_quant_conv"]
    pqc = torch.nn.Conv2d(sd["weight"].shape[1], sd["weight"].shape[0],
                          sd["weight"].shape[2], bias="bias" in sd)
    pqc.weight.data.copy_(sd["weight"])
    if "bias" in sd:
        pqc.bias.data.copy_(sd["bias"])
    student = StudentDecoder(pqc, dec).to(device)
    return student, ck.get("meta", {})


def save_ckpt(path, student, ema, stage, upd, extra=None):
    sd = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    payload = {
        "state_dict": {k[len("decoder."):]: v for k, v in sd.items()
                       if k.startswith("decoder.")},
        "post_quant_conv": {k[len("post_quant_conv."):]: v
                            for k, v in sd.items()
                            if k.startswith("post_quant_conv.")},
        "ema_state_dict": ema,
        "stage": stage, "update": upd,
        "config": {"widths": S10_WIDTHS, "out_channels": 1,
                   "arch": "s10_cali_bw"},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


class EMA:
    def __init__(self, params, decay=0.999, device="cuda"):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in params}
        self.device = device

    @torch.no_grad()
    def update(self, params):
        d = self.decay
        for n, p in params:
            self.shadow[n].mul_(d).add_(p.detach(), alpha=1 - d)

    def state_dict(self):
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, sd):
        self.shadow = {k: v.to(self.device) for k, v in sd.items()}

    def copy_to(self, params):
        for n, p in params:
            p.data.copy_(self.shadow[n])


# ------------------------------------------------------------------ losses
def compute_loss(student, batch, lp, ink_p, stage_cfg, upd, lambdas,
                  gen, use_lpips=True):
    """Returns (total, parts). All math FP32 where it matters."""
    x = batch["x"].to(student.post_quant_conv.weight.device, non_blocking=True)
    z = batch["z"].to(x.device, non_blocking=True)
    inv = batch["inverted"].to(x.device)
    dev = x.device

    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = student(z).float()
    parts = {}

    # --- P1 pixel: ink-weighted Charbonnier ---
    w = ink_weight_map(x, inv, ink_p)
    l_pix = pixel_loss(y, x, w)
    total = l_pix
    parts["pixel"] = float(l_pix.detach())

    if use_lpips and stage_cfg["lp_g"] > 0:
        ramp = 1.0
        if stage_cfg["lpips_ramp"]:
            ramp = min(1.0, upd / stage_cfg["lpips_ramp"])
        ink = soft_ink(x, inv)
        lg = lpips_global(lp, y, x)
        ll = lpips_local(lp, y, x, ink, generator=gen)
        total = total + stage_cfg["lp_g"] * ramp * lg \
            + stage_cfg["lp_l"] * ramp * ll
        parts["lp_g"] = float(lg.detach())
        parts["lp_l"] = float(ll.detach())
        parts["lp_ramp"] = ramp

    if stage_cfg.get("aux"):
        ramp = 1.0
        if stage_cfg["aux_ramp"]:
            ramp = min(1.0, upd / stage_cfg["aux_ramp"])
        le = edge_loss(y, x)
        lh = hf_topband_loss(y, x)
        total = total + lambdas["edge"] * ramp * le \
            + lambdas["hf"] * ramp * lh
        parts["edge"] = float(le.detach())
        parts["hf"] = float(lh.detach())
        parts["aux_ramp"] = ramp
    return total, parts


# ------------------------------------------------------------------ eval
@torch.no_grad()
def evaluate(student, cache, indices, lp, device, bs=16, max_n=2048):
    """Roundtrip metrics on a fixed index set (VAE.md 9.1 subset)."""
    student.eval()
    idx = np.asarray(indices[:max_n])
    acc = {k: [] for k in
           ("l1", "psnr", "ssim", "lpips", "iou03", "iou05", "iou07",
            "edge", "hf", "ink_bias")}
    per_script = {}
    for i in range(0, len(idx), bs):
        b = cache.get(idx[i:i + bs])
        x = b["x"].to(device); z = b["z"].to(device)
        inv = b["inverted"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = student(z).float().clamp(-1, 1)
        d = (y - x).abs()
        acc["l1"].append(float(d.mean()))
        mse = ((y - x) ** 2).mean(dim=(1, 2, 3))
        acc["psnr"].append(float((10 * torch.log10(4.0 /
                            mse.clamp_min(1e-10))).mean()))
        # SSIM (11x11 gaussian approx via avg_pool, same as WEAVE eval)
        a, bb = (y + 1) / 2, (x + 1) / 2
        C1, C2 = 1e-4, 9e-4
        ma, mb = F.avg_pool2d(a, 11, 1, 5), F.avg_pool2d(bb, 11, 1, 5)
        maa, mbb, mab = ma * ma, mb * mb, ma * mb
        sa = F.avg_pool2d(a * a, 11, 1, 5) - maa
        sb = F.avg_pool2d(bb * bb, 11, 1, 5) - mbb
        sab = F.avg_pool2d(a * bb, 11, 1, 5) - mab
        ssim = ((2 * mab + C1) * (2 * sab + C2)) / \
               ((maa + mbb + C1) * (sa + sb + C2))
        acc["ssim"].append(float(ssim.mean()))
        acc["lpips"].append(float(lpips_global(lp, y, x).detach()))
        # ink IoU at thresholds on soft ink maps
        mi, mj = soft_ink(y, inv), soft_ink(x, inv)
        for t, key in ((0.3, "iou03"), (0.5, "iou05"), (0.7, "iou07")):
            pi, ti = mi > t, mj > t
            inter = (pi & ti).float().sum(dim=(1, 2, 3))
            union = (pi | ti).float().sum(dim=(1, 2, 3))
            acc[key].append(float((inter / union.clamp_min(1)).mean()))
        acc["edge"].append(float(edge_loss(y, x).detach()))
        acc["hf"].append(float(float((band_fraction(y) -
                                     band_fraction(x)).abs().mean())))
        acc["ink_bias"].append(float((mi.mean(dim=(1, 2, 3)) -
                                      mj.mean(dim=(1, 2, 3))).abs().mean()))
        # per-script l1/ssim accumulation
        for k, s in enumerate(b["idx"]):
            sc = int(cache.meta["script_id"][s])
            d0 = per_script.setdefault(sc, {"l1": [], "ssim": []})
            d0["l1"].append(float(d[k].mean()))
            d0["ssim"].append(float(ssim[k].mean()))
        del b, x, z, y
        torch.cuda.empty_cache()
    student.train()
    out = {k: round(float(np.mean(v)), 5) for k, v in acc.items()}
    out["per_script"] = {str(s): {"l1": round(float(np.mean(v["l1"])), 5),
                                  "ssim": round(float(np.mean(v["ssim"])), 5),
                                  "n": len(v["l1"])}
                         for s, v in sorted(per_script.items())}
    return out


# ------------------------------------------------------------------ P0
def run_p0(cache, vae_path, out_dir, device, calib_per_script=32, seed=0,
           bs=4):
    """384-sample calligraphy Taylor calibration -> S10-BW pruned init."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p0_path = out_dir / "p0_pruned_init.pt"
    if p0_path.exists():
        print(f"[P0] {p0_path} exists, skip", flush=True)
        return p0_path

    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32)
    vae = vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    dec_a0 = vae.decoder

    # ---- identity check: full-width rebuild must match A0 bit-exactly ----
    from .prune import A0_WIDTHS
    new_id, _ = prune_decoder(dec_a0, A0_WIDTHS, importance=None,
                              gray_out=False)
    new_id.eval().to(device)
    # cuDNN picks different conv engines for requires_grad True/False
    # (backward-capable vs inference), which changes TF32 rounding enough to
    # trip a naive bit-exact check. Align the flag so both run inference
    # engines -> genuinely identical outputs.
    for p in new_id.parameters():
        p.requires_grad_(False)
    z = torch.randn(2, 4, 32, 32, device=device)
    with torch.no_grad():
        y_a0 = dec_a0.to(device).eval()(z)
        y_id = new_id(z)
    dmax = (y_a0 - y_id).abs().max().item()
    print(f"[P0] identity max|diff|={dmax:.3e} "
          f"{'PASS' if dmax < 1e-5 else 'FAIL'}", flush=True)
    if dmax >= 1e-5:
        raise RuntimeError("prune mapping identity check failed")
    del new_id
    torch.cuda.empty_cache()
    # Taylor importance needs parameter grads on the A0 decoder (the blanket
    # requires_grad_(False) above was only for the inference-engine identity
    # check; cuDNN engine selection differs by grad mode).
    for p in dec_a0.parameters():
        p.requires_grad_(True)

    # ---- stratified calibration set: 12 scripts x 32 ----
    train_idx = np.flatnonzero(cache.meta["split"] == D.SPLIT_TRAIN)
    script_of = cache.meta["script_id"]
    ink_mean_all = np.asarray(cache.ink_mean)
    _npz = np.load(cache.dir / "meta.npz")
    stroke = _npz["max_stroke"] if "max_stroke" in _npz.files else None
    calib_idx = []
    rng = np.random.default_rng(seed)
    for s in sorted(set(script_of[train_idx].tolist())):
        cand = train_idx[script_of[train_idx] == s]
        if len(cand) <= calib_per_script:
            calib_idx.extend(cand.tolist())
            continue
        # 8 ink-quantile buckets x 4 stroke-spread picks
        order = cand[np.argsort(ink_mean_all[cand], kind="stable")]
        buckets = np.array_split(order, 8)
        picks = []
        for bk in buckets:
            if stroke is not None and len(bk) > 4:
                o2 = bk[np.argsort(stroke[bk], kind="stable")]
                picks.extend(o2[np.linspace(0, len(o2) - 1, 4).astype(int)])
            else:
                picks.extend(rng.choice(bk, min(4, len(bk)), replace=False))
        calib_idx.extend(int(i) for i in picks[:calib_per_script])
    calib_idx = np.array(calib_idx[:12 * calib_per_script])
    print(f"[P0] calib set {len(calib_idx)} images "
          f"({len(set(script_of[calib_idx].tolist()))} scripts)", flush=True)

    # global ink mean p over TRAIN (VAE.md 5.1)
    p_ink = float(np.mean(ink_mean_all[train_idx]))
    print(f"[P0] global ink mean p={p_ink:.4f}", flush=True)

    b = cache.get(calib_idx)
    x = b["x"]; inv = b["inverted"]
    # ink weight map per calib sample (needs p_ink)
    w = ink_weight_map(x, inv, p_ink)
    z = b["z"]
    del b

    plan = make_plan(dec_a0)
    imp = taylor_importance(dec_a0, plan, z, x, w, device,
                            bs=bs, pre=vae.post_quant_conv)
    for s in imp:
        v = imp[s]
        print(f"  stream {s}: mean={v.mean():.3e} max={v.max():.3e}", flush=True)
    torch.save(imp, out_dir / "taylor_importance.pt")

    dec_a0 = dec_a0.cpu()
    torch.cuda.empty_cache()
    new_dec, meta = prune_decoder(dec_a0, S10_WIDTHS, importance=imp,
                                  gray_out=True)
    print(f"[P0] pruned params {meta['params']/1e6:.3f} M "
          f"({meta['params']/49600000*100:.1f}% of A0-decoder approx)", flush=True)

    # sanity: cos(A0 gray projection, pruned) on calib latents
    new_dec.eval().to(device)
    for p in new_dec.parameters():
        p.requires_grad_(False)          # match dec_a0 inference engine
    pqc0 = vae.post_quant_conv
    with torch.no_grad():
        zc = z[:8].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y0 = dec_a0.to(device).eval()(pqc0(zc)).float()
            y1 = new_dec(pqc0(zc)).float()
        # project A0 rgb -> gray for comparison
        yg = 0.299 * y0[:, 0:1] + 0.587 * y0[:, 1:2] + 0.114 * y0[:, 2:3]
        cos = F.cosine_similarity(yg.flatten(), y1.flatten(), dim=0).item()
    print(f"[P0] cos(A0_gray, pruned)={cos:.4f}", flush=True)

    # SHA256 of the frozen base VAE weights (encoder+decoder+pqc contract)
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(vae.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    vae_sha = h.hexdigest()

    payload = {"state_dict": new_dec.state_dict(), "meta": meta,
               "post_quant_conv": pqc0.state_dict(),
               "p_ink": p_ink, "calib_idx": calib_idx.tolist(),
               "vae_sha256": vae_sha, "vae_path": vae_path}
    torch.save(payload, p0_path)
    (out_dir / "p0_prune_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[P0] saved {p0_path}", flush=True)
    return p0_path


# ------------------------------------------------------------------ train
def run_stage(cache, stage, init_ckpt, out_dir, device="cuda",
              effective_batch=64, microbatch=None, seed=90,
              resume=True, max_updates=None, eval_fn=None):
    st = dict(STAGES[stage])
    if max_updates:
        st["updates"] = min(st["updates"], max_updates)
    out_dir = Path(out_dir)
    ck_dir = out_dir / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    student, meta = build_student(init_ckpt, device)
    for p in student.parameters():
        p.requires_grad_(True)
    student.train()

    # ---- sampler ----
    train_idx = np.asarray(cache.sp["train_idx"], np.int64)
    script_of = cache.meta["script_id"]
    callig_name = cache.meta["callig_name"]
    slot_of = np.where(callig_name == "null", -1,
                       cache.meta["callig_id"].astype(np.int64))
    sampler = ThreeStreamSampler(train_idx, script_of, slot_of, seed=seed)

    # ---- ink mean p over train ----
    ink_p = float(np.mean(np.asarray(cache.ink_mean)[train_idx]))

    # ---- LPIPS ----
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    for p in lp.parameters():
        p.requires_grad_(False)

    # ---- microbatch auto-probe with the REAL loss graph (LPIPS@512 is the
    # memory hog): start at the full effective batch, halve on OOM.
    if microbatch is None:
        microbatch = effective_batch
    probe_st = dict(st)
    probe_st["aux"] = stage == "p3"
    probe_st["lpips_ramp"] = 0
    probe_st["aux_ramp"] = 0
    probe_lam = {"edge": 0.2, "hf": 0.05}
    gen_probe = torch.Generator(device=device).manual_seed(seed)
    while microbatch >= 2:
        try:
            b = cache.get(cache.sp["train_idx"][:microbatch])
            total, _ = compute_loss(student, b, lp, ink_p, probe_st,
                                    10 ** 9, probe_lam, gen_probe)
            total.backward()
            student.zero_grad(set_to_none=True)
            del b, total
            torch.cuda.empty_cache()
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            student.zero_grad(set_to_none=True)
            microbatch //= 2
            print(f"[train] OOM -> microbatch={microbatch}", flush=True)
    accum = max(1, effective_batch // microbatch)
    print(f"[train] {stage}: updates={st['updates']} micro={microbatch} "
          f"accum={accum} eff={microbatch*accum}", flush=True)

    # ---- optimizer / EMA ----
    dec_params = [p for n, p in student.named_parameters()
                  if n.startswith("decoder.")]
    pqc_params = [p for n, p in student.named_parameters()
                  if n.startswith("post_quant_conv.")]
    opt = torch.optim.AdamW(
        [{"params": dec_params, "lr": st["dec_lr"], "name": "dec"},
         {"params": pqc_params, "lr": st["pqc_lr"], "name": "pqc"}],
        weight_decay=0.0, betas=(0.9, 0.999))

    total_updates = st["updates"]
    warmup = st["warmup"]
    base_lrs = [g["lr"] for g in opt.param_groups]

    def lr_factor(u):
        # per-stage cosine with linear warmup, floor 0.1x
        if u <= warmup:
            return u / warmup
        t = (u - warmup) / max(1, total_updates - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    ema = EMA(list(student.named_parameters()), decay=0.999, device=device)
    ema.copy_to(list(student.named_parameters()))

    # ---- resume ----
    start_update = 0
    resume_path = None
    if resume:
        cands = sorted(ck_dir.glob(f"resume_{stage}_*.pt"))
        if cands:
            resume_path = cands[-1]
    if resume_path:
        rs = torch.load(resume_path, map_location="cpu", weights_only=False)
        student.load_state_dict(rs["model"])
        ema.load_state_dict(rs["ema"])
        opt.load_state_dict(rs["opt"])
        sampler.load_state_dict(rs["sampler"])
        start_update = int(rs["update"])
        torch.set_rng_state(rs["torch_rng"])
        np.random.set_state(rs["np_rng"])
        print(f"[train] resume {resume_path} @ update {start_update}",
              flush=True)

    # ---- P3 aux lambda calibration (once, fixed) ----
    lambdas = {"edge": 0.0, "hf": 0.0}
    st["aux"] = stage == "p3"
    if st["aux"] and start_update == 0:
        lambdas = calibrate_aux(student, cache, sampler, microbatch,
                                effective_batch, ink_p, lp, device, seed)
        print(f"[train] P3 lambdas: {lambdas}", flush=True)
        (out_dir / "p3_lambdas.json").write_text(json.dumps(lambdas, indent=2))
    elif st["aux"] and (out_dir / "p3_lambdas.json").exists():
        lambdas = {k: float(v) for k, v in
                   json.loads((out_dir / "p3_lambdas.json").read_text()).items()}

    gen = torch.Generator(device=device).manual_seed(seed)
    log_path = log_dir / f"train_{stage}.jsonl"
    metrics_path = log_dir / f"metrics_{stage}.jsonl"
    t0 = time.time()
    n_img = 0
    upd = start_update

    while upd < total_updates:
        upd += 1
        opt.zero_grad(set_to_none=True)
        acc = {}
        for _ in range(accum):
            idx = sampler.sample_batch(microbatch)
            b = cache.get(idx)
            b["inverted"] = torch.as_tensor(b["inverted"])
            total, parts = compute_loss(student, b, lp, ink_p, st, upd,
                                        lambdas, gen)
            (total / accum).backward()
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + v / accum
            n_img += microbatch
            del b, total
        torch.nn.utils.clip_grad_norm_(
            [p for p in student.parameters() if p.requires_grad], 1.0)
        f = lr_factor(upd)
        for g, base in zip(opt.param_groups, base_lrs):
            g["lr"] = base * f
        opt.step()
        ema.update(list(student.named_parameters()))

        if upd % 50 == 0 or upd == start_update + 1:
            el = time.time() - t0
            msg = " ".join(f"{k}={v:.4f}" for k, v in acc.items())
            print(f"  [{stage}] {upd}/{total_updates} | {msg} | "
                  f"{el/max(1,upd-start_update):.2f}s/upd "
                  f"{n_img/el:.0f} img/s | "
                  f"{(total_updates-upd)*el/max(1,upd-start_update)/60:.0f}min",
                  flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"upd": upd, **acc}) + "\n")

        if upd % 500 == 0 or upd == total_updates:
            torch.save({
                "model": {k: v.detach().cpu() for k, v in
                          student.state_dict().items()},
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "sampler": sampler.state_dict(),
                "update": upd, "stage": stage,
                "torch_rng": torch.get_rng_state(),
                "np_rng": np.random.get_state(),
            }, ck_dir / f"resume_{stage}_{upd:05d}.pt")

        if upd == total_updates and eval_fn is not None:
            # evaluate EMA weights
            raw = {k: p.detach().clone() for k, p in
                   student.named_parameters()}
            ema.copy_to(list(student.named_parameters()))
            val = eval_fn(student)
            student.train()
            for (n, p), (_, v) in zip(student.named_parameters(), raw.items()):
                p.data.copy_(v)
            rec = {"stage": stage, "upd": upd, "ema": True, **val}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[eval] {stage}@{upd}: {json.dumps({k:v for k,v in val.items() if k!='per_script'})}",
                  flush=True)

    # ---- stage-end checkpoint (EMA primary) ----
    raw = {k: p.detach().clone() for k, p in student.named_parameters()}
    ema.copy_to(list(student.named_parameters()))
    ema_sd = ema.state_dict()
    for (n, p), (_, v) in zip(student.named_parameters(), raw.items()):
        p.data.copy_(v)
    final = ck_dir / f"{stage}_final.pt"
    save_ckpt(final, student, ema_sd, stage, total_updates,
              extra={"ink_p": ink_p, "lambdas": lambdas})
    print(f"[train] {stage} done -> {final}", flush=True)
    return final


def calibrate_aux(student, cache, sampler, microbatch, effective_batch,
                  ink_p, lp, device, seed):
    """One-shot P3 lambda calibration on a frozen effective batch (VAE.md 7.3)."""
    st = dict(STAGES["p2"])          # P3 total = P2 loss + aux terms
    st["aux"] = False
    # one microbatch is enough for a stable grad-norm ratio and keeps the
    # retained autograd graphs (p2 + edge + hf) small
    idx = sampler.sample_batch(microbatch)
    b = cache.get(idx)
    b["inverted"] = torch.as_tensor(b["inverted"])
    gen = torch.Generator(device=device).manual_seed(seed)

    # grad norms wrt ALL trainable params, FP32 grads
    params = [p for p in student.parameters() if p.requires_grad]

    def grad_norm_of(fn):
        student.zero_grad(set_to_none=True)
        total = fn()
        grads = torch.autograd.grad(total, params, retain_graph=True,
                                    allow_unused=True)
        n2 = sum(g.float().square().sum() for g in grads if g is not None)
        return float(torch.sqrt(n2))

    # split microbatches like training does
    def p2_loss():
        tot = None
        for i in range(0, microbatch, microbatch):
            bb = {k: (v[i:i + microbatch].to(device) if torch.is_tensor(v)
                      else v) for k, v in b.items()}
            t, _ = compute_loss(student, bb, lp, ink_p, st, 10 ** 9, {}, gen)
            tot = t if tot is None else tot + t
        return tot

    g_p2 = grad_norm_of(p2_loss)

    def aux_loss(which):
        tot = None
        for i in range(0, microbatch, microbatch):
            bb = {k: (v[i:i + microbatch].to(device) if torch.is_tensor(v)
                      else v) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = student(bb["z"].to(device)).float()
            x = bb["x"].to(device); inv = bb["inverted"].to(device)
            l = edge_loss(y, x) if which == "edge" else hf_topband_loss(y, x)
            tot = l if tot is None else tot + l
        return tot

    eps = 1e-12
    g_e = grad_norm_of(lambda: aux_loss("edge"))
    g_h = grad_norm_of(lambda: aux_loss("hf"))
    lam_e = 0.20 * g_p2 / (g_e + eps)
    lam_h = 0.05 * g_p2 / (g_h + eps)
    del b
    torch.cuda.empty_cache()
    return {"edge": lam_e, "hf": lam_h,
            "grad_p2": g_p2, "grad_edge": g_e, "grad_hf": g_h}
