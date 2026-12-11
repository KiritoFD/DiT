"""Unified post-training runner for Stage-1/2 supervision candidates (1: STD-Envelope/+DeltaV, 2: Mass-Ortho, 3: Flow-DPO)."""
import argparse
import copy
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.train.ckpt import WRITER, build_checkpoint, capture_rng, drain_ckpt, restore_rng
from src.train.ema import update_ema
from src.train.step import build_restart_scheduler
from src.unet.io import Config, diffusion, eval_args, evaluate
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.posttrain_1203.supervision.datasets import FlowDPOPairDataset, WeightedPairEpochSampler, load_gt_rgb_by_ids
from tools.posttrain_1203.supervision.losses import (
    compute_mass_ortho_latent_grad,
    flow_dpo_loss,
    std_envelope_weights,
)
from tools.style_matrix.runtime import train as runtime
from tools.style_matrix.runtime.common import construct, optimizer, save


@dataclass
class ArmConfig:
    arm_kind: str  # std_envelope | std_envelope_pair | mass_ortho | flow_dpo
    spec: str
    resume: str
    run: str
    stop: int
    std_alpha: float = 1.5
    std_sigma: float = 2.5
    pair_fraction: float = 0.0
    velocity_pair_weight: float = 0.0
    velocity_pair_gradient_ratio: float = 0.25
    # Candidate 2 (mass_ortho)
    ortho_t_min: float = 0.25
    ortho_t_max: float = 0.65
    ortho_weight: float = 1.0
    ortho_swd_weight: float = 10.0
    ortho_coh_weight: float = 1.0
    ortho_crisp_weight: float = 0.1
    ortho_max_norm_ratio: float = 0.25
    ortho_max_samples_per_step: int = 32
    ortho_microbatch: int = 128
    ortho_vae_chunk: int = 8
    eval_every_steps: int = 0
    # Candidate 3 (flow_dpo)
    dpo_manifest: str = ""
    dpo_beta: float = 200.0
    dpo_sft_weight: float = 0.5
    dpo_t_min: float = 0.15
    dpo_t_max: float = 0.75


def run_std_envelope_arm(cfg_arm: ArmConfig):
    """Run Candidate 1 (STD-Envelope FM, optionally with Cross-Writer Delta-v) via matrix runtime."""
    spec_obj = json.loads(Path(cfg_arm.spec).read_text(encoding="utf-8"))
    if cfg_arm.arm_kind == "std_envelope_pair":
        spec_obj["config"]["pair_fraction"] = float(cfg_arm.pair_fraction)
        spec_obj["velocity_pair_weight"] = float(cfg_arm.velocity_pair_weight or 1.0)
        spec_obj["velocity_pair_gradient_ratio"] = float(cfg_arm.velocity_pair_gradient_ratio)
    else:
        spec_obj["config"]["pair_fraction"] = 0.0
        spec_obj["velocity_pair_weight"] = 0.0

    tmp_spec = Path(cfg_arm.run) / "resolved_arm_spec.json"
    tmp_spec.parent.mkdir(parents=True, exist_ok=True)
    tmp_spec.write_text(json.dumps(spec_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    orig_loader = runtime.loader
    orig_step = runtime.step

    def paired_loader(cfg, train_args, logger, resume_start_step):
        cfg_for_base = replace(cfg, pair_fraction=0.0)
        args_for_base = copy.copy(train_args)
        args_for_base.pair_fraction = 0.0
        dataset, _, batches, epochs, inline = orig_loader(cfg_for_base, args_for_base, logger, resume_start_step)
        epoch_steps = int(getattr(train_args, "epoch_steps", 0) or cfg.ckpt_every or 1000)
        sampler = WeightedPairEpochSampler(
            dataset.samples,
            cfg.batch,
            cfg.seed,
            pair_fraction=cfg.pair_fraction,
            epoch_steps=epoch_steps,
        )
        return dataset, sampler, batches, epochs, inline

    def std_env_step(model, process, z, g, w, s, micro, timing=None, amp=True,
                     return_conditions=False, fm=True, spatial_weights=None):
        if spatial_weights is None and cfg_arm.std_alpha > 0:
            spatial_weights = std_envelope_weights(
                g, alpha=cfg_arm.std_alpha, sigma=cfg_arm.std_sigma, target_size=z.shape[-1]
            )
        return orig_step(
            model, process, z, g, w, s, micro, timing=timing, amp=amp,
            return_conditions=return_conditions, fm=fm, spatial_weights=spatial_weights,
        )

    runtime.loader = paired_loader
    runtime.step = std_env_step
    try:
        sys.argv = [
            "supervision_std_envelope",
            "--spec", str(tmp_spec),
            "--resume", str(cfg_arm.resume),
            "--stop", str(cfg_arm.stop),
            "--run", str(cfg_arm.run),
        ]
        runtime.main()
    finally:
        runtime.loader = orig_loader
        runtime.step = orig_step


def run_mass_ortho_arm(cfg_arm: ArmConfig):
    """Run Candidate 2 (low-noise Mass-Ortho Aesthetic & Structural FM) from a sealed parent ckpt."""
    from diffusers import AutoencoderKL

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    spec = json.loads(Path(cfg_arm.spec).read_text(encoding="utf-8"))
    run = Path(cfg_arm.run)
    run.mkdir(parents=True, exist_ok=True)
    raw, cfg, _ = construct(spec, initialize_source=False)
    ck = torch.load(cfg_arm.resume, map_location="cpu", weights_only=False)
    raw.load_state_dict(ck["delta"], strict=True)
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    ema.load_state_dict(ck["ema"], strict=True)

    opt = optimizer(raw, cfg)
    opt.load_state_dict(ck["opt"])
    start = int(ck["train_steps"])
    restart = spec["schedule_restart"]
    scheduler = build_restart_scheduler(
        opt, start_step=restart["origin"], horizon=restart["horizon"],
        warmup_steps=restart["warmup"], peak_scale=restart["peak_scale"], min_lr_ratio=cfg.min_lr_ratio,
    )
    scheduler.last_epoch = start
    if start > restart["origin"]:
        scheduler.load_state_dict(ck["scheduler"])

    args = runtime.training_args(cfg, run)
    args.epoch_steps = int(spec.get("sampler_epoch_steps", ck["rng_meta"]["epoch_steps"]))
    args.ckpt_every = args.epoch_steps
    args.matrix_identity = spec["identity"]

    dataset, _, _, _, _ = runtime.loader(replace(cfg, pair_fraction=0.0), args, None, start)
    sampler = WeightedPairEpochSampler(
        dataset.samples, cfg.batch, cfg.seed, pair_fraction=0.0, epoch_steps=args.epoch_steps
    )
    img_paths = load_gt_rgb_by_ids(Path(cfg.data_csv))
    vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True)
    vae.float().cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)

    process = diffusion(cfg)
    save(run / "resolved_config.json", spec["config"])
    save(run / "identity.json", spec["identity"])
    assert restore_rng(ck["rng"])
    raw.train()
    forward = torch.compile(raw, mode="default") if cfg.compile else raw
    trainable = [p for p in raw.parameters() if p.requires_grad]
    sf, shift = cfg.vae_scaling_factor, cfg.vae_shift_factor
    origin = int(spec.get("sampler_epoch_origin", 0))
    step_num = start
    metrics_f = (run / "train.jsonl").open("a", buffering=1, encoding="utf-8")
    io_pool = ThreadPoolExecutor(max_workers=8)
    milestones = {103000, cfg_arm.stop}
    begun = time.monotonic()

    def _load_ink(iid: int):
        with Image.open(img_paths[int(iid)]) as im:
            arr = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        return 1.0 - torch.from_numpy(arr)

    while step_num < cfg_arm.stop:
        epoch = (step_num - origin) // args.epoch_steps
        offset = ((step_num - origin) % args.epoch_steps) * cfg.batch
        gen = torch.Generator().manual_seed(int(spec.get("sampler_seed", cfg.seed)) + epoch)
        from tools.style_matrix.runtime.train import OffsetSampler
        batches = DataLoader(
            dataset, batch_size=cfg.batch, sampler=OffsetSampler(sampler, epoch, offset),
            num_workers=cfg.workers, pin_memory=True, drop_last=True, generator=gen,
        )
        for batch in batches:
            if step_num >= cfg_arm.stop:
                break
            z = batch["latent"].cuda(non_blocking=True).float().to(memory_format=torch.channels_last)
            clean = batch["std_soft"].cuda(non_blocking=True).float()
            if batch["std_soft"].dtype == torch.uint8:
                clean = clean / 255.0
            if clean.ndim == 3:
                clean = clean[:, None]
            w = batch["y_callig_raw"].cuda(non_blocking=True)
            s = batch["y_script"].cuda(non_blocking=True)
            ids = batch["img_id"].tolist()

            t = process.sample_t(len(z), z.device)
            noise = torch.randn_like(z)
            base = getattr(raw, "backbone", raw)
            all_drop = torch.rand(len(z), device=z.device) < base.drop_all
            wd = all_drop | (torch.rand(len(z), device=z.device) < raw.drop_writer)
            sd = all_drop | (torch.rand(len(z), device=z.device) < base.drop_script)
            w_in = torch.where(wd, raw.num_writers, w)
            s_in = torch.where(sd, raw.num_scripts, s)

            # Subsample low/mid-noise indices globally across the batch (unbiased Monte Carlo cap).
            global_low = ((t >= cfg_arm.ortho_t_min) & (t <= cfg_arm.ortho_t_max)).nonzero(as_tuple=False).squeeze(1)
            if len(global_low) > cfg_arm.ortho_max_samples_per_step > 0:
                perm = torch.randperm(len(global_low), device=z.device)[:cfg_arm.ortho_max_samples_per_step]
                global_low = global_low[perm]
            selected_low = torch.zeros(len(z), dtype=torch.bool, device=z.device)
            if len(global_low):
                selected_low[global_low] = True
            selected_idx = selected_low.nonzero(as_tuple=False).squeeze(1).tolist()
            gt_ink_future = io_pool.submit(lambda req_ids: list(io_pool.map(_load_ink, req_ids)),
                                           [ids[i] for i in selected_idx]) if selected_idx else None
            gt_lookup = {}

            opt.zero_grad(set_to_none=True)
            micro = min(cfg.microbatch or cfg.batch, cfg_arm.ortho_microbatch)
            fm_acc, low_cnt = [], 0
            aes_stats = {}
            for begin in range(0, len(z), micro):
                part = slice(begin, begin + micro)
                t_mb = t[part]
                low_mask = selected_low[part]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    terms = process.training_losses(
                        forward, z[part], t_mb,
                        dict(g=clean[part], y_callig=w_in[part], y_script=s_in[part], condition_dropped=True),
                        noise=noise[part], return_pred_xstart=bool(low_mask.any()),
                    )
                    loss_mb = terms["loss"].sum() / len(z)

                if low_mask.any():
                    if gt_ink_future is not None and not gt_lookup:
                        loaded = gt_ink_future.result()
                        gt_lookup = {idx_g: ten for idx_g, ten in zip(selected_idx, loaded)}
                    low_cnt += int(low_mask.sum().item())
                    z0_low = terms["pred_xstart"][low_mask]
                    z_low = z[part][low_mask]
                    n_low = noise[part][low_mask]
                    t_low = t_mb[low_mask]
                    x_t_low = process._interp(z_low, n_low, t_low)
                    local_pos = torch.nonzero(low_mask, as_tuple=False).squeeze(1).tolist()
                    gt_ink = torch.stack([gt_lookup[begin + j] for j in local_pos]).unsqueeze(1).cuda(non_blocking=True)
                    g_out, aes_stats = compute_mass_ortho_latent_grad(
                        z0_low, x_t_low, z_low, n_low, t_low, gt_ink, vae, sf, shift,
                        swd_weight=cfg_arm.ortho_swd_weight,
                        coh_weight=cfg_arm.ortho_coh_weight,
                        crisp_weight=cfg_arm.ortho_crisp_weight,
                        max_norm_ratio=cfg_arm.ortho_max_norm_ratio,
                        vae_chunk=cfg_arm.ortho_vae_chunk,
                    )
                    scale_sel = len(z) / max(1, len(selected_idx))
                    proxy = (z0_low.float() * g_out).sum() * (cfg_arm.ortho_weight * scale_sel / len(z))
                    (loss_mb + proxy).backward()
                else:
                    loss_mb.backward()
                fm_acc.append(loss_mb.detach())

            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            step_num += 1
            update_ema(ema, raw, 0.999)
            if step_num % 10 == 0 or step_num == start + 1:
                torch.cuda.synchronize()
                rec = dict(
                    step=step_num, fm=float(torch.stack(fm_acc).sum()),
                    grad_norm=float(norm), low_t_count=low_cnt,
                    steps_per_s=(step_num - start) / max(time.monotonic() - begun, 1e-6),
                    **aes_stats,
                )
                metrics_f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
            if step_num in milestones and step_num < cfg_arm.stop:
                ckpt_m = run / "checkpoints" / f"{step_num:07d}.pt"
                ckpt_m.parent.mkdir(parents=True, exist_ok=True)
                ck_m = build_checkpoint(raw, opt, ema, scheduler, args, step_num, None)
                ck_m["matrix_identity"] = spec["identity"]
                ck_m["study_identity"] = spec["identity"]
                WRITER.submit(ck_m, str(ckpt_m))
    io_pool.shutdown(wait=True)

    checkpoint = run / "checkpoints" / f"{step_num:07d}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    ck_out = build_checkpoint(raw, opt, ema, scheduler, args, step_num, None)
    ck_out["matrix_identity"] = spec["identity"]
    ck_out["study_identity"] = spec["identity"]
    WRITER.submit(ck_out, str(checkpoint))
    drain_ckpt(None, strict=True)
    save(run / "completion.json", dict(
        step=step_num, requested=cfg_arm.stop, stopped=False,
        checkpoint=str(checkpoint),
        checkpoint_sha256=json.loads(checkpoint.with_suffix(".pt.done").read_text())["sha256"],
        seconds=time.monotonic() - begun,
    ))
    metrics_f.close()


def run_flow_dpo_arm(cfg_arm: ArmConfig):
    """Run Candidate 3 (Calligraphy Self-Play Flow-DPO) with frozen reference model."""
    spec = json.loads(Path(cfg_arm.spec).read_text(encoding="utf-8"))
    run = Path(cfg_arm.run)
    run.mkdir(parents=True, exist_ok=True)
    raw, cfg, _ = construct(spec, initialize_source=False)
    ck = torch.load(cfg_arm.resume, map_location="cpu", weights_only=False)
    raw.load_state_dict(ck["delta"], strict=True)
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    ema.load_state_dict(ck["ema"], strict=True)
    ref_model = copy.deepcopy(raw).eval().requires_grad_(False)

    opt = optimizer(raw, cfg)
    opt.load_state_dict(ck["opt"])
    start = int(ck["train_steps"])
    restart = spec["schedule_restart"]
    scheduler = build_restart_scheduler(
        opt, start_step=restart["origin"], horizon=restart["horizon"],
        warmup_steps=restart["warmup"], peak_scale=restart["peak_scale"], min_lr_ratio=cfg.min_lr_ratio,
    )
    scheduler.last_epoch = start

    store = StdSoftGlyphStore(cfg.std_soft_root, is_train=False, strict=False,
                              preload=False, eval_sigma=cfg.std_soft_eval_sigma)
    dpo_ds = FlowDPOPairDataset(Path(cfg_arm.dpo_manifest), std_store=store)
    loader = DataLoader(dpo_ds, batch_size=min(cfg.batch, len(dpo_ds)), shuffle=True, drop_last=False)

    trainable = [p for p in raw.parameters() if p.requires_grad]
    raw.train()
    step_num = start
    begun = time.monotonic()
    metrics_f = (run / "train.jsonl").open("a", buffering=1, encoding="utf-8")

    while step_num < cfg_arm.stop:
        for batch in loader:
            if step_num >= cfg_arm.stop:
                break
            zw = batch["z_w"].cuda().float().to(memory_format=torch.channels_last)
            zl = batch["z_l"].cuda().float().to(memory_format=torch.channels_last)
            g = batch["glyph"].cuda().float()
            w = batch["writer"].cuda()
            s = batch["script"].cuda()

            t = cfg_arm.dpo_t_min + (cfg_arm.dpo_t_max - cfg_arm.dpo_t_min) * torch.rand(len(zw), device=zw.device)
            noise = torch.randn_like(zw)
            tb = t.reshape(-1, 1, 1, 1)
            zt_w = (1.0 - tb) * zw + tb * noise
            zt_l = (1.0 - tb) * zl + tb * noise
            u_w, u_l = noise - zw, noise - zl

            opt.zero_grad(set_to_none=True)
            micro = cfg.microbatch or len(zw)
            stats_acc = []
            for begin in range(0, len(zw), micro):
                part = slice(begin, begin + micro)
                kw = dict(g=g[part], y_callig=w[part], y_script=s[part], condition_dropped=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    vr_w = ref_model(zt_w[part], t[part] * 1000.0, **kw)
                    vr_l = ref_model(zt_l[part], t[part] * 1000.0, **kw)
                    if isinstance(vr_w, tuple):
                        vr_w = vr_w[0]
                    if isinstance(vr_l, tuple):
                        vr_l = vr_l[0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vt_w = raw(zt_w[part], t[part] * 1000.0, **kw)
                    vt_l = raw(zt_l[part], t[part] * 1000.0, **kw)
                    if isinstance(vt_w, tuple):
                        vt_w = vt_w[0]
                    if isinstance(vt_l, tuple):
                        vt_l = vt_l[0]
                loss, st = flow_dpo_loss(
                    vt_w[:, :4], vr_w[:, :4], u_w[part],
                    vt_l[:, :4], vr_l[:, :4], u_l[part],
                    beta=cfg_arm.dpo_beta, sft_weight=cfg_arm.dpo_sft_weight,
                )
                (loss * (len(zw[part]) / len(zw))).backward()
                stats_acc.append(st)

            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            step_num += 1
            update_ema(ema, raw, 0.999)
            if step_num % 10 == 0 or step_num == start + 1:
                torch.cuda.synchronize()
                rec = dict(step=step_num, grad_norm=float(norm), **{
                    k: float(np.mean([x[k] for x in stats_acc])) for k in stats_acc[0]
                })
                metrics_f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)

    args = runtime.training_args(cfg, run)
    args.matrix_identity = spec["identity"]
    checkpoint = run / "checkpoints" / f"{step_num:07d}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    ck_out = build_checkpoint(raw, opt, ema, scheduler, args, step_num, None)
    ck_out["matrix_identity"] = spec["identity"]
    ck_out["study_identity"] = spec["identity"]
    WRITER.submit(ck_out, str(checkpoint))
    drain_ckpt(None, strict=True)
    save(run / "completion.json", dict(
        step=step_num, requested=cfg_arm.stop, stopped=False,
        checkpoint=str(checkpoint),
        checkpoint_sha256=json.loads(checkpoint.with_suffix(".pt.done").read_text())["sha256"],
        seconds=time.monotonic() - begun,
    ))
    metrics_f.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    cfg_arm = ArmConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    if args.resume:
        cfg_arm = replace(cfg_arm, resume=args.resume)
    if cfg_arm.arm_kind in ("std_envelope", "std_envelope_pair"):
        run_std_envelope_arm(cfg_arm)
    elif cfg_arm.arm_kind == "mass_ortho":
        run_mass_ortho_arm(cfg_arm)
    elif cfg_arm.arm_kind == "flow_dpo":
        run_flow_dpo_arm(cfg_arm)
    else:
        raise ValueError(f"Unsupported arm_kind: {cfg_arm.arm_kind}")


if __name__ == "__main__":
    main()
