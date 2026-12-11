"""Low-noise PatchGAN + LPIPS sharpening post-training on clean 57k data (resumed from pair110, ema_decay=0.995)."""
import argparse
import copy
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.train.ckpt import WRITER, build_checkpoint, drain_ckpt, restore_rng
from src.train.ema import update_ema
from src.train.step import build_restart_scheduler
from src.unet.io import diffusion
from tools.posttrain_1203.supervision.datasets import WeightedPairEpochSampler
from tools.posttrain_1203.supervision.losses import decoded_to_ink, std_envelope_weights
from tools.posttrain_1205_special.sharp_losses import ReferenceBank
from tools.style_matrix.runtime import train as runtime
from tools.style_matrix.runtime.common import construct, optimizer, save
from tools.style_matrix.runtime.train import OffsetSampler
from tools.style_matrix.velocity_pair import PairBudget


class LocalPatchDiscriminator(nn.Module):
    """Lightweight 38x38 receptive-field spectral-norm PatchGAN (~0.37M params) over grayscale ink."""

    def __init__(self, base_ch: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, base_ch, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 4, 1, kernel_size=3, stride=1, padding=1)),
        )

    def forward(self, ink01: torch.Tensor) -> torch.Tensor:
        # Map ink in [0, 1] -> [-1, 1] so background is -1 and solid ink stroke is +1.
        return self.net(ink01 * 2.0 - 1.0)


def _select_low_t_indices(
    ids: list[int],
    t_cpu: list[float],
    wd_cpu: list[bool],
    special_ids: set[int],
    t_min: float,
    t_max: float,
    aux_count: int,
) -> list[int]:
    """Select unbiased low-noise indices in [t_min, t_max], balancing specialized and general clean slots."""
    spec_cand = [i for i, iid in enumerate(ids) if not wd_cpu[i] and t_min <= t_cpu[i] <= t_max and iid in special_ids]
    gen_cand = [i for i, iid in enumerate(ids) if not wd_cpu[i] and t_min <= t_cpu[i] <= t_max and iid not in special_ids]
    half = aux_count // 2
    chosen: list[int] = []
    if spec_cand:
        perm = torch.randperm(len(spec_cand))[:half].tolist()
        chosen.extend(spec_cand[k] for k in perm)
    need_gen = aux_count - len(chosen)
    if gen_cand and need_gen > 0:
        perm = torch.randperm(len(gen_cand))[:need_gen].tolist()
        chosen.extend(gen_cand[k] for k in perm)
    if len(chosen) < aux_count and len(spec_cand) > half:
        extra_spec = [i for i in spec_cand if i not in set(chosen)]
        perm = torch.randperm(len(extra_spec))[: (aux_count - len(chosen))].tolist()
        chosen.extend(extra_spec[k] for k in perm)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default="/root/Workspace/DiT/assets/flux-full/posttrain_1205/std_envelope_pair_spec.json")
    parser.add_argument("--resume", default="/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt")
    parser.add_argument("--data-csv", default="/root/Workspace/DiT/assets/flux-full/clean_v2_57k/train.csv")
    parser.add_argument("--latents-dir", default="/root/Workspace/DiT/assets/flux-full/clean_v2_57k/latents")
    parser.add_argument("--run", default="/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_patchgan_lpips_clean57k")
    parser.add_argument("--stop", type=int, default=115000)
    parser.add_argument("--horizon", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--peak-scale", type=float, default=0.35)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--std-alpha", type=float, default=1.5)
    parser.add_argument("--std-sigma", type=float, default=2.5)
    parser.add_argument("--pair-fraction", type=float, default=0.25)
    parser.add_argument("--pair-grad-ratio", type=float, default=0.25)
    parser.add_argument("--t-min", type=float, default=0.02)
    parser.add_argument("--t-max", type=float, default=0.35)
    parser.add_argument("--aux-count", type=int, default=8)
    parser.add_argument("--lpips-weight", type=float, default=0.15)
    parser.add_argument("--adv-weight", type=float, default=0.03)
    parser.add_argument("--adv-warmup", type=int, default=200)
    parser.add_argument("--overink-weight", type=float, default=0.05)
    parser.add_argument("--d-lr", type=float, default=1e-4)
    parser.add_argument("--micro", type=int, default=128)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--milestones", type=int, nargs="*", default=[112500, 115000])
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    from diffusers import AutoencoderKL
    import lpips

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    spec["config"].update(
        data_csv=str(args.data_csv),
        latent_shards_dir=str(args.latents_dir),
        output=str(run),
        max_steps=int(args.stop),
        lr_decay_steps=int(args.stop),
        pair_fraction=float(args.pair_fraction),
        ckpt_every=int(args.ckpt_every),
        eval_every=int(args.ckpt_every),
        ema_decay=float(args.ema_decay),
    )
    spec["velocity_pair_weight"] = 1.0
    spec["velocity_pair_gradient_ratio"] = float(args.pair_grad_ratio)
    spec["ema_decay"] = float(args.ema_decay)

    raw, cfg, _ = construct(spec, initialize_source=False)
    ck = torch.load(args.resume, map_location="cpu", weights_only=False)
    raw.load_state_dict(ck["delta"], strict=True)
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    ema.load_state_dict(ck["ema"], strict=True)

    opt = optimizer(raw, cfg)
    opt.load_state_dict(ck["opt"])
    start = int(ck["train_steps"])
    restart = {"origin": start, "horizon": int(args.horizon), "warmup": int(args.warmup), "peak_scale": float(args.peak_scale)}
    spec["schedule_restart"] = restart
    spec["identity"] = {
        "study": "top8_flux_full_posttrain_4090_patchgan_lpips_20261206",
        "arm": "patchgan_lpips_clean57k",
        "resume_checkpoint": str(args.resume),
        "data_csv": str(args.data_csv),
        "latents_dir": str(args.latents_dir),
        "stop": int(args.stop),
        "ema_decay": float(args.ema_decay),
        "supervision": vars(args),
    }

    scheduler = build_restart_scheduler(
        opt,
        start_step=restart["origin"],
        horizon=restart["horizon"],
        warmup_steps=restart["warmup"],
        peak_scale=restart["peak_scale"],
        min_lr_ratio=cfg.min_lr_ratio,
    )
    scheduler.last_epoch = start
    for group, lambd in zip(opt.param_groups, scheduler.lr_lambdas):
        group["lr"] = group["initial_lr"] * lambd(start)

    train_args = runtime.training_args(cfg, run)
    train_args.epoch_steps = int(spec.get("sampler_epoch_steps", 1000))
    train_args.ckpt_every = train_args.epoch_steps
    train_args.matrix_identity = spec["identity"]

    args_no_pair = copy.copy(train_args)
    args_no_pair.pair_fraction = 0.0
    dataset, _, _, _, _ = runtime.loader(replace(cfg, pair_fraction=0.0), args_no_pair, None, start)
    sampler = WeightedPairEpochSampler(
        dataset.samples, cfg.batch, cfg.seed, pair_fraction=cfg.pair_fraction, epoch_steps=train_args.epoch_steps
    )
    with open(cfg.data_csv, encoding="utf-8-sig") as f:
        pair_rows = {int(r["img_id"]): r for r in csv.DictReader(f)}
    special_ids = {
        int(r["img_id"]) for r in dataset.samples
        if (r["calligrapher"], r["script"]) in {("宋徽宗", "楷"), ("怀素", "草")}
    }

    ref_bank = ReferenceBank(pair_rows, max_items=8192, workers=8)
    vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True)
    vae.float().cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    perceptual = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)

    disc = LocalPatchDiscriminator(base_ch=48).cuda()
    opt_d = torch.optim.Adam(disc.parameters(), lr=float(args.d_lr), betas=(0.0, 0.99))
    d_params = sum(p.numel() for p in disc.parameters())
    print(f"[patchgan] LocalPatchDiscriminator params={d_params:,} special_ids={len(special_ids)} ema_decay={args.ema_decay}", flush=True)

    process = diffusion(cfg)
    save(run / "resolved_spec.json", spec)
    save(run / "resolved_config.json", spec["config"])
    save(run / "identity.json", spec["identity"])
    assert restore_rng(ck["rng"])

    raw.train()
    forward = torch.compile(raw, mode="default") if cfg.compile else raw
    trainable = [p for p in raw.parameters() if p.requires_grad]
    sf, shift = cfg.vae_scaling_factor, cfg.vae_shift_factor
    origin = int(spec.get("sampler_epoch_origin", 0))
    step_num = start
    milestones = set(int(m) for m in args.milestones)
    pair_budget = PairBudget(target=float(args.pair_grad_ratio))
    metrics_f = (run / "train.jsonl").open("a", buffering=1, encoding="utf-8")
    begun = time.monotonic()

    try:
        while step_num < args.stop:
            epoch = (step_num - origin) // train_args.epoch_steps
            offset = ((step_num - origin) % train_args.epoch_steps) * cfg.batch
            gen = torch.Generator().manual_seed(int(spec.get("sampler_seed", cfg.seed)) + epoch)
            batches = DataLoader(
                dataset,
                batch_size=cfg.batch,
                sampler=OffsetSampler(sampler, epoch, offset),
                num_workers=cfg.workers,
                pin_memory=True,
                drop_last=True,
                generator=gen,
            )
            for batch in batches:
                if step_num >= args.stop:
                    break
                z = batch["latent"].cuda(non_blocking=True).float().to(memory_format=torch.channels_last)
                clean = batch["std_soft"].cuda(non_blocking=True).float()
                if batch["std_soft"].dtype == torch.uint8:
                    clean = clean / 255.0
                if clean.ndim == 3:
                    clean = clean[:, None]
                w = batch["y_callig_raw"].cuda(non_blocking=True)
                s = batch["y_script"].cuda(non_blocking=True)
                ids = [int(x) for x in batch["img_id"].tolist()]

                t = process.sample_t(len(z), z.device)
                noise = torch.randn_like(z)
                base = getattr(raw, "backbone", raw)
                all_drop = torch.rand(len(z), device=z.device) < base.drop_all
                wd = all_drop | (torch.rand(len(z), device=z.device) < raw.drop_writer)
                sd = all_drop | (torch.rand(len(z), device=z.device) < base.drop_script)
                w_in = torch.where(wd, raw.num_writers, w)
                s_in = torch.where(sd, raw.num_scripts, s)

                sel_indices = _select_low_t_indices(
                    ids, t.tolist(), wd.tolist(), special_ids, args.t_min, args.t_max, args.aux_count
                )
                sel_set = set(sel_indices)
                sel_total = max(1, len(sel_indices))
                adv_ramp = min(1.0, max(0.0, (step_num - start) / float(max(1, args.adv_warmup))))
                eff_adv_w = float(args.adv_weight) * adv_ramp

                opt.zero_grad(set_to_none=True)
                micro = min(cfg.microbatch or cfg.batch, args.micro)
                fm_acc = []
                lpips_acc = 0.0
                g_adv_acc = 0.0
                overink_acc = 0.0
                soft_ink_acc = 0.0
                fake_inks_for_d = []
                real_inks_for_d = []

                for p in disc.parameters():
                    p.requires_grad_(False)

                for begin in range(0, len(z), micro):
                    part = slice(begin, begin + micro)
                    stop_i = min(len(z), begin + micro)
                    mb_sel = [idx - begin for idx in range(begin, stop_i) if idx in sel_set]
                    need_x0 = bool(mb_sel)

                    w_env = std_envelope_weights(
                        clean[part], alpha=args.std_alpha, sigma=args.std_sigma, target_size=z.shape[-1]
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        terms = process.training_losses(
                            forward,
                            z[part],
                            t[part],
                            dict(g=clean[part], y_callig=w_in[part], y_script=s_in[part], condition_dropped=True),
                            noise=noise[part],
                            return_pred_xstart=need_x0,
                            spatial_weights=w_env,
                        )
                        loss_mb = terms["loss"].sum() / len(z)
                    fm_acc.append(loss_mb.detach())

                    if mb_sel:
                        pos_t = torch.tensor(mb_sel, device=z.device, dtype=torch.long)
                        x0_aux = terms["pred_xstart"][pos_t].float()
                        dec_rgb = vae.decode(x0_aux / sf + shift).sample
                        ink_pred = decoded_to_ink(dec_rgb)

                        req_ids = [ids[begin + p] for p in mb_sel]
                        rgb_ref, ink_ref = ref_bank.get_many(req_ids)
                        rgb_ref = rgb_ref.cuda(non_blocking=True)
                        ink_ref = ink_ref.cuda(non_blocking=True)

                        mb_weight = len(mb_sel) / float(sel_total)
                        l_lp = perceptual(dec_rgb.clamp(-1.0, 1.0), rgb_ref).mean()
                        l_adv = -disc(ink_pred).mean()
                        l_over = F.relu(ink_pred.mean(dim=(1, 2, 3)) - 1.05 * ink_ref.mean(dim=(1, 2, 3))).square().mean()

                        aux_loss = (
                            float(args.lpips_weight) * l_lp
                            + eff_adv_w * l_adv
                            + float(args.overink_weight) * l_over
                        ) * mb_weight
                        (loss_mb + aux_loss).backward()

                        lpips_acc += float(l_lp.detach()) * mb_weight
                        g_adv_acc += float(l_adv.detach()) * mb_weight
                        overink_acc += float(l_over.detach()) * mb_weight
                        soft_ink_acc += float((ink_pred.detach().mean() / ink_ref.mean().clamp_min(1e-6))) * mb_weight
                        fake_inks_for_d.append(ink_pred.detach())
                        real_inks_for_d.append(ink_ref.detach())
                    else:
                        loss_mb.backward()

                pair_loss = pair_budget.backward(
                    forward, z, clean, w, s, batch, pair_rows, cfg.pair_fraction, micro, step_num
                )
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                opt.step()
                scheduler.step()

                d_loss_val = 0.0
                d_real_score = 0.0
                d_fake_score = 0.0
                if fake_inks_for_d:
                    for p in disc.parameters():
                        p.requires_grad_(True)
                    opt_d.zero_grad(set_to_none=True)
                    real_d = torch.cat(real_inks_for_d, dim=0)
                    fake_d = torch.cat(fake_inks_for_d, dim=0)
                    logits_real = disc(real_d)
                    logits_fake = disc(fake_d)
                    d_loss = 0.5 * (F.relu(1.0 - logits_real).mean() + F.relu(1.0 + logits_fake).mean())
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0, error_if_nonfinite=True)
                    opt_d.step()
                    d_loss_val = float(d_loss.detach())
                    d_real_score = float(logits_real.detach().mean())
                    d_fake_score = float(logits_fake.detach().mean())

                step_num += 1
                update_ema(ema, raw, float(args.ema_decay))

                if step_num % args.log_every == 0 or step_num == start + 1:
                    torch.cuda.synchronize()
                    rec = {
                        "step": step_num,
                        "fm": float(torch.stack(fm_acc).sum()),
                        "velocity_pair": float(pair_loss),
                        "grad_norm": float(norm),
                        "lr": float(opt.param_groups[0]["lr"]),
                        "aux_n": len(sel_indices),
                        "lpips": lpips_acc,
                        "g_adv": g_adv_acc,
                        "d_loss": d_loss_val,
                        "d_real": d_real_score,
                        "d_fake": d_fake_score,
                        "adv_ramp": adv_ramp,
                        "soft_ink": soft_ink_acc,
                        "overink": overink_acc,
                        "steps_per_s": (step_num - start) / max(time.monotonic() - begun, 1e-6),
                        "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
                    }
                    metrics_f.write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)

                if step_num in milestones and step_num < args.stop:
                    ckpt_m = run / "checkpoints" / f"{step_num:07d}.pt"
                    ckpt_m.parent.mkdir(parents=True, exist_ok=True)
                    ck_m = build_checkpoint(raw, opt, ema, scheduler, train_args, step_num, None)
                    ck_m["matrix_identity"] = spec["identity"]
                    ck_m["study_identity"] = spec["identity"]
                    ck_m["velocity_pair_calibration"] = pair_budget.state
                    WRITER.submit(ck_m, str(ckpt_m))
                    torch.save({"step": step_num, "disc": disc.state_dict(), "opt_d": opt_d.state_dict()}, run / f"disc_{step_num:07d}.pt")

        checkpoint = run / "checkpoints" / f"{step_num:07d}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        ck_out = build_checkpoint(raw, opt, ema, scheduler, train_args, step_num, None)
        ck_out["matrix_identity"] = spec["identity"]
        ck_out["study_identity"] = spec["identity"]
        ck_out["velocity_pair_calibration"] = pair_budget.state
        WRITER.submit(ck_out, str(checkpoint))
        torch.save({"step": step_num, "disc": disc.state_dict(), "opt_d": opt_d.state_dict()}, run / f"disc_{step_num:07d}.pt")
        drain_ckpt(None, strict=True)
        save(
            run / "completion.json",
            {
                "step": step_num,
                "requested": args.stop,
                "stopped": False,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": json.loads(checkpoint.with_suffix(".pt.done").read_text())["sha256"],
                "seconds": time.monotonic() - begun,
            },
        )
    finally:
        metrics_f.close()
        ref_bank.close()


if __name__ == "__main__":
    main()
