"""Specialized post-training on 57k v2 Clean+Prov dataset for Huizong Kai and Huaisu Cursive.

Resumes from pair110 (std_envelope_pair @ 110k), preserves:
  - Input-only STD soft-envelope weighting W(G) on FM loss
  - 25% cross-writer same-(character, script) Delta-v alignment (PairBudget)
  - Slot-rebalanced sampling: 12.5% 宋徽宗/楷 + 12.5% 怀素/草 + 75% 7-slot replay
  - Mass-neutral PCGrad latent supervision for 宋徽宗/楷 (slender continuity/tip/width)
    and 怀素/草 (Radon+Gabor SWD rhythm + tangential flow + outside speckle suppression)
"""
import argparse
import copy
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.train.ckpt import WRITER, build_checkpoint, drain_ckpt, restore_rng
from src.train.ema import update_ema
from src.train.step import build_restart_scheduler
from src.unet.io import diffusion
from tools.posttrain_1203.supervision.datasets import WeightedPairEpochSampler
from tools.posttrain_1203.supervision.losses import (
    decoded_to_ink,
    project_mass_neutral_pcgrad,
    std_envelope_weights,
)
from tools.posttrain_1205_special.losses import (
    StaticGuide,
    build_batched_static_guide,
    cursive_losses,
    huizong_kai_losses,
)
from tools.style_matrix.runtime import train as runtime
from tools.style_matrix.runtime.common import construct, optimizer, save
from tools.style_matrix.runtime.train import OffsetSampler
from tools.style_matrix.velocity_pair import PairBudget


def _subset_guide(g: StaticGuide, ref: torch.Tensor, ridge: torch.Tensor) -> StaticGuide:
    return build_batched_static_guide(ref, ridge)


def load_special_reference_bank(samples: list[dict]) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], set[int], set[int]]:
    """Precompute uint8 ink and ridge tensors in RAM once for Huizong Kai and Huaisu Cao."""
    targets = []
    kai_ids: set[int] = set()
    cao_ids: set[int] = set()
    for r in samples:
        key = (r["calligrapher"], r["script"])
        iid = int(r["img_id"])
        if key == ("宋徽宗", "楷"):
            kai_ids.add(iid)
            targets.append((iid, r["image_path"]))
        elif key == ("怀素", "草"):
            cao_ids.add(iid)
            targets.append((iid, r["image_path"]))

    def _build_one(item: tuple[int, str]):
        iid, path = item
        with Image.open(path) as im:
            arr = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.uint8)
        ink_u8 = (255 - arr).astype(np.uint8)
        binary_u8 = (ink_u8 > 63).astype(np.uint8)
        dist = cv2.distanceTransform(binary_u8, cv2.DIST_L2, 5)
        ridge_u8 = ((dist > 0.0) & (dist <= 3.0)).astype(np.uint8)
        return iid, (torch.from_numpy(ink_u8), torch.from_numpy(ridge_u8))

    bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for iid, pair in pool.map(_build_one, targets):
            bank[iid] = pair
    return bank, kai_ids, cao_ids


def compute_special_latent_grad(
    z0_hat: torch.Tensor,
    x_t: torch.Tensor,
    z0_gt: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    ref_ink: torch.Tensor,
    ridge_mask: torch.Tensor,
    kind: str,
    vae,
    sf: float,
    shift: float,
    max_norm_ratio: float = 0.25,
    vae_chunk: int = 8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute mass-neutral PCGrad latent gradient for Huizong Kai or Huaisu Cao subset."""
    M = z0_hat.shape[0]
    g_out_chunks = []
    acc: dict[str, float] = {}
    for start in range(0, M, max(1, int(vae_chunk))):
        end = min(M, start + max(1, int(vae_chunk)))
        weight_chunk = (end - start) / float(M)
        z0_det = z0_hat[start:end].detach().float().requires_grad_(True)
        v_pred_det = (x_t[start:end].float() - z0_det) / t[start:end].reshape(-1, 1, 1, 1).float().clamp_min(1e-4)
        fm_det = F.mse_loss(v_pred_det, (noise[start:end] - z0_gt[start:end]).float())
        g_fm_z0 = torch.autograd.grad(fm_det, z0_det, retain_graph=True)[0]

        dec_det = vae.decode(z0_det / sf + shift).sample
        ink_pred = decoded_to_ink(dec_det)
        g_mass_z0 = torch.autograd.grad(ink_pred.sum(), z0_det, retain_graph=True)[0]

        guide = build_batched_static_guide(ref_ink[start:end], ridge_mask[start:end])
        if kind == "kai":
            l_struct, l_width = huizong_kai_losses(ink_pred, guide)
            l_spec = l_struct + 0.5 * l_width
            chunk_stats = {
                "hz_struct": float(l_struct.detach()),
                "hz_width": float(l_width.detach()),
                "hz_ink": float(ink_pred.detach().mean()),
            }
        else:
            l_rhythm, l_flow, l_speckle = cursive_losses(ink_pred, guide)
            l_spec = l_rhythm + 0.5 * l_flow + 0.5 * l_speckle
            chunk_stats = {
                "cur_rhythm": float(l_rhythm.detach()),
                "cur_flow": float(l_flow.detach()),
                "cur_speckle": float(l_speckle.detach()),
                "cur_ink": float(ink_pred.detach().mean()),
            }

        g_spec_z0 = torch.autograd.grad(l_spec * weight_chunk, z0_det)[0]
        g_out_chunk = project_mass_neutral_pcgrad(
            g_spec_z0, g_mass_z0, g_fm_z0, max_norm_ratio=max_norm_ratio
        )
        g_out_chunks.append(g_out_chunk.detach())
        for k, v in chunk_stats.items():
            acc[k] = acc.get(k, 0.0) + v * weight_chunk
        del z0_det, v_pred_det, fm_det, g_fm_z0, dec_det, ink_pred, g_mass_z0, guide, l_spec, g_spec_z0, g_out_chunk

    return torch.cat(g_out_chunks, dim=0), acc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default="/root/Workspace/DiT/assets/flux-full/posttrain_1205/std_envelope_pair_spec.json")
    parser.add_argument("--resume", default="/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt")
    parser.add_argument("--data-csv", default="/root/Workspace/DiT/assets/flux-full/clean_v2_57k/train.csv")
    parser.add_argument("--latents-dir", default="/root/Workspace/DiT/assets/flux-full/clean_v2_57k/latents")
    parser.add_argument("--run", default="/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_clean57k_hz_cur")
    parser.add_argument("--stop", type=int, default=115000)
    parser.add_argument("--horizon", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--peak-scale", type=float, default=0.35)
    parser.add_argument("--std-alpha", type=float, default=1.5)
    parser.add_argument("--std-sigma", type=float, default=2.5)
    parser.add_argument("--pair-fraction", type=float, default=0.25)
    parser.add_argument("--pair-grad-ratio", type=float, default=0.25)
    parser.add_argument("--t-min", type=float, default=0.15)
    parser.add_argument("--t-max", type=float, default=0.55)
    parser.add_argument("--cap-kai", type=int, default=8)
    parser.add_argument("--cap-cao", type=int, default=8)
    parser.add_argument("--spec-weight", type=float, default=1.0)
    parser.add_argument("--max-norm-ratio", type=float, default=0.25)
    parser.add_argument("--micro", type=int, default=128)
    parser.add_argument("--vae-chunk", type=int, default=8)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--milestones", type=int, nargs="*", default=[112500, 115000])
    parser.add_argument("--log-every", type=int, default=10)
    args_cli = parser.parse_args()

    from diffusers import AutoencoderKL

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    spec = json.loads(Path(args_cli.spec).read_text(encoding="utf-8"))
    run = Path(args_cli.run)
    run.mkdir(parents=True, exist_ok=True)
    spec["config"]["data_csv"] = str(args_cli.data_csv)
    spec["config"]["latent_shards_dir"] = str(args_cli.latents_dir)
    spec["config"]["output"] = str(run)
    spec["config"]["max_steps"] = int(args_cli.stop)
    spec["config"]["lr_decay_steps"] = int(args_cli.stop)
    spec["config"]["pair_fraction"] = float(args_cli.pair_fraction)
    spec["config"]["ckpt_every"] = int(args_cli.ckpt_every)
    spec["config"]["eval_every"] = int(args_cli.ckpt_every)
    spec["schedule_restart"] = {
        "origin": 110000,
        "horizon": int(args_cli.horizon),
        "warmup": int(args_cli.warmup),
        "peak_scale": float(args_cli.peak_scale),
    }
    spec["velocity_pair_weight"] = 1.0
    spec["velocity_pair_gradient_ratio"] = float(args_cli.pair_grad_ratio)
    spec["identity"] = {
        "study": "top8_flux_full_posttrain_4090_clean57k_special_20261205",
        "arm": "clean57k_hz_cur",
        "resume_checkpoint": str(args_cli.resume),
        "data_csv": str(args_cli.data_csv),
        "latents_dir": str(args_cli.latents_dir),
        "stop": int(args_cli.stop),
        "supervision": vars(args_cli),
    }

    raw, cfg, _ = construct(spec, initialize_source=False)
    ck = torch.load(args_cli.resume, map_location="cpu", weights_only=False)
    raw.load_state_dict(ck["delta"], strict=True)
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    ema.load_state_dict(ck["ema"], strict=True)

    opt = optimizer(raw, cfg)
    opt.load_state_dict(ck["opt"])
    start = int(ck["train_steps"])
    restart = spec["schedule_restart"]
    scheduler = build_restart_scheduler(
        opt,
        start_step=restart["origin"],
        horizon=restart["horizon"],
        warmup_steps=restart["warmup"],
        peak_scale=restart["peak_scale"],
        min_lr_ratio=cfg.min_lr_ratio,
    )
    scheduler.last_epoch = start
    if start > restart["origin"] and "scheduler" in ck:
        scheduler.load_state_dict(ck["scheduler"])

    train_args = runtime.training_args(cfg, run)
    train_args.epoch_steps = int(spec.get("sampler_epoch_steps", 1000))
    train_args.ckpt_every = train_args.epoch_steps
    train_args.matrix_identity = spec["identity"]

    args_no_pair = copy.copy(train_args)
    args_no_pair.pair_fraction = 0.0
    dataset, _, _, _, _ = runtime.loader(replace(cfg, pair_fraction=0.0), args_no_pair, None, start)
    sampler = WeightedPairEpochSampler(
        dataset.samples,
        cfg.batch,
        cfg.seed,
        pair_fraction=cfg.pair_fraction,
        epoch_steps=train_args.epoch_steps,
    )
    with open(cfg.data_csv, encoding="utf-8-sig") as f:
        pair_rows = {int(r["img_id"]): r for r in csv.DictReader(f)}

    t_bank0 = time.monotonic()
    ref_bank, kai_ids, cao_ids = load_special_reference_bank(dataset.samples)
    print(
        f"[special-bank] precomputed {len(ref_bank)} refs "
        f"(Huizong/Kai={len(kai_ids)}, Huaisu/Cao={len(cao_ids)}) in {time.monotonic() - t_bank0:.2f}s",
        flush=True,
    )

    vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True)
    vae.float().cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)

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
    milestones = set(int(m) for m in args_cli.milestones)
    pair_budget = PairBudget(target=float(args_cli.pair_grad_ratio))
    metrics_f = (run / "train.jsonl").open("a", buffering=1, encoding="utf-8")
    begun = time.monotonic()

    while step_num < args_cli.stop:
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
            if step_num >= args_cli.stop:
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

            # Pick conditioned low/mid-noise specialized items independently for Kai and Cao
            wd_cpu = wd.tolist()
            t_cpu = t.tolist()
            kai_cand = [i for i, iid in enumerate(ids) if iid in kai_ids and not wd_cpu[i] and args_cli.t_min <= t_cpu[i] <= args_cli.t_max]
            cao_cand = [i for i, iid in enumerate(ids) if iid in cao_ids and not wd_cpu[i] and args_cli.t_min <= t_cpu[i] <= args_cli.t_max]
            if len(kai_cand) > args_cli.cap_kai > 0:
                perm = torch.randperm(len(kai_cand))[:args_cli.cap_kai].tolist()
                kai_sel = {kai_cand[k] for k in perm}
            else:
                kai_sel = set(kai_cand) if args_cli.cap_kai > 0 else set()
            if len(cao_cand) > args_cli.cap_cao > 0:
                perm = torch.randperm(len(cao_cand))[:args_cli.cap_cao].tolist()
                cao_sel = {cao_cand[k] for k in perm}
            else:
                cao_sel = set(cao_cand) if args_cli.cap_cao > 0 else set()
            kai_n = max(1, len(kai_sel))
            cao_n = max(1, len(cao_sel))

            opt.zero_grad(set_to_none=True)
            micro = min(cfg.microbatch or cfg.batch, args_cli.micro)
            fm_acc = []
            spec_stats: dict[str, float] = {}
            kai_cnt_mb_sum = 0
            cao_cnt_mb_sum = 0

            for begin in range(0, len(z), micro):
                part = slice(begin, begin + micro)
                stop_i = min(len(z), begin + micro)
                mb_kai_pos = [idx - begin for idx in range(begin, stop_i) if idx in kai_sel]
                mb_cao_pos = [idx - begin for idx in range(begin, stop_i) if idx in cao_sel]
                need_x0 = bool(mb_kai_pos or mb_cao_pos)

                w_env = std_envelope_weights(
                    clean[part], alpha=args_cli.std_alpha, sigma=args_cli.std_sigma, target_size=z.shape[-1]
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

                if need_x0:
                    x0_mb = terms["pred_xstart"]
                    proxy = x0_mb.new_zeros((), dtype=torch.float32)

                    if mb_kai_pos:
                        kai_cnt_mb_sum += len(mb_kai_pos)
                        pos_t = torch.tensor(mb_kai_pos, device=z.device, dtype=torch.long)
                        z0_k = x0_mb[pos_t]
                        zk_gt = z[part][pos_t]
                        nk = noise[part][pos_t]
                        tk = t[part][pos_t]
                        xk_t = process._interp(zk_gt, nk, tk)
                        ref_k = torch.stack([ref_bank[ids[begin + p]][0] for p in mb_kai_pos]).unsqueeze(1).cuda(non_blocking=True).float() / 255.0
                        rid_k = torch.stack([ref_bank[ids[begin + p]][1] for p in mb_kai_pos]).unsqueeze(1).cuda(non_blocking=True).float()
                        g_k, k_stats = compute_special_latent_grad(
                            z0_k, xk_t, zk_gt, nk, tk, ref_k, rid_k, "kai", vae, sf, shift,
                            max_norm_ratio=args_cli.max_norm_ratio, vae_chunk=args_cli.vae_chunk,
                        )
                        proxy = proxy + (z0_k.float() * g_k).sum() * (args_cli.spec_weight / kai_n)
                        for k, v in k_stats.items():
                            spec_stats[k] = spec_stats.get(k, 0.0) + v * (len(mb_kai_pos) / float(kai_n))

                    if mb_cao_pos:
                        cao_cnt_mb_sum += len(mb_cao_pos)
                        pos_t = torch.tensor(mb_cao_pos, device=z.device, dtype=torch.long)
                        z0_c = x0_mb[pos_t]
                        zc_gt = z[part][pos_t]
                        nc = noise[part][pos_t]
                        tc = t[part][pos_t]
                        xc_t = process._interp(zc_gt, nc, tc)
                        ref_c = torch.stack([ref_bank[ids[begin + p]][0] for p in mb_cao_pos]).unsqueeze(1).cuda(non_blocking=True).float() / 255.0
                        rid_c = torch.stack([ref_bank[ids[begin + p]][1] for p in mb_cao_pos]).unsqueeze(1).cuda(non_blocking=True).float()
                        g_c, c_stats = compute_special_latent_grad(
                            z0_c, xc_t, zc_gt, nc, tc, ref_c, rid_c, "cao", vae, sf, shift,
                            max_norm_ratio=args_cli.max_norm_ratio, vae_chunk=args_cli.vae_chunk,
                        )
                        proxy = proxy + (z0_c.float() * g_c).sum() * (args_cli.spec_weight / cao_n)
                        for k, v in c_stats.items():
                            spec_stats[k] = spec_stats.get(k, 0.0) + v * (len(mb_cao_pos) / float(cao_n))

                    (loss_mb + proxy).backward()
                else:
                    loss_mb.backward()
                fm_acc.append(loss_mb.detach())

            pair_loss = pair_budget.backward(
                forward, z, clean, w, s, batch, pair_rows, cfg.pair_fraction, micro, step_num
            )
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            step_num += 1
            update_ema(ema, raw, 0.999)

            if step_num % args_cli.log_every == 0 or step_num == start + 1:
                torch.cuda.synchronize()
                rec = {
                    "step": step_num,
                    "fm": float(torch.stack(fm_acc).sum()),
                    "velocity_pair": float(pair_loss),
                    "pair_weight": float(pair_budget.state.get("weight", 0.0)),
                    "grad_norm": float(norm),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "kai_n": kai_cnt_mb_sum,
                    "cao_n": cao_cnt_mb_sum,
                    "steps_per_s": (step_num - start) / max(time.monotonic() - begun, 1e-6),
                    "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
                    **spec_stats,
                }
                metrics_f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)

            if step_num in milestones and step_num < args_cli.stop:
                ckpt_m = run / "checkpoints" / f"{step_num:07d}.pt"
                ckpt_m.parent.mkdir(parents=True, exist_ok=True)
                ck_m = build_checkpoint(raw, opt, ema, scheduler, train_args, step_num, None)
                ck_m["matrix_identity"] = spec["identity"]
                ck_m["study_identity"] = spec["identity"]
                WRITER.submit(ck_m, str(ckpt_m))

    checkpoint = run / "checkpoints" / f"{step_num:07d}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    ck_out = build_checkpoint(raw, opt, ema, scheduler, train_args, step_num, None)
    ck_out["matrix_identity"] = spec["identity"]
    ck_out["study_identity"] = spec["identity"]
    WRITER.submit(ck_out, str(checkpoint))
    drain_ckpt(None, strict=True)
    save(
        run / "completion.json",
        {
            "step": step_num,
            "requested": args_cli.stop,
            "stopped": False,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": json.loads(checkpoint.with_suffix(".pt.done").read_text())["sha256"],
            "seconds": time.monotonic() - begun,
        },
    )
    metrics_f.close()


if __name__ == "__main__":
    main()
