"""Four-arm sharpness/completeness post-training queue on full 124486-row data."""
import argparse
import copy
import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.train.ckpt import WRITER, build_checkpoint, drain_ckpt, restore_rng
from src.train.ema import update_ema
from src.train.step import build_restart_scheduler
from src.unet.io import diffusion
from tools.posttrain_1203.supervision.datasets import WeightedPairEpochSampler
from tools.posttrain_1203.supervision.losses import decoded_to_ink, std_envelope_weights
from tools.posttrain_1205_special.sharp_losses import (
    ReferenceBank,
    fft_highfreq_loss,
    lpips_aesthetic_loss,
    sharp_complete_loss,
)
from tools.style_matrix.runtime import train as runtime
from tools.style_matrix.runtime.common import construct, optimizer, save
from tools.style_matrix.runtime.train import OffsetSampler
from tools.style_matrix.velocity_pair import PairBudget


class TargetedPairEpochSampler(WeightedPairEpochSampler):
    """Weighted pair sampler with a fixed share of pairs anchored on Huizong Kai."""
    def __init__(self, rows, batch, seed, pair_fraction=0.25, epoch_steps=1000, target_share=0.40):
        super().__init__(rows, batch, seed, pair_fraction=pair_fraction, epoch_steps=epoch_steps)
        self.target_groups = []
        self.target_weights = torch.empty(0, dtype=torch.float64)
        self.target_share = float(target_share)

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed + self.epoch * 1000003)
        if self.pair_slots == 0:
            return iter(torch.multinomial(self.weights, self.count, replacement=True, generator=gen).tolist())
        n_batches = self.count // self.batch
        n_pairs_per_batch = self.pair_slots // 2
        total_pairs = n_batches * n_pairs_per_batch
        n_target = int(total_pairs * self.target_share)
        target_draws = torch.multinomial(self.target_weights, n_target, replacement=True, generator=gen).tolist()
        other_draws = torch.multinomial(self.pair_weights, total_pairs - n_target, replacement=True, generator=gen).tolist()
        chosen = [self.target_groups[i] for i in target_draws] + [self.pair_groups[i] for i in other_draws]
        perm = torch.randperm(total_pairs, generator=gen).tolist()
        chosen = [chosen[i] for i in perm]
        rest_draws = torch.multinomial(self.weights, self.count - 2 * total_pairs, replacement=True, generator=gen).tolist()
        r_vals = torch.rand(total_pairs * 4, generator=gen).tolist()
        out = []
        p_idx = 0
        r_cursor = 0
        rest_cursor = 0
        rest_per_batch = self.batch - self.pair_slots
        for _ in range(n_batches):
            for _ in range(n_pairs_per_batch):
                wmap = chosen[p_idx]
                p_idx += 1
                writers = [key for key in wmap if key not in ("script", "character")]
                w1_idx = int(r_vals[r_cursor] * len(writers)) % len(writers)
                w2_idx = (w1_idx + 1 + int(r_vals[r_cursor + 1] * (len(writers) - 1))) % len(writers)
                list1 = wmap[writers[w1_idx]]
                list2 = wmap[writers[w2_idx]]
                i1 = list1[int(r_vals[r_cursor + 2]) % len(list1)]
                i2 = list2[int(r_vals[r_cursor + 3]) % len(list2)]
                r_cursor += 4
                out.extend((i1, i2))
            out.extend(rest_draws[rest_cursor:rest_cursor + rest_per_batch])
            rest_cursor += rest_per_batch
        return iter(out)


def _build_pair_groups(rows):
    by_cs = defaultdict(lambda: defaultdict(list))
    for idx, row in enumerate(rows):
        by_cs[(row["character"], row["script"])][row["calligrapher"]].append(idx)
    groups = []
    for (character, script), wmap in sorted(by_cs.items()):
        if len(wmap) >= 2:
            group = dict(wmap)
            group["script"] = script
            group["character"] = character
            groups.append(group)
    return groups


def _patch_target_groups(rows, sampler):
    # WeightedPairEpochSampler stores only writer->indices; attach script for targeting.
    groups = _build_pair_groups(rows)
    sampler.pair_groups = groups
    weights = []
    for group in groups:
        wmap = {k: v for k, v in group.items() if k not in ("script", "character")}
        weights.append(sum(float(rows[i]["sample_weight"]) for idxs in wmap.values() for i in idxs))
    pw = torch.tensor(weights, dtype=torch.float64)
    sampler.pair_weights = pw / pw.sum()
    targets = [g for g in groups if g["script"] == "楷" and "宋徽宗" in g]
    tw = torch.tensor([weights[groups.index(g)] for g in targets], dtype=torch.float64)
    sampler.target_groups = targets
    sampler.target_weights = tw / tw.sum()


def _configure_trainable(raw, mode: str):
    if mode == "full":
        return [p for p in raw.parameters() if p.requires_grad]
    for name, param in raw.named_parameters():
        keep = name.startswith("style_representation.") or name.startswith("style_injections.")
        keep = keep or name.startswith("backbone.decoder.2.") or name.startswith("backbone.output.")
        param.requires_grad_(keep)
    trainable = [p for p in raw.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Local unfreeze selected no parameters")
    return trainable


def _set_group_lrs(opt, mode: str, lr: float):
    for group in opt.param_groups:
        name = group.get("name", "")
        if mode == "full":
            group["lr"] = float(lr)
        elif name in ("style_representation", "style_injections"):
            group["lr"] = float(lr)
        elif name == "backbone":
            group["lr"] = float(lr) * 0.2
        else:
            group["lr"] = float(lr)
        group["initial_lr"] = group["lr"]


@torch.no_grad()
def _update_trainable_ema(ema, raw, decay: float):
    ema_params, raw_params = [], []
    for (ema_name, ep), (raw_name, rp) in zip(ema.named_parameters(), raw.named_parameters()):
        if ema_name != raw_name:
            raise ValueError(f"EMA parameter mismatch: {ema_name} != {raw_name}")
        if rp.requires_grad:
            ema_params.append(ep)
            raw_params.append(rp.detach())
    torch._foreach_lerp_(ema_params, raw_params, 1.0 - decay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("fft", "pixel", "lpips"), required=True)
    parser.add_argument("--spec", default="/root/Workspace/DiT/assets/flux-full/posttrain_1205/std_envelope_pair_spec.json")
    parser.add_argument("--resume", required=True)
    parser.add_argument("--data-csv", default="/root/Workspace/DiT/assets/flux-full/train_weighted_50k.csv")
    parser.add_argument("--latents-dir", default="/root/Workspace/DiT/assets/flux-full/latents")
    parser.add_argument("--run", required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--unfreeze", choices=("full", "local"), default="full")
    parser.add_argument("--std-alpha", type=float, default=1.5)
    parser.add_argument("--std-sigma", type=float, default=2.5)
    parser.add_argument("--pair-fraction", type=float, default=0.25)
    parser.add_argument("--pair-target-share", type=float, default=0.40)
    parser.add_argument("--pair-grad-ratio", type=float, default=0.25)
    parser.add_argument("--fft-gamma", type=float, default=2.0)
    parser.add_argument("--fft-weight", type=float, default=0.25)
    parser.add_argument("--t-min", type=float, default=0.02)
    parser.add_argument("--t-max", type=float, default=0.30)
    parser.add_argument("--aux-count", type=int, default=8)
    parser.add_argument("--pixel-weight", type=float, default=1.0)
    parser.add_argument("--lpips-weight", type=float, default=1.0)
    parser.add_argument("--micro", type=int, default=128)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--milestones", type=int, nargs="*", required=True)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if not (0.0 <= args.t_min < args.t_max <= 1.0):
        raise ValueError("Invalid low-t window")
    if args.fft_weight < 0 or args.pixel_weight < 0 or args.lpips_weight < 0:
        raise ValueError("Loss weights must be nonnegative")

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    spec["config"].update(data_csv=str(args.data_csv), latent_shards_dir=str(args.latents_dir),
                          output=str(run), max_steps=int(args.stop), lr_decay_steps=int(args.stop),
                          pair_fraction=float(args.pair_fraction), ckpt_every=int(args.ckpt_every),
                          eval_every=int(args.ckpt_every))
    spec["velocity_pair_weight"] = 1.0
    spec["velocity_pair_gradient_ratio"] = float(args.pair_grad_ratio)
    spec["identity"] = {
        "study": "top8_flux_full_posttrain_4090_sharp4_20261206",
        "arm": args.arm,
        "resume_checkpoint": str(args.resume),
        "data_csv": str(args.data_csv),
        "latents_dir": str(args.latents_dir),
        "stop": int(args.stop),
        "supervision": vars(args),
    }

    raw, cfg, _ = construct(spec, initialize_source=False)
    ck = torch.load(args.resume, map_location="cpu", weights_only=False)
    raw.load_state_dict(ck["delta"], strict=True)
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    ema.load_state_dict(ck["ema"], strict=True)
    spec["continues_identity"] = ck.get("matrix_identity")

    opt = optimizer(raw, cfg)
    opt.load_state_dict(ck["opt"])
    _set_group_lrs(opt, args.unfreeze, args.lr)
    trainable = _configure_trainable(raw, args.unfreeze)
    start = int(ck["train_steps"])
    scheduler = build_restart_scheduler(
        opt, start_step=start, horizon=int(args.horizon), warmup_steps=int(args.warmup),
        peak_scale=1.0, min_lr_ratio=cfg.min_lr_ratio,
    )
    scheduler.last_epoch = start
    for group, lambd in zip(opt.param_groups, scheduler.lr_lambdas):
        group["lr"] = group["initial_lr"] * lambd(start)
    spec["schedule_restart"] = {"origin": start, "horizon": int(args.horizon),
                                "warmup": int(args.warmup), "peak_scale": 1.0}

    train_args = runtime.training_args(cfg, run)
    train_args.epoch_steps = int(spec.get("sampler_epoch_steps", 1000))
    train_args.ckpt_every = train_args.epoch_steps
    train_args.matrix_identity = spec["identity"]
    args_no_pair = copy.copy(train_args)
    args_no_pair.pair_fraction = 0.0
    dataset, _, _, _, _ = runtime.loader(replace(cfg, pair_fraction=0.0), args_no_pair, None, start)
    sampler = TargetedPairEpochSampler(
        dataset.samples, cfg.batch, cfg.seed, pair_fraction=cfg.pair_fraction,
        epoch_steps=train_args.epoch_steps, target_share=args.pair_target_share,
    )
    _patch_target_groups(dataset.samples, sampler)
    with open(cfg.data_csv, encoding="utf-8-sig") as stream:
        pair_rows = {int(row["img_id"]): row for row in csv.DictReader(stream)}

    from diffusers import AutoencoderKL
    vae = None
    if args.arm in ("pixel", "lpips"):
        vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True)
        vae.float().cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    perceptual = None
    if args.arm == "lpips":
        import lpips
        perceptual = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    reference_bank = None
    if args.arm in ("pixel", "lpips"):
        reference_bank = ReferenceBank(pair_rows)

    process = diffusion(cfg)
    save(run / "resolved_spec.json", spec)
    save(run / "resolved_config.json", spec["config"])
    save(run / "identity.json", spec["identity"])
    assert restore_rng(ck["rng"])
    raw.train()
    forward = torch.compile(raw, mode="default") if cfg.compile else raw
    sf, shift = cfg.vae_scaling_factor, cfg.vae_shift_factor
    step_num = start
    milestones = set(int(m) for m in args.milestones)
    pair_budget = PairBudget(target=float(args.pair_grad_ratio))
    metrics_f = (run / "train.jsonl").open("a", buffering=1, encoding="utf-8")
    begun = time.monotonic()

    while step_num < args.stop:
        epoch = step_num // train_args.epoch_steps
        offset = (step_num % train_args.epoch_steps) * cfg.batch
        gen = torch.Generator().manual_seed(int(spec.get("sampler_seed", cfg.seed)) + epoch)
        batches = DataLoader(dataset, batch_size=cfg.batch, sampler=OffsetSampler(sampler, epoch, offset),
                             num_workers=cfg.workers, pin_memory=True, drop_last=True, generator=gen)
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
            if args.arm in ("pixel", "lpips"):
                count = min(args.aux_count, len(z))
                t[:count] = args.t_min + (args.t_max - args.t_min) * torch.rand(count, device=z.device)
            base = getattr(raw, "backbone", raw)
            all_drop = torch.rand(len(z), device=z.device) < base.drop_all
            wd = all_drop | (torch.rand(len(z), device=z.device) < raw.drop_writer)
            sd = all_drop | (torch.rand(len(z), device=z.device) < base.drop_script)
            w_in = torch.where(wd, raw.num_writers, w)
            s_in = torch.where(sd, raw.num_scripts, s)
            if args.arm in ("pixel", "lpips"):
                count = min(args.aux_count, len(z))
                w_in[:count] = w[:count]
                s_in[:count] = s[:count]

            opt.zero_grad(set_to_none=True)
            micro = min(cfg.microbatch or cfg.batch, args.micro)
            fm_acc = []
            aux_acc = {}
            for begin in range(0, len(z), micro):
                part = slice(begin, begin + micro)
                need_x0 = args.arm == "fft" or (args.arm in ("pixel", "lpips") and begin == 0)
                w_env = std_envelope_weights(clean[part], alpha=args.std_alpha,
                                             sigma=args.std_sigma, target_size=z.shape[-1])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    terms = process.training_losses(
                        forward, z[part], t[part],
                        dict(g=clean[part], y_callig=w_in[part], y_script=s_in[part], condition_dropped=True),
                        noise=noise[part], return_pred_xstart=need_x0, spatial_weights=w_env,
                    )
                    loss_mb = terms["loss"].sum() / len(z)
                base_fm = loss_mb.detach()

                if args.arm == "fft":
                    x_t = process._interp(z[part], noise[part], t[part])
                    v_pred = (x_t - terms["pred_xstart"]) / t[part].reshape(-1, 1, 1, 1).clamp_min(1e-4)
                    v_target = noise[part] - z[part]
                    fft_loss = fft_highfreq_loss(v_pred, v_target, gamma=args.fft_gamma)
                    loss_mb = loss_mb + args.fft_weight * fft_loss.sum() / len(z)
                    aux_acc["fft_loss"] = aux_acc.get("fft_loss", 0.0) + fft_loss.detach().mean()

                if args.arm in ("pixel", "lpips") and begin == 0:
                    count = min(args.aux_count, len(z))
                    x0_aux = terms["pred_xstart"][:count].float()
                    decoded = vae.decode(x0_aux / sf + shift).sample
                    ink_pred = decoded_to_ink(decoded)
                    rgb_ref, ink_ref = reference_bank.get_many(ids[:count])
                    rgb_ref = rgb_ref.cuda(non_blocking=True)
                    ink_ref = ink_ref.cuda(non_blocking=True)
                    if args.arm == "pixel":
                        aux_loss, stats = sharp_complete_loss(ink_pred, ink_ref)
                        loss_mb = loss_mb + args.pixel_weight * aux_loss
                    else:
                        aux_loss, stats = lpips_aesthetic_loss(decoded, rgb_ref, ink_pred, ink_ref, perceptual)
                        loss_mb = loss_mb + args.lpips_weight * aux_loss
                    for key, value in stats.items():
                        aux_acc[key] = aux_acc.get(key, 0.0) + value

                loss_mb.backward()
                fm_acc.append(base_fm)

            pair_loss = torch.zeros((), device=z.device)
            if cfg.pair_fraction > 0:
                pair_loss = pair_budget.backward(forward, z, clean, w, s, batch, pair_rows,
                                                 cfg.pair_fraction, micro, step_num)
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            step_num += 1
            if args.unfreeze == "full":
                update_ema(ema, raw, 0.999)
            else:
                _update_trainable_ema(ema, raw, 0.999)

            if step_num % args.log_every == 0 or step_num == start + 1:
                torch.cuda.synchronize()
                rec = {"step": step_num, "fm": float(torch.stack(fm_acc).sum()),
                       "velocity_pair": float(pair_loss), "grad_norm": float(norm),
                       "lr": float(opt.param_groups[0]["lr"]),
                       "steps_per_s": (step_num - start) / max(time.monotonic() - begun, 1e-6),
                       "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                       **{key: float(value) for key, value in aux_acc.items()}}
                metrics_f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)

            if step_num in milestones and step_num < args.stop:
                path = run / "checkpoints" / f"{step_num:07d}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint = build_checkpoint(raw, opt, ema, scheduler, train_args, step_num, None)
                checkpoint["matrix_identity"] = spec["identity"]
                checkpoint["study_identity"] = spec["identity"]
                checkpoint["velocity_pair_calibration"] = pair_budget.state
                WRITER.submit(checkpoint, str(path))

    checkpoint = run / "checkpoints" / f"{step_num:07d}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    output = build_checkpoint(raw, opt, ema, scheduler, train_args, step_num, None)
    output["matrix_identity"] = spec["identity"]
    output["study_identity"] = spec["identity"]
    output["velocity_pair_calibration"] = pair_budget.state
    WRITER.submit(output, str(checkpoint))
    drain_ckpt(None, strict=True)
    save(run / "completion.json", {"step": step_num, "requested": args.stop, "stopped": False,
                                   "checkpoint": str(checkpoint),
                                   "checkpoint_sha256": json.loads(checkpoint.with_suffix(".pt.done").read_text())["sha256"],
                                   "seconds": time.monotonic() - begun})
    metrics_f.close()
    if reference_bank is not None:
        reference_bank.close()


if __name__ == "__main__":
    main()
