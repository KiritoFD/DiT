"""Measure exact steady-state step/s, peak VRAM, and 10k-step ETA on RTX 4090 (saves no weights)."""
import csv
import itertools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.unet.io import diffusion
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.posttrain_1203.supervision.datasets import WeightedPairEpochSampler
from tools.posttrain_1203.supervision.losses import (
    compute_mass_ortho_latent_grad,
    decoder_polish_loss,
    std_envelope_weights,
)
from tools.posttrain_1203.supervision.train_decoder_polish import configure_trainable_decoder_tail
from tools.style_matrix.runtime.common import construct, optimizer, step
from tools.style_matrix.velocity_pair import PairBudget


def main():
    from diffusers import AutoencoderKL
    import lpips

    root = Path("/root/Workspace/DiT")
    os.chdir(root)
    base = root / "assets/flux-full"
    assert (base / "cache_complete.json").is_file(), "Wait for cache_complete.json first"
    assert "4090" in torch.cuda.get_device_name(0)

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    parent = base / "runs/S4_top8_flux_full_100k/checkpoints/0100000.pt"
    ck = torch.load(parent, map_location="cpu", weights_only=False)
    spec = json.loads((base / "continue_100k.json").read_text())
    raw, cfg, _ = construct(spec, initialize_source=False)
    raw.load_state_dict(ck["delta"], strict=True)
    opt = optimizer(raw, cfg)
    opt.load_state_dict(ck["opt"])
    del ck

    rows = list(csv.DictReader(Path(cfg.data_csv).open(encoding="utf-8-sig")))
    sampler = WeightedPairEpochSampler(rows, cfg.batch, cfg.seed, pair_fraction=0.25, epoch_steps=1000)
    selected = [rows[i] for i in itertools.islice(iter(sampler), cfg.batch)]
    by_id = {int(r["img_id"]): r for r in selected}
    wanted = set(by_id)
    latents = {}
    for shard_path in sorted(Path(cfg.latent_shards_dir).glob("shard_*.npz")):
        with np.load(shard_path, allow_pickle=False) as shard:
            hits = [(i, int(v)) for i, v in enumerate(shard["img_ids"]) if int(v) in wanted]
            if not hits:
                continue
            arr = shard["latents"]
            for i, iid in hits:
                latents[iid] = arr[i].astype(np.float32)
        if len(latents) == len(wanted):
            break
    assert set(latents) == wanted

    z = torch.from_numpy(np.stack([latents[int(r["img_id"])] for r in selected])).cuda().to(memory_format=torch.channels_last)
    store = StdSoftGlyphStore(cfg.std_soft_root, is_train=False, eval_sigma=cfg.std_soft_eval_sigma, preload=False)
    glyph = torch.stack([store.get(int(r["script_id"]), r["character"]) for r in selected]).cuda()
    wm = {int(k): int(v) for k, v in json.loads(Path(cfg.callig_remap_json).read_text()).items()}
    sm = {int(k): int(v) for k, v in json.loads(Path(cfg.font_remap_json).read_text()).items()}
    writer = torch.tensor([wm[int(r["calligrapher_id"])] for r in selected], device="cuda")
    script = torch.tensor([sm[int(r["script_id"])] for r in selected], device="cuda")
    process = diffusion(cfg)
    raw.train()
    model = torch.compile(raw, mode="default")
    pair_rows = {int(r["img_id"]): r for r in rows}
    batch_meta = {"img_id": torch.tensor([int(r["img_id"]) for r in selected])}
    w_env = std_envelope_weights(glyph, alpha=1.5, sigma=2.5, target_size=32)

    bench = {}
    warmup, timed = 3, 8

    def _save_bench():
        out_path = root / "assets/flux-full/posttrain_1203/bench_4090.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")

    # 1A: cand1_std_envelope
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + timed):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        step(model, process, z, glyph, writer, script, cfg.microbatch, spatial_weights=w_env)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
    torch.cuda.synchronize()
    dt = (time.monotonic() - t0) / timed
    bench["cand1_std_envelope"] = dict(
        sec_per_step=round(dt, 3), steps_per_s=round(1.0 / dt, 3),
        hours_10k=round(10000 * dt / 3600, 2),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
    )
    print("cand1_std_envelope", json.dumps(bench["cand1_std_envelope"]), flush=True)
    _save_bench()

    # 1B: cand1_std_envelope_plus_pair
    pair_budget = PairBudget(None, target=0.25)
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + timed):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        step(model, process, z, glyph, writer, script, cfg.microbatch, spatial_weights=w_env)
        pair_budget.backward(model, z, glyph, writer, script, batch_meta, pair_rows, 0.25, cfg.microbatch, i + 1)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
    torch.cuda.synchronize()
    dt = (time.monotonic() - t0) / timed
    bench["cand1_std_envelope_plus_pair"] = dict(
        sec_per_step=round(dt, 3), steps_per_s=round(1.0 / dt, 3),
        hours_10k=round(10000 * dt / 3600, 2),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
    )
    print("cand1_std_envelope_plus_pair", json.dumps(bench["cand1_std_envelope_plus_pair"]), flush=True)
    _save_bench()

    # 2: cand2_mass_ortho (t in [0.25, 0.65], max_samples=32, micro=128, vae_chunk=8)
    vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True)
    vae.float().cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    sf, shift = cfg.vae_scaling_factor, cfg.vae_shift_factor
    io_pool = ThreadPoolExecutor(max_workers=8)
    img_paths = [r["image_path"] for r in selected]

    def _load_ink(idx_s):
        with Image.open(img_paths[idx_s]) as im:
            arr = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        return 1.0 - torch.from_numpy(arr)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + timed):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        t_draw = process.sample_t(len(z), z.device)
        noise_draw = torch.randn_like(z)
        g_low = ((t_draw >= 0.25) & (t_draw <= 0.65)).nonzero(as_tuple=False).squeeze(1)
        if len(g_low) > 32:
            g_low = g_low[:32]
        sel_mask = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        sel_mask[g_low] = True
        sel_list = g_low.tolist()
        fut = io_pool.submit(lambda req: list(io_pool.map(_load_ink, req)), sel_list) if sel_list else None
        gt_map = {}
        for begin in range(0, len(z), 128):
            part = slice(begin, begin + 128)
            lm = sel_mask[part]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                terms = process.training_losses(
                    model, z[part], t_draw[part],
                    dict(g=glyph[part], y_callig=writer[part], y_script=script[part], condition_dropped=True),
                    noise=noise_draw[part], return_pred_xstart=bool(lm.any()),
                )
                loss_mb = terms["loss"].sum() / len(z)
            if lm.any():
                if not gt_map:
                    gt_map = dict(zip(sel_list, fut.result()))
                z0_low = terms["pred_xstart"][lm]
                z_low, n_low, t_low = z[part][lm], noise_draw[part][lm], t_draw[part][lm]
                x_t_low = process._interp(z_low, n_low, t_low)
                locs = torch.nonzero(lm, as_tuple=False).squeeze(1).tolist()
                gt_ink = torch.stack([gt_map[begin + j] for j in locs]).unsqueeze(1).cuda(non_blocking=True)
                g_out, _ = compute_mass_ortho_latent_grad(
                    z0_low, x_t_low, z_low, n_low, t_low, gt_ink, vae, sf, shift, vae_chunk=8
                )
                (loss_mb + (z0_low.float() * g_out).sum() * (len(z) / max(1, len(sel_list))) / len(z)).backward()
            else:
                loss_mb.backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
    torch.cuda.synchronize()
    dt = (time.monotonic() - t0) / timed
    io_pool.shutdown(wait=True)
    bench["cand2_mass_ortho_cap32"] = dict(
        sec_per_step=round(dt, 3), steps_per_s=round(1.0 / dt, 3),
        hours_10k=round(10000 * dt / 3600, 2),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
    )
    print("cand2_mass_ortho_cap32", json.dumps(bench["cand2_mass_ortho_cap32"]), flush=True)
    _save_bench()

    # 4: cand4_decoder_polish (batch=8, accum=4; fits comfortably under 14 GiB)
    import gc
    del model, raw, opt
    gc.collect()
    torch.cuda.empty_cache()
    dec_params = configure_trainable_decoder_tail(vae)
    vae.decoder.train()
    perceptual = lpips.LPIPS(net="vgg", verbose=False).cuda().eval().requires_grad_(False)
    dec_opt = torch.optim.AdamW(dec_params, lr=1e-5, weight_decay=0.0)
    gt_16 = torch.stack([
        torch.from_numpy(
            np.asarray(Image.open(selected[k]["image_path"]).convert("RGB").resize((256, 256)), dtype=np.float32).transpose(2, 0, 1)
        ) / 127.5 - 1.0
        for k in range(16)
    ]).cuda()
    for name, bs, acc in (("cand4_decoder_polish_b8x4", 8, 4),):
        torch.cuda.reset_peak_memory_stats()
        for i in range(warmup + timed):
            if i == warmup:
                torch.cuda.synchronize()
                t0 = time.monotonic()
            dec_opt.zero_grad(set_to_none=True)
            for _ in range(acc):
                dec = vae.decode(z[:bs] / sf + shift).sample
                l4, _ = decoder_polish_loss(dec, gt_16[:bs], perceptual_fn=perceptual, w_crisp=0.05, w_ink=0.5)
                (l4 / acc).backward()
            torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        torch.cuda.synchronize()
        dt = (time.monotonic() - t0) / timed
        bench[name] = dict(
            sec_per_step=round(dt, 3), steps_per_s=round(1.0 / dt, 3),
            hours_10k=round(10000 * dt / 3600, 2),
            peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        )
        print(name, json.dumps(bench[name]), flush=True)
        _save_bench()

    print(json.dumps(bench, indent=2), flush=True)


if __name__ == "__main__":
    main()
