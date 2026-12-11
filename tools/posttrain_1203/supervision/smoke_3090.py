"""Real RTX 3090 single-batch smoke & cost benchmark across all 4 supervision routes (saves no weights)."""
import copy
import csv
import fcntl
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.train.ckpt import capture_rng, restore_rng
from src.unet.io import diffusion
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.posttrain_1203.supervision.datasets import WeightedPairEpochSampler
from tools.posttrain_1203.supervision.losses import (
    compute_mass_ortho_latent_grad,
    decoder_polish_loss,
    flow_dpo_loss,
    std_envelope_weights,
)
from tools.posttrain_1203.supervision.train_decoder_polish import configure_trainable_decoder_tail, frozen_vae_hash
from tools.style_matrix.runtime.common import construct, optimizer, step
from tools.style_matrix.velocity_pair import PairBudget


def main():
    from diffusers import AutoencoderKL
    import lpips

    root = Path("/root/Workspace/DiT")
    os.chdir(root)
    base = root / "assets/flux-full"
    out = base / "posttrain_1203"
    lock = (base / "pipeline.lock").open("r+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert "3090" in torch.cuda.get_device_name(0)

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
    assert restore_rng(ck["rng"])
    rng = capture_rng()
    pair_rows = {int(r["img_id"]): r for r in rows}
    batch_meta = {"img_id": torch.tensor([int(r["img_id"]) for r in selected])}

    results = {}

    # ── Arm 1a: STD-Envelope FM only ──
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    assert restore_rng(rng)
    t0 = time.monotonic()
    w_env = std_envelope_weights(glyph, alpha=1.5, sigma=2.5, target_size=32)
    loss_1a = step(model, process, z, glyph, writer, script, cfg.microbatch, spatial_weights=w_env)
    norm_1a = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, error_if_nonfinite=True)
    torch.cuda.synchronize()
    results["cand1_std_envelope"] = dict(
        loss=float(loss_1a), grad_norm=float(norm_1a),
        weight_range=[float(w_env.min()), float(w_env.max())],
        weight_mean=float(w_env.mean()),
        step_sec=round(time.monotonic() - t0, 3),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
    )

    # ── Arm 1b: STD-Envelope FM + Cross-Writer Delta-v ──
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    assert restore_rng(rng)
    pair_budget = PairBudget(None, target=0.25)
    t0 = time.monotonic()
    loss_1b = step(model, process, z, glyph, writer, script, cfg.microbatch, spatial_weights=w_env)
    pair_loss = pair_budget.backward(model, z, glyph, writer, script, batch_meta, pair_rows, 0.25, cfg.microbatch, 0)
    norm_1b = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, error_if_nonfinite=True)
    torch.cuda.synchronize()
    results["cand1_std_envelope_plus_pair"] = dict(
        fm_loss=float(loss_1b), pair_loss=float(pair_loss), grad_norm=float(norm_1b),
        pair_ratio=float(pair_budget.state["ratio"]),
        step_sec=round(time.monotonic() - t0, 3),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
    )

    # ── Arm 2: Mass-Ortho Aesthetic & Structural FM (t <= 0.30, 1 batch benchmark) ──
    del model
    torch.cuda.empty_cache()
    vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True)
    vae.float().cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    sf, shift = cfg.vae_scaling_factor, cfg.vae_shift_factor
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    assert restore_rng(rng)
    t0 = time.monotonic()
    t_draw = process.sample_t(len(z), z.device)
    noise_draw = torch.randn_like(z)
    low_total = 0
    aes_st = dict(l_swd=0.0, l_coh=0.0, l_crisp=0.0, l_aes=0.0)
    micro_ortho = 64
    for begin in range(0, len(z), micro_ortho):
        part = slice(begin, begin + micro_ortho)
        t_mb = t_draw[part]
        low_mask = (t_mb >= 0.05) & (t_mb <= 0.30)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terms = process.training_losses(
                raw, z[part], t_mb,
                dict(g=glyph[part], y_callig=writer[part], y_script=script[part], condition_dropped=True),
                noise=noise_draw[part], return_pred_xstart=bool(low_mask.any()),
            )
            loss_mb = terms["loss"].sum() / len(z)
        if low_mask.any():
            low_total += int(low_mask.sum().item())
            z0_low = terms["pred_xstart"][low_mask]
            z_low, n_low, t_low = z[part][low_mask], noise_draw[part][low_mask], t_mb[low_mask]
            x_t_low = process._interp(z_low, n_low, t_low)
            sub_ids = [selected[begin + j]["image_path"] for j in torch.nonzero(low_mask, as_tuple=False).squeeze(1).tolist()]
            gt_ink = torch.stack([
                1.0 - torch.from_numpy(np.asarray(Image.open(p).convert("L").resize((256, 256)), dtype=np.float32) / 255.0)
                for p in sub_ids
            ]).unsqueeze(1).cuda()
            g_out, aes_st = compute_mass_ortho_latent_grad(z0_low, x_t_low, z_low, n_low, t_low, gt_ink, vae, sf, shift, vae_chunk=4)
            ((loss_mb + (z0_low.float() * g_out).sum() / len(z))).backward()
        else:
            loss_mb.backward()
    norm_2 = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, error_if_nonfinite=True)
    torch.cuda.synchronize()
    results["cand2_mass_ortho"] = dict(
        low_t_samples=low_total, grad_norm=float(norm_2),
        step_sec=round(time.monotonic() - t0, 3),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        **aes_st,
    )

    # ── Arm 3: Flow-DPO smoke on synthetic winner/loser slice of batch ──
    ref_model = copy.deepcopy(raw).eval().requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    t0 = time.monotonic()
    mb_dpo = 64
    zw, zl = z[:mb_dpo], z[mb_dpo: 2 * mb_dpo]
    t_dpo = 0.15 + 0.60 * torch.rand(mb_dpo, device="cuda")
    n_dpo = torch.randn_like(zw)
    tb = t_dpo.reshape(-1, 1, 1, 1)
    ztw, ztl = (1 - tb) * zw + tb * n_dpo, (1 - tb) * zl + tb * n_dpo
    kw = dict(g=glyph[:mb_dpo], y_callig=writer[:mb_dpo], y_script=script[:mb_dpo], condition_dropped=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        vr_w = ref_model(ztw, t_dpo * 1000.0, **kw)[:, :4]
        vr_l = ref_model(ztl, t_dpo * 1000.0, **kw)[:, :4]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        vt_w = raw(ztw, t_dpo * 1000.0, **kw)[:, :4]
        vt_l = raw(ztl, t_dpo * 1000.0, **kw)[:, :4]
    dpo_l, dpo_st = flow_dpo_loss(vt_w, vr_w, n_dpo - zw, vt_l, vr_l, n_dpo - zl)
    dpo_l.backward()
    norm_3 = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, error_if_nonfinite=True)
    torch.cuda.synchronize()
    results["cand3_flow_dpo_mb64"] = dict(
        grad_norm=float(norm_3),
        step_sec=round(time.monotonic() - t0, 3),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        **dpo_st,
    )
    del ref_model, raw, opt
    torch.cuda.empty_cache()

    # ── Arm 4: Decoder Polish smoke (last 2 up_blocks + head, batch=8, accum=4) ──
    dec_params = configure_trainable_decoder_tail(vae)
    vae.decoder.train()
    base_hash = frozen_vae_hash(vae)
    perceptual = lpips.LPIPS(net="vgg", verbose=False).cuda().eval().requires_grad_(False)
    dec_opt = torch.optim.AdamW(dec_params, lr=1e-5, weight_decay=0.0)
    gt_8 = torch.stack([
        torch.from_numpy(
            np.asarray(Image.open(selected[i]["image_path"]).convert("RGB").resize((256, 256)), dtype=np.float32).transpose(2, 0, 1)
        ) / 127.5 - 1.0
        for i in range(8)
    ]).cuda()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    dec_opt.zero_grad(set_to_none=True)
    for _ in range(4):
        dec = vae.decode(z[:8] / sf + shift).sample
        loss_4, st_4 = decoder_polish_loss(dec, gt_8, perceptual_fn=perceptual, w_crisp=0.05, w_ink=0.5)
        (loss_4 / 4.0).backward()
    norm_4 = torch.nn.utils.clip_grad_norm_(dec_params, 1.0, error_if_nonfinite=True)
    dec_opt.step()
    torch.cuda.synchronize()
    assert frozen_vae_hash(vae) == base_hash
    results["cand4_decoder_polish_b8x4"] = dict(
        trainable_params=sum(p.numel() for p in dec_params),
        grad_norm=float(norm_4),
        frozen_hash_equal=True,
        step_sec=round(time.monotonic() - t0, 3),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        **st_4,
    )

    out_path = out / "supervision_smoke_3090.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
