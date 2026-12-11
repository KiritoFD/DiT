"""Stage G2b: Full-corpus 3090 GPU S4@100k Generative FM-Loss & Writer-Style Affinity Audit."""
import argparse
import csv
import glob
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/Workspace/DiT")
from src.unet.io import diffusion
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.style_matrix.runtime.common import construct


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--master-csv", type=Path, default=Path("/root/Workspace/DiT/data_audit/manifests/master.csv"))
    p.add_argument("--train-csv", type=Path, default=Path("/root/Workspace/DiT/assets/flux-full/train.csv"))
    p.add_argument("--p1-npz", type=Path, default=Path("/root/Workspace/DiT/data_audit/quality_statistics/p1_features.npz"))
    p.add_argument("--spec", type=Path, default=Path("/root/Workspace/DiT/assets/flux-full/continue_100k.json"))
    p.add_argument("--ckpt", type=Path, default=Path("/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt"))
    p.add_argument("--latents-dir", type=Path, default=Path("/root/Workspace/DiT/assets/flux-full/latents"))
    p.add_argument("--out-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2"))
    p.add_argument("--batch", type=int, default=512)
    return p.parse_args()


def load_latents_aligned(latents_dir: Path, img_ids):
    id_to_row = {int(iid): i for i, iid in enumerate(img_ids)}
    n = len(img_ids)
    out = np.empty((n, 4, 32, 32), dtype=np.float16)
    filled = np.zeros(n, dtype=np.uint8)
    for sp in sorted(glob.glob(str(latents_dir / "shard_*.npz"))):
        d = np.load(sp)
        s_ids, s_lat = d["img_ids"], d["latents"]
        for j, iid in enumerate(s_ids):
            pos = id_to_row.get(int(iid))
            if pos is not None:
                out[pos] = s_lat[j]
                filled[pos] = 1
        d.close()
    assert int(filled.sum()) == n, f"Incomplete latents: {int(filled.sum())}/{n}"
    return out


def robust_z_by_slot(vals: np.ndarray, slots: np.ndarray, cov: np.ndarray = None) -> np.ndarray:
    z = np.zeros(len(vals), dtype=np.float32)
    for sl in sorted(set(slots)):
        m = slots == sl
        v = vals[m].astype(np.float64)
        if cov is not None:
            x = cov[m].astype(np.float64)
            slope, intercept = np.polyfit(x, v, 1)
            v = v - (slope * x + intercept)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826
        z[m] = ((v - med) / max(mad, 1e-6)).astype(np.float32)
    return z


@torch.inference_mode()
def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA required"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    with args.master_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    img_ids = [r["img_id"] for r in rows]

    # Exact training character column from assets/flux-full/train.csv for strict StdSoftGlyphStore match
    id_to_train_char = {}
    with args.train_csv.open(encoding="utf-8-sig", newline="") as f:
        for tr in csv.DictReader(f):
            id_to_train_char[str(tr["img_id"])] = tr["character"]
    train_chars = [id_to_train_char[iid] for iid in img_ids]

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    model, cfg, _ = construct(spec, device="cuda", initialize_source=False)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ema_sd = {k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()}
    model.load_state_dict(ema_sd, strict=True)
    del ck, ema_sd
    model.eval().requires_grad_(False)
    process = diffusion(cfg)

    callig_remap = {int(k): int(v) for k, v in json.loads(Path(cfg.callig_remap_json).read_text()).items()}
    font_remap = {int(k): int(v) for k, v in json.loads(Path(cfg.font_remap_json).read_text()).items()}
    raw_script_ids = [int(r["script_id"]) for r in rows]
    w_arr = np.array([callig_remap[int(r["writer_id"])] for r in rows], dtype=np.int64)
    s_arr = np.array([font_remap[sid] for sid in raw_script_ids], dtype=np.int64)
    null_w = int(model.num_writers)

    std_store = StdSoftGlyphStore(
        cfg.std_soft_root, is_train=False, sigma_min=0.65, sigma_max=0.65,
        eval_sigma=0.65, preload=True, strict=True,
    )
    std_store.assert_coverage(zip(raw_script_ids, train_chars), label="flux-full")
    print(f"Loaded S4@100k EMA + {len(std_store)} std glyphs; loading {n} latents...", flush=True)
    latents = load_latents_aligned(args.latents_dir, img_ids)
    print(f"Latents ready: {latents.shape} {latents.dtype}", flush=True)

    p1 = np.load(args.p1_npz, allow_pickle=True)
    mnames = list(p1["metric_names"])
    ink_soft = p1["features"][:, mnames.index("ink_ratio_soft")].astype(np.float32)
    p1.close()

    ts = (0.25, 0.50, 0.75)
    loss_cond_t = np.empty((n, 3), dtype=np.float32)
    loss_null_t = np.empty((n, 3), dtype=np.float32)
    t0 = time.time()

    for b_idx, start in enumerate(range(0, n, args.batch)):
        end = min(n, start + args.batch)
        bs = end - start
        z_b = torch.from_numpy(latents[start:end]).cuda(non_blocking=True).float()
        g_b = std_store.batch_get(raw_script_ids[start:end], train_chars[start:end], [0.65] * bs).cuda(non_blocking=True)
        w_b = torch.from_numpy(w_arr[start:end]).cuda(non_blocking=True)
        w_null = torch.full_like(w_b, null_w)
        s_b = torch.from_numpy(s_arr[start:end]).cuda(non_blocking=True)
        gen = torch.Generator(device="cuda").manual_seed(120500 + b_idx)
        for ti, tv in enumerate(ts):
            noise = torch.randn(z_b.shape, generator=gen, device="cuda", dtype=torch.float32)
            t_b = torch.full((bs,), tv, device="cuda", dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lc = process.training_losses(
                    model, z_b, t_b,
                    dict(g=g_b, y_callig=w_b, y_script=s_b, condition_dropped=True), noise=noise,
                )["loss"]
                ln = process.training_losses(
                    model, z_b, t_b,
                    dict(g=g_b, y_callig=w_null, y_script=s_b, condition_dropped=True), noise=noise,
                )["loss"]
            assert lc.shape == (bs,) and ln.shape == (bs,), (lc.shape, ln.shape)
            loss_cond_t[start:end, ti] = lc.float().cpu().numpy()
            loss_null_t[start:end, ti] = ln.float().cpu().numpy()
        if end % 20000 < args.batch or end == n:
            print(f"[G2b S4] {end}/{n} ({end / max(time.time() - t0, 1e-3):.1f} img/s)", flush=True)

    s4_loss_cond = loss_cond_t.mean(axis=1)
    s4_loss_null = loss_null_t.mean(axis=1)
    s4_writer_gain = s4_loss_null - s4_loss_cond
    slots = np.array([r["slot_name"] for r in rows])
    s4_fm_z = robust_z_by_slot(s4_loss_cond, slots)
    s4_fm_z_detrend = robust_z_by_slot(s4_loss_cond, slots, cov=ink_soft)
    s4_writer_z = robust_z_by_slot(s4_writer_gain, slots)

    np.savez(
        args.out_dir / "g2b_s4_audit.npz",
        img_id=np.array(img_ids, dtype="U32"),
        loss_cond_t=loss_cond_t, loss_null_t=loss_null_t,
        s4_loss_cond=s4_loss_cond, s4_loss_null=s4_loss_null,
        s4_writer_gain=s4_writer_gain,
        s4_fm_z=s4_fm_z, s4_fm_z_detrend=s4_fm_z_detrend, s4_writer_z=s4_writer_z,
    )
    by_slot = {}
    for sl in sorted(set(slots)):
        m = slots == sl
        by_slot[sl] = dict(
            n=int(m.sum()),
            loss_p50=round(float(np.median(s4_loss_cond[m])), 4),
            loss_p95=round(float(np.percentile(s4_loss_cond[m], 95)), 4),
            writer_gain_p50=round(float(np.median(s4_writer_gain[m])), 4),
            fm_z_gt_3=int((s4_fm_z_detrend[m] > 3.0).sum()),
            writer_gain_neg=int((s4_writer_gain[m] < -0.02).sum()),
        )
    summary = dict(
        total=n, elapsed_seconds=round(time.time() - t0, 2),
        loss_p50=round(float(np.median(s4_loss_cond)), 4),
        writer_gain_p50=round(float(np.median(s4_writer_gain)), 4),
        fm_z_detrend_gt_25=int((s4_fm_z_detrend > 2.5).sum()),
        fm_z_detrend_gt_30=int((s4_fm_z_detrend > 3.0).sum()),
        writer_gain_lt_neg002=int((s4_writer_gain < -0.02).sum()),
        by_slot=by_slot,
    )
    (args.out_dir / "g2b_s4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("G2b SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
