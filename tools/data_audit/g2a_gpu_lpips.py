"""Stage G2a: Full-corpus 3090 GPU VGG16 LPIPS (raw vs klein / final) + raw physics audit."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import cv2
import lpips
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--master-csv", type=Path, default=Path("/root/Workspace/DiT/data_audit/manifests/master.csv"))
    p.add_argument("--cleaned-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/cleaned_images"))
    p.add_argument("--out-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2"))
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


def normalize_raw_256(raw_bgr: np.ndarray):
    if raw_bgr.ndim == 3 and raw_bgr.shape[2] >= 3:
        b, g, r = raw_bgr[:, :, 0].astype(np.int16), raw_bgr[:, :, 1].astype(np.int16), raw_bgr[:, :, 2].astype(np.int16)
        red_mask = (r - g > 55) & (r - b > 55) & (r > 130) & (g < 150)
        red_frac = float(red_mask.mean())
        gray = cv2.cvtColor(raw_bgr[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        red_frac = 0.0
        gray = (raw_bgr[:, :, 0] if raw_bgr.ndim == 3 else raw_bgr).astype(np.float32)

    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    dark_bg = 1 if float(np.median(border)) < 128.0 else 0
    if dark_bg:
        gray = 255.0 - gray
    p1, p99 = np.percentile(gray, (1.0, 99.0))
    if p99 > p1 + 5.0:
        gray = np.clip((gray - p1) * (255.0 / (p99 - p1)), 0.0, 255.0)
    gray_u8 = gray.astype(np.uint8)
    direct = cv2.resize(gray_u8, (256, 256), interpolation=cv2.INTER_AREA)

    h, w = gray_u8.shape
    scale = 224.0 / max(h, w, 1)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    rs = cv2.resize(gray_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    centered = np.full((256, 256), 255, dtype=np.uint8)
    y0, x0 = (256 - nh) // 2, (256 - nw) // 2
    centered[y0:y0 + nh, x0:x0 + nw] = rs
    return direct, centered, dark_bg, red_frac


def to_lpips_t(u8: np.ndarray) -> np.ndarray:
    f = u8.astype(np.float32) / 127.5 - 1.0
    return np.repeat(f[None, :, :], 3, axis=0)


def grad_energy(u8: np.ndarray) -> float:
    f = u8.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.percentile(np.hypot(gx, gy), 95))


class PairDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        idx, raw_p, klein_p, final_p, same_kf = self.items[i]
        raw_bgr = cv2.imread(raw_p, cv2.IMREAD_UNCHANGED)
        assert raw_bgr is not None, f"Failed reading raw: {raw_p}"
        klein = cv2.imread(klein_p, cv2.IMREAD_GRAYSCALE)
        assert klein is not None, f"Failed reading klein: {klein_p}"
        if klein.shape != (256, 256):
            klein = cv2.resize(klein, (256, 256), interpolation=cv2.INTER_AREA)
        if same_kf:
            final = klein
        else:
            final = cv2.imread(final_p, cv2.IMREAD_GRAYSCALE)
            assert final is not None, f"Failed reading final: {final_p}"
            if final.shape != (256, 256):
                final = cv2.resize(final, (256, 256), interpolation=cv2.INTER_AREA)

        raw_dir, raw_cen, dark_bg, red_frac = normalize_raw_256(raw_bgr)
        g_raw = grad_energy(raw_dir)
        g_klein = grad_energy(klein)
        g_final = g_klein if same_kf else grad_energy(final)

        r_ink = float((255.0 - raw_dir.astype(np.float32)).mean() / 255.0)
        k_ink = float((255.0 - klein.astype(np.float32)).mean() / 255.0)
        f_ink = k_ink if same_kf else float((255.0 - final.astype(np.float32)).mean() / 255.0)

        return (
            idx, to_lpips_t(raw_dir), to_lpips_t(raw_cen), to_lpips_t(klein), to_lpips_t(final),
            np.int8(same_kf), np.int8(dark_bg), np.float32(red_frac),
            np.float32(g_klein / max(g_raw, 1.0)), np.float32(g_final / max(g_raw, 1.0)),
            np.float32(k_ink - r_ink), np.float32(f_ink - r_ink),
        )


@torch.inference_mode()
def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA required"
    torch.set_num_threads(4)

    with args.master_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    items = []
    for i, r in enumerate(rows):
        rp, kp, fp = r["raw_scan_path"], r["cleaned_path"], str(args.cleaned_dir / f"{r['img_id']}.png")
        same_kf = 1 if os.path.realpath(fp) == os.path.realpath(kp) else 0
        items.append((i, rp, kp, fp, same_kf))
    items.sort(key=lambda x: (os.stat(x[1]).st_dev, os.stat(x[1]).st_ino))
    print(f"G2a LPIPS starting on {n} pairs (bs={args.batch}, w={args.workers})", flush=True)

    loss_fn = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    loader = DataLoader(PairDataset(items), batch_size=args.batch, num_workers=args.workers,
                        pin_memory=True, prefetch_factor=2, persistent_workers=True)

    lpips_rk_dir = np.empty(n, dtype=np.float32)
    lpips_rk_cen = np.empty(n, dtype=np.float32)
    lpips_rk_min = np.empty(n, dtype=np.float32)
    lpips_rf_min = np.empty(n, dtype=np.float32)
    raw_dark_bg = np.empty(n, dtype=np.uint8)
    raw_red_frac = np.empty(n, dtype=np.float32)
    grad_ratio_kr = np.empty(n, dtype=np.float32)
    grad_ratio_fr = np.empty(n, dtype=np.float32)
    ink_delta_kr = np.empty(n, dtype=np.float32)
    ink_delta_fr = np.empty(n, dtype=np.float32)

    t0, done = time.time(), 0
    for idxs, r_dir, r_cen, k_t, f_t, same_kf, dark_bg, red_f, g_kr, g_fr, d_kr, d_fr in loader:
        idx_np = idxs.numpy()
        r_dir = r_dir.cuda(non_blocking=True)
        r_cen = r_cen.cuda(non_blocking=True)
        k_t = k_t.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            d_rk_dir = loss_fn(r_dir, k_t).flatten().float()
            d_rk_cen = loss_fn(r_cen, k_t).flatten().float()
            d_rk_min = torch.minimum(d_rk_dir, d_rk_cen)
            d_rf_min = d_rk_min.clone()
            diff_m = same_kf == 0
            if diff_m.any():
                f_sub = f_t[diff_m].cuda(non_blocking=True)
                d_rf_min[diff_m] = torch.minimum(
                    loss_fn(r_dir[diff_m], f_sub).flatten().float(),
                    loss_fn(r_cen[diff_m], f_sub).flatten().float(),
                )
        lpips_rk_dir[idx_np] = d_rk_dir.cpu().numpy()
        lpips_rk_cen[idx_np] = d_rk_cen.cpu().numpy()
        lpips_rk_min[idx_np] = d_rk_min.cpu().numpy()
        lpips_rf_min[idx_np] = d_rf_min.cpu().numpy()
        raw_dark_bg[idx_np] = dark_bg.numpy().astype(np.uint8)
        raw_red_frac[idx_np] = red_f.numpy()
        grad_ratio_kr[idx_np] = g_kr.numpy()
        grad_ratio_fr[idx_np] = g_fr.numpy()
        ink_delta_kr[idx_np] = d_kr.numpy()
        ink_delta_fr[idx_np] = d_fr.numpy()
        done += len(idx_np)
        if done % 20000 < args.batch:
            print(f"[G2a] {done}/{n} ({done / max(time.time() - t0, 1e-3):.1f} img/s)", flush=True)

    assert done == n, (done, n)
    np.savez(
        args.out_dir / "g2a_lpips_audit.npz",
        img_id=np.array([r["img_id"] for r in rows], dtype="U32"),
        lpips_rk_dir=lpips_rk_dir, lpips_rk_cen=lpips_rk_cen,
        lpips_rk_min=lpips_rk_min, lpips_rf_min=lpips_rf_min,
        raw_dark_bg=raw_dark_bg, raw_red_frac=raw_red_frac,
        grad_ratio_kr=grad_ratio_kr, grad_ratio_fr=grad_ratio_fr,
        ink_delta_kr=ink_delta_kr, ink_delta_fr=ink_delta_fr,
    )
    slots = np.array([r["slot_name"] for r in rows])
    by_slot = {}
    for sl in sorted(set(slots)):
        m = slots == sl
        by_slot[sl] = dict(
            n=int(m.sum()),
            lpips_rk_p50=round(float(np.median(lpips_rk_min[m])), 4),
            lpips_rk_p90=round(float(np.percentile(lpips_rk_min[m], 90)), 4),
            lpips_rk_p95=round(float(np.percentile(lpips_rk_min[m], 95)), 4),
            lpips_rk_gt_045=int((lpips_rk_min[m] > 0.45).sum()),
            lpips_rf_gt_045=int((lpips_rf_min[m] > 0.45).sum()),
            dark_bg_pct=round(float(raw_dark_bg[m].mean() * 100), 1),
            red_seal_gt_002=int((raw_red_frac[m] > 0.02).sum()),
        )
    summary = dict(
        total=n, elapsed_seconds=round(time.time() - t0, 2),
        lpips_rk_p50=round(float(np.median(lpips_rk_min)), 4),
        lpips_rk_p90=round(float(np.percentile(lpips_rk_min, 90)), 4),
        lpips_rk_p95=round(float(np.percentile(lpips_rk_min, 95)), 4),
        lpips_rk_gt_040=int((lpips_rk_min > 0.40).sum()),
        lpips_rk_gt_045=int((lpips_rk_min > 0.45).sum()),
        lpips_rk_gt_050=int((lpips_rk_min > 0.50).sum()),
        lpips_rf_gt_045=int((lpips_rf_min > 0.45).sum()),
        dark_bg_total=int(raw_dark_bg.sum()),
        red_seal_gt_002=int((raw_red_frac > 0.02).sum()),
        by_slot=by_slot,
    )
    (args.out_dir / "g2a_lpips_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("G2a SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
