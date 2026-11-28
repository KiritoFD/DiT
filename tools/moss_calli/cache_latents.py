#!/usr/bin/env python3
"""FLUX.2 VAE latent 全量缓存：unified_raw -> latents fp16 mmap [N,128,16,16]。

契约（src/moss_calli/vae_contract.py）：
  灰度 PNG -> 复制 RGB -> [-1,1] -> encode().latent_dist.mode()
  -> pack2 -> BN running stats 归一化 -> fp16

输出（--out-dir）：
  latents.f16.bin      memmap [N,128,16,16] fp16，行序=处理顺序
  index.csv            row_idx,img_id,image_path,calligrapher,script,character,...
  valid_rows.npy       已完成行（断点续传）
  latent_contract.json VAE/BN/pack/极性契约
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.moss_calli.vae_contract import encode_moss, latent_contract

LATENT_SHAPE = (128, 16, 16)


def load_rows(csv_path: Path, exclude_csvs=(), split_npz=None,
              split_name="train") -> list[dict]:
    rows = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            r["_row"] = i
            rows.append(r)
    if exclude_csvs:
        ex = set()
        for p in exclude_csvs:
            with open(p, encoding="utf-8-sig", newline="") as f:
                ex.update(int(r["img_id"]) for r in csv.DictReader(f)
                          if r.get("img_id"))
        rows = [r for r in rows if int(r["img_id"]) not in ex]
    if split_npz is not None:
        # split_idx.npz 的索引对应 CSV 原始行号（含被排除行），先映射回
        z = np.load(split_npz)
        keep = set(z[split_name].tolist())
        rows = [r for r in rows if r["_row"] in keep]
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path,
                    help="unified_raw 图像根目录")
    ap.add_argument("--vae-dir", required=True, type=Path,
                    help="moss_image_base_minimal（含 vae/ 子目录）")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--exclude-csv", type=Path, action="append", default=[])
    ap.add_argument("--split-npz", type=Path, default=None)
    ap.add_argument("--split-name", default="train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from diffusers import AutoencoderKLFlux2
    rows = load_rows(args.csv, args.exclude_csv, args.split_npz,
                     args.split_name)
    if args.limit:
        rows = rows[:args.limit]
    n = len(rows)
    print(f"[cache] rows={n}", flush=True)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    lat_path = out / "latents.f16.bin"
    idx_path = out / "index.csv"
    valid_path = out / "valid_rows.npy"

    # memmap：首次创建按 n 分配；续跑复用已有文件
    if lat_path.exists():
        arr = np.memmap(lat_path, dtype=np.float16, mode="r+",
                        shape=(n,) + LATENT_SHAPE)
    else:
        arr = np.memmap(lat_path, dtype=np.float16, mode="w+",
                        shape=(n,) + LATENT_SHAPE)

    done = np.load(valid_path) if valid_path.exists() else np.zeros(0, np.int64)
    done_set = set(done.tolist())
    print(f"[cache] resume: {len(done_set)}/{n} done", flush=True)

    vae = AutoencoderKLFlux2.from_pretrained(
        str(args.vae_dir), subfolder="vae", torch_dtype=torch.float32
    ).eval().to(args.device)
    contract = latent_contract(vae, args.vae_dir)

    t0 = time.time()
    bs = args.batch
    for bi in range(0, n, bs):
        chunk = rows[bi:bi + bs]
        if all((bi + j) in done_set for j in range(len(chunk))):
            continue
        imgs = []
        for r in chunk:
            p = args.data_root / r["image_path"]
            im = Image.open(p).convert("L")
            g = np.asarray(im, dtype=np.float32) / 255.0
            imgs.append(np.stack([g, g, g], 0))
        x = torch.from_numpy(np.stack(imgs)).to(args.device)
        x = x * 2 - 1
        z = encode_moss(vae, x)                       # [B,128,16,16] fp32
        arr[bi:bi + len(chunk)] = z.half().cpu().numpy()
        arr.flush()
        # 逐 chunk 写 index（只写一次头+追加新行）
        mode = "a" if idx_path.exists() else "w"
        with open(idx_path, mode, newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if mode == "w":
                w.writerow(["row_idx", "img_id", "image_path", "calligrapher",
                            "calligrapher_id", "script", "script_id",
                            "character", "character_id", "source",
                            "is_inverted", "ink_ratio"])
            for j, r in enumerate(chunk):
                w.writerow([bi + j, r["img_id"], r["image_path"],
                            r["calligrapher"], r["calligrapher_id"],
                            r["script"], r["script_id"], r["character"],
                            r["character_id"], r["source"],
                            r["is_inverted"], r["ink_ratio"]])
        done = np.union1d(done, np.arange(bi, bi + len(chunk)))
        np.save(valid_path, done)
        if (bi // bs) % 20 == 0:
            rate = (bi + len(chunk)) / max(time.time() - t0, 1e-6)
            print(f"[cache] {bi + len(chunk)}/{n} {rate:.0f} img/s", flush=True)

    contract["n_rows"] = n
    contract["index_csv"] = "index.csv"
    contract["latents"] = "latents.f16.bin"
    contract["latents_dtype"] = "float16"
    contract["latents_shape"] = [n] + list(LATENT_SHAPE)
    # BN 运行统计逐值记录（契约可复核）
    bn = vae.bn
    contract["bn_running_mean"] = bn.running_mean.detach().cpu().tolist()
    contract["bn_running_var"] = bn.running_var.detach().cpu().tolist()
    contract["bn_eps"] = float(vae.config.batch_norm_eps)
    (out / "latent_contract.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8")
    print(f"[cache] done in {time.time()-t0:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
