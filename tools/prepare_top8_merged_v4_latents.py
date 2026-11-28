"""Copy flux latents and encode 121,920 new_v4 images with sd-vae-ft-ema (high-throughput batching), then emit s4_top8_merged.json."""
import csv
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

ROOT = Path("/root/Workspace/DiT")
NEW8_DIR = ROOT / "assets/new8_20261115"
OUT_DIR = ROOT / "assets/top8_merged_v4_20261127"
MERGED_CSV = OUT_DIR / "train_merged.csv"
STD_DIR = OUT_DIR / "std_bbox64"
LATENTS_DIR = OUT_DIR / "latents"
VAE_DIR = ROOT / "pretrained_models/sd-vae-ft-ema"

SF = 0.17382337054525954
SHIFT = 1.227033472576295
SHARD_SIZE = 10240
BATCH_SIZE = 192


def load_rgb_tensor(path_str: str):
    with Image.open(path_str) as im:
        rgb = im.convert("RGB")
        if rgb.size != (256, 256):
            rgb = rgb.resize((256, 256), Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
        return arr.transpose(2, 0, 1)


def main():
    t0 = time.time()
    with MERGED_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))

    new_rows = [r for r in all_rows if r["dataset_group"] == "new"]
    print(f"Total rows={len(all_rows)}, new_rows to encode={len(new_rows)}", flush=True)

    LATENTS_DIR.mkdir(parents=True, exist_ok=True)
    for old_sp in LATENTS_DIR.glob("shard_*.npz"):
        old_sp.unlink()

    existing_shards = sorted((NEW8_DIR / "latents_binary").glob("shard_*.npz"))
    for sp in existing_shards:
        shutil.copy2(sp, LATENTS_DIR / sp.name)
    shard_idx = len(existing_shards)
    print(f"Copied {shard_idx} existing flux latent shards", flush=True)

    vae = AutoencoderKL.from_pretrained(VAE_DIR, torch_dtype=torch.float16).cuda().eval()

    shard_latents = []
    shard_ids = []
    shard_names = []
    t_enc = time.time()

    def flush_shard():
        nonlocal shard_idx, shard_latents, shard_ids, shard_names
        if not shard_ids:
            return
        lat_arr = np.concatenate(shard_latents, axis=0)
        id_arr = np.array(shard_ids, dtype=np.int64)
        name_arr = np.array(shard_names)
        sp = LATENTS_DIR / f"shard_{shard_idx:05d}.npz"
        np.savez(sp, latents=lat_arr, img_ids=id_arr, names=name_arr)
        print(f"  wrote {sp.name} ({len(id_arr)} rows)", flush=True)
        shard_idx += 1
        shard_latents.clear()
        shard_ids.clear()
        shard_names.clear()

    with ThreadPoolExecutor(max_workers=16) as io_pool, torch.inference_mode():
        for begin in range(0, len(new_rows), BATCH_SIZE):
            batch = new_rows[begin:begin + BATCH_SIZE]
            imgs = list(io_pool.map(load_rgb_tensor, [r["image_path"] for r in batch]))
            x = torch.from_numpy(np.stack(imgs)).to(device="cuda", dtype=torch.float16, non_blocking=True)
            mode = vae.encode(x).latent_dist.mode()
            z = ((mode.float() - SHIFT) * SF).to(torch.float16).cpu().numpy()
            shard_latents.append(z)
            shard_ids.extend(int(r["img_id"]) for r in batch)
            shard_names.extend(os.path.basename(r["image_path"]) for r in batch)
            if sum(len(a) for a in shard_latents) >= SHARD_SIZE:
                flush_shard()
            done = min(begin + BATCH_SIZE, len(new_rows))
            if done % 10240 == 0 or done == len(new_rows):
                dt = time.time() - t_enc
                rate = done / max(dt, 1e-6)
                eta = (len(new_rows) - done) / max(rate, 1e-6)
                print(f"VAE encoded {done}/{len(new_rows)} ({done/len(new_rows)*100:.1f}%) | {rate:.1f} img/s | eta {eta:.0f}s", flush=True)
    flush_shard()

    spec = json.loads((NEW8_DIR / "new8_S4_binary.json").read_text(encoding="utf-8"))
    spec["arm"] = "top8_merged_v4_20261127_S4_binary"
    spec["machine"] = "3090"
    spec["config"].update(
        batch=512,
        microbatch=128,
        workers=8,
        output=str(OUT_DIR / "runs/S4_top8_merged_v4"),
        data_csv=str(MERGED_CSV),
        latent_shards_dir=str(LATENTS_DIR),
        std_soft_root=str(STD_DIR),
        condition_tables_root=str(NEW8_DIR),
        char_remap_json=str(OUT_DIR / "char_remap.json"),
        callig_remap_json=str(NEW8_DIR / "callig_remap.json"),
        font_remap_json=str(NEW8_DIR / "font_remap.json"),
        vae_path=str(VAE_DIR),
        eval_csv="",
    )
    spec["identity"]["study"] = "top8_merged_v4_20261127"
    spec["identity"]["arm"] = "top8_merged_v4_20261127_S4_binary"
    spec["identity"]["config"] = dict(spec["config"])
    spec["identity"]["train_csv_sha256"] = hashlib.sha256(MERGED_CSV.read_bytes()).hexdigest()
    (OUT_DIR / "s4_top8_merged.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"LATENTS_DONE n_shards={shard_idx} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
