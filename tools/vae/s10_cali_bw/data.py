"""Data pipeline for S10-cali-BW (VAE.md section 2/8).

Layout under --output/experiments dir:

    data/
      split.json            {train/val/test index lists, counts, seed}
      rows.csv              validated metadata (all rows, split column)
      images_u8.bin         uint8[N,256,256]  (mmap)
      img_hash.bin          uint8[N,16]      content hashes (mmap)
      ink_mean.bin          float32[N]       per-image soft ink mean
      latents_f16.bin       float16[N,4,32,32] RAW unscaled latent (mmap)
      meta.npz              script/callig/char/pair/source/inverted ids
      cache_manifest.json   provenance + contract

Latent contract (verified against src/data/vae_io.py + runtime/evaluate.py):
    DiT stored latent z_stored = quant_conv(enc(x))[:, :4] * 0.18215  (shift=0)
    decoder input           z_raw     = z_stored / 0.18215 + 0 = quant_conv mean
    We cache z_raw (fp16) = "post_quant_conv 之前的原生 latent".
    post_quant_conv is TRAINABLE -> its output is never cached.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

SCALING = 0.18215
SHIFT = 0.0
SIZE = 256
LAT = (4, 32, 32)
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = 0, 1, 2

REQUIRED_COLS = ["img_id", "image_path", "calligrapher", "calligrapher_id",
                 "script", "script_id", "character", "character_id",
                 "slot_name", "pair_id", "source",
                 "max_stroke_width", "is_inverted", "ink_ratio"]


def load_rows(csv_path, data_root):
    """Validate CSV + file existence. Returns list of dict rows (row order)."""
    data_root = Path(data_root)
    rows = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLS if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")
        for i, r in enumerate(rd):
            p = r["image_path"]
            full = p if os.path.isabs(p) else str(data_root / p)
            if not os.path.isfile(full):
                raise FileNotFoundError(f"row {i} img_id={r.get('img_id')}: {full}")
            r["_full"] = full
            rows.append(r)
    return rows


def _decode_png(path):
    """Worker: PNG -> (u8 HxW array, ink_mean float). Strict, no fallback."""
    from PIL import Image
    im = Image.open(path)
    im.load()
    if im.mode != "L":
        im = im.convert("L")
    a = np.asarray(im, dtype=np.uint8)
    if a.shape != (SIZE, SIZE):
        raise ValueError(f"{path}: shape {a.shape} != {(SIZE, SIZE)}")
    return a


def _ink_mean_u8(a, inverted):
    g = a.astype(np.float32) / 255.0
    m = g if inverted else 1.0 - g
    return float(m.mean())


def build_image_cache(rows, out_dir, workers=16):
    """Phase A: decode every PNG -> images_u8.bin + img_hash.bin + ink_mean.bin."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    img_bin = out_dir / "images_u8.bin"
    hash_bin = out_dir / "img_hash.bin"
    ink_bin = out_dir / "ink_mean.bin"
    if img_bin.exists() and hash_bin.exists() and ink_bin.exists():
        print(f"[cache] image bins exist, skipping decode ({n} rows)", flush=True)
        return

    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    done = 0
    with open(img_bin, "wb") as f_img, open(hash_bin, "wb") as f_h, \
            open(ink_bin, "wb") as f_k:
        # stream decode with a process pool; write in row order
        with ProcessPoolExecutor(max_workers=workers) as ex:
            it = ex.map(_decode_png, [r["_full"] for r in rows],
                        chunksize=64)
            for i, a in enumerate(it):
                f_img.write(np.ascontiguousarray(a).tobytes())
                inv = rows[i]["is_inverted"] == "1"
                f_h.write(hashlib.sha1(a.tobytes()).digest())
                f_k.write(np.array([_ink_mean_u8(a, inv)], np.float32).tobytes())
                done += 1
                if done % 20000 == 0:
                    el = time.time() - t0
                    print(f"[cache] decode {done}/{n}  {done/el:.0f}/s", flush=True)
    print(f"[cache] decode done {done} in {time.time()-t0:.0f}s", flush=True)


def _check_inverted(rows, images_u8, sample=4000, seed=0):
    """Sanity: is_inverted=1 should correlate with bright mean (white bg)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rows), min(sample, len(rows)), replace=False)
    inv_mean, norm_mean = [], []
    for i in idx:
        a = images_u8[int(i)]
        (inv_mean if rows[int(i)]["is_inverted"] == "1" else norm_mean).append(
            float(a.mean()))
    inv_mean = np.array(inv_mean); norm_mean = np.array(norm_mean)
    res = {"n_inverted": int(len(inv_mean)), "n_normal": int(len(norm_mean)),
           "inv_mean_px": float(inv_mean.mean()) if len(inv_mean) else None,
           "norm_mean_px": float(norm_mean.mean()) if len(norm_mean) else None}
    if len(inv_mean) and len(norm_mean):
        # inverted = white glyph on dark bg -> LOWER mean brightness than
        # normal black-glyph-on-white images (verified on unified_raw:
        # inv ~177 vs norm ~201 mean px). The class is mixed but the
        # aggregate polarity holds.
        res["consistent"] = bool(inv_mean.mean() < norm_mean.mean())
    else:
        res["consistent"] = None
    return res


def make_split(rows, images_u8, hash_arr, exclude_img_ids, seed=20261115,
               val_n=4096, test_n=4096, min_per_script=64):
    """Stratified split. Same content hash never crosses splits.

    exclude_img_ids (existing DiT eval panels) are barred from train/val and
    absorbed into the test pool first.
    """
    n = len(rows)
    scripts = sorted({int(r["script_id"]) for r in rows})
    by_script = {s: [] for s in scripts}
    for i, r in enumerate(rows):
        by_script[int(r["script_id"])].append(i)

    rng = np.random.default_rng(seed)
    # quota: every script >= min_per_script in each of val/test, remainder ~ size
    def quotas(total):
        q = {s: min_per_script for s in scripts}
        left = total - sum(q.values())
        sizes = np.array([len(by_script[s]) for s in scripts], float)
        add = np.floor(left * sizes / sizes.sum()).astype(int)
        for s, a in zip(scripts, add):
            q[s] += int(a)
        # distribute rounding remainder by largest fractional part
        rem = total - sum(q.values())
        frac = left * sizes / sizes.sum() - add
        for s in [scripts[i] for i in np.argsort(-frac)][:rem]:
            q[s] += 1
        return q

    q_val, q_test = quotas(val_n), quotas(test_n)

    # content-hash groups: assign whole groups together
    hash_to_rows = {}
    for i in range(n):
        hash_to_rows.setdefault(hash_arr[i].tobytes(), []).append(i)
    groups = list(hash_to_rows.values())
    rng.shuffle(groups)

    val_set, test_set, train_set = set(), set(), set()
    # pass 1: excluded ids -> test
    excl = {int(i) for i in exclude_img_ids}
    for g in groups:
        ids = {int(rows[i]["img_id"]) for i in g}
        if ids & excl:
            test_set.update(g)

    # pass 2: fill val then test respecting script quotas
    def fill(target_set, quota):
        cnt = {s: 0 for s in scripts}
        for s in target_set:
            cnt[int(rows[s]["script_id"])] += 1
        for g in groups:
            if any(i in target_set or i in val_set or i in test_set
                   for i in g):
                continue
            s = int(rows[g[0]]["script_id"])
            if cnt[s] < quota[s]:
                target_set.update(g)
                cnt[s] += len(g)

    fill(val_set, q_val)
    fill(test_set, q_test)

    assigned = val_set | test_set
    for i in range(n):
        if i not in assigned:
            train_set.add(i)
    # quota shortfall guard: if a script couldn't reach min (tiny script),
    # that's acceptable only if the script has < min_per_script rows total.
    short = {s: (q_val[s], sum(1 for i in val_set
                               if int(rows[i]["script_id"]) == s))
             for s in scripts}
    short = {s: v for s, v in short.items() if v[1] < min(v[0],
               len(by_script[s]))}
    split = np.full(n, SPLIT_TRAIN, np.int8)
    for i in val_set:
        split[i] = SPLIT_VAL
    for i in test_set:
        split[i] = SPLIT_TEST
    return {
        "seed": seed, "val_n": val_n, "test_n": test_n,
        "min_per_script": min_per_script,
        "quota_val": q_val, "quota_test": q_test,
        "val_shortfall": short,
        "n_train": len(train_set), "n_val": len(val_set), "n_test": len(test_set),
        "split": split,
    }


def build_latent_cache(rows, images_u8, out_dir, vae_path, device="cuda",
                       batch=64, dtype="bfloat16"):
    """Phase B: frozen SD encoder -> latents_f16.bin (raw quant_conv mean)."""
    import torch
    from diffusers import AutoencoderKL

    out_dir = Path(out_dir)
    lat_bin = out_dir / "latents_f16.bin"
    n = len(rows)
    if lat_bin.exists():
        print(f"[cache] latents exist, skipping encode ({n})", flush=True)
        return

    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32)
    vae = vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    with open(lat_bin, "wb") as f:
        for i in range(0, n, batch):
            arr = np.stack([images_u8[j] for j in range(i, min(i + batch, n))])
            g = torch.from_numpy(arr).float() / 255.0          # (B,H,W)
            x = (2 * g - 1).unsqueeze(1).repeat(1, 3, 1, 1)    # (B,3,H,W)
            x = x.to(device, non_blocking=True)
            with torch.inference_mode(), \
                    torch.autocast("cuda", dtype=getattr(torch, dtype)):
                h = vae.quant_conv(vae.encoder(x)).float()
            z = h[:, :4].cpu().half().numpy()                  # raw, unscaled
            f.write(np.ascontiguousarray(z).tobytes())
            del arr, g, x, h, z
            if (i // batch) % 50 == 0:
                el = time.time() - t0
                done = min(i + batch, n)
                print(f"[cache] encode {done}/{n}  {done/el:.0f}/s", flush=True)
    print(f"[cache] encode done in {time.time()-t0:.0f}s", flush=True)


def write_meta(rows, split, out_dir, vae_path, csv_path, encoder_hash=None):
    out_dir = Path(out_dir)
    n = len(rows)
    meta = {
        "img_id": np.array([int(r["img_id"]) for r in rows], np.int64),
        "script_id": np.array([int(r["script_id"]) for r in rows], np.int16),
        "callig_id": np.array([int(r["calligrapher_id"]) for r in rows], np.int32),
        "callig_name": np.array([r["calligrapher"] for r in rows], "<U16"),
        "char_id": np.array([int(r["character_id"]) for r in rows], np.int32),
        "pair_id": np.array([int(r["pair_id"]) for r in rows], np.int32),
        "is_inverted": np.array([r["is_inverted"] == "1" for r in rows], bool),
        "ink_ratio": np.array([float(r["ink_ratio"]) for r in rows], np.float32),
        "max_stroke": np.array([float(r["max_stroke_width"]) for r in rows],
                               np.float32),
        "split": split["split"],
    }
    # stable source ids by sorted unique name
    srcs = sorted({r["source"] for r in rows})
    src_map = {s: i for i, s in enumerate(srcs)}
    meta["source_id"] = np.array([src_map[r["source"]] for r in rows], np.int8)
    meta["source_names"] = np.array(srcs)
    np.savez(out_dir / "meta.npz", **meta)

    # rows.csv with split column for humans
    cols = [c for c in rows[0].keys() if not c.startswith("_")]
    with open(out_dir / "rows.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["split"])
        w.writeheader()
        for i, r in enumerate(rows):
            rr = {c: r[c] for c in cols}
            rr["split"] = int(split["split"][i])
            w.writerow(rr)

    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "csv": str(csv_path),
        "n_rows": n,
        "split": {k: v for k, v in split.items() if k != "split"},
        "vae_path": vae_path,
        "scaling_factor": SCALING, "shift_factor": SHIFT,
        "latent_contract": "z_raw = quant_conv(enc(x))[:,:4] (fp16, unscaled); "
                           "DiT stored = z_raw*0.18215; decode pqc(z_raw)->dec",
        "encoder_hash": encoder_hash,
        "image_dtype": "uint8[N,256,256] grayscale PNG",
        "latent_dtype": "float16[N,4,32,32]",
    }
    (out_dir / "cache_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
