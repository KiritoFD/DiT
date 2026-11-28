# -*- coding: utf-8 -*-
"""P0c — 合成 Route A 的 latent 库 latents_klein_a。

train.csv 行序为权威行序；每行 latent =
  合格行 -> latents_klein_v2 的重编 Klein latent（SF=0.18215 / SHIFT=0）
  回退行 -> 基座 latents/ 的原 GT latent（坐标系一致）
names 一律取 train.csv image_path 的 basename（MCCDLatentDataset 会逐行硬校验）。

校验: id 全覆盖/唯一、names 与 CSV 一致、全有限；再抽样解码 round-trip
（合格行 vs Klein png、回退行 vs GT png）SSIM>=0.90。
"""
import csv
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from .imgops import luma01, ssim_pair


def _load_shards(shards_dir):
    # ⚠ NpzFile 每次下标访问都会从 zip 重读整个数组 —— 必须先整读一次再切片,
    #   否则每个 shard 被重读 N_rows 遍 (2026-11-17 实测把 merge 卡成小时级)。
    table = {}
    for sp in sorted(glob.glob(str(Path(shards_dir) / 'shard_*.npz'))):
        with np.load(sp) as d:
            latents = d['latents']
            img_ids = d['img_ids']
        for i, k in enumerate(img_ids):
            table[int(k)] = latents[i]
    return table


def _t():
    return time.strftime('%H:%M:%S')


def run(plan):
    root = Path(plan['root'])
    sf = float(plan['vae_scaling_factor']); shift = float(plan['vae_shift_factor'])
    print(f"[merge] loading csv... {_t()}", flush=True)
    rows = list(csv.DictReader(open(plan['train_csv']['path'], encoding='utf-8-sig')))
    manifest = {int(r['img_id']): r for r in csv.DictReader(open(root / 'manifest.csv', encoding='utf-8-sig'))}
    klein_src = plan.get('klein_latents_source') or str(root / 'latents_klein_v2')
    print(f"[merge] loading klein shards ({klein_src})... {_t()}", flush=True)
    klein_v2 = _load_shards(klein_src)
    print(f"[merge] loading base shards... {_t()}", flush=True)
    base = _load_shards(plan['base_latents_dir'])
    out = root / 'latents_klein_a'
    out.mkdir(parents=True, exist_ok=True)
    shard_size = int(plan.get('shard_size', 5120))
    print(f"[merge] shards loaded, writing {len(rows)} rows... {_t()}", flush=True)

    n_q = n_fb = 0
    buf, shard_idx, t0 = [], 0, time.time()
    seen = set()

    def flush():
        nonlocal buf, shard_idx
        if not buf:
            return
        np.savez(out / f'shard_{shard_idx:05d}.npz',
                 latents=np.stack([b[0] for b in buf]).astype(np.float16),
                 img_ids=np.asarray([b[1] for b in buf], dtype=np.int64),
                 names=np.asarray([b[2] for b in buf]))
        shard_idx += 1
        buf = []

    import os
    for r in rows:
        img_id = int(r['img_id'])
        if img_id in seen:
            raise ValueError(f'duplicate img_id in train.csv: {img_id}')
        seen.add(img_id)
        m = manifest[img_id]
        if int(m['qualified']) and img_id in klein_v2:
            lat = klein_v2[img_id]
            n_q += 1
        else:
            if img_id not in base:
                raise ValueError(f'img_id {img_id} missing from base latents')
            lat = base[img_id]
            n_fb += 1
        buf.append((lat, img_id, Path(r['image_path']).name))
        if len(buf) >= shard_size:
            flush()
    flush()

    prov = dict(
        artifact='DiT latent shards', shards_dir=str(out),
        n_shards=len(glob.glob(str(out / 'shard_*.npz'))), n_rows=len(rows),
        source_csv=plan['train_csv']['path'], img_root='.',
        vae_dir=plan['vae'], encode_mode='mode',
        encode_convention='z_stored = (posterior.mode() - SHIFT) * SF',
        decode_convention='x = vae.decode(z_stored / SF + SHIFT)',
        scaling_factor=sf, shift_factor=shift,
        contract=f'coordinates identical to {plan["base_latents_dir"]} '
                 f'(SF={sf}, SHIFT={shift}) -- matches the fork base run resolved_config',
        klein_source=klein_src,
        klein_rows_used=n_q, gt_rows_fallback=n_fb,
        row_order='train csv row order (authoritative)', created=time.strftime('%F %T'))
    (out / 'PROVENANCE.json').write_text(json.dumps(prov, ensure_ascii=False, indent=2),
                                         encoding='utf-8')

    # hard checks mirroring MCCDLatentDataset: names vs CSV basenames, uniqueness, finite
    ids_all, names_all, lat_all = [], [], []
    for sp in sorted(out.glob('shard_*.npz')):
        with np.load(sp) as d:
            assert 'names' in d, f'{sp} missing names key'
            ids_all.append(d['img_ids']); names_all.append(d['names']); lat_all.append(d['latents'])
    ids_all = np.concatenate(ids_all); names_all = np.concatenate(names_all)
    lat_all = np.concatenate(lat_all)
    assert len(set(ids_all.tolist())) == len(ids_all) == len(rows), 'id coverage/unique mismatch'
    for k, r in enumerate(rows):
        assert names_all[k] == Path(r['image_path']).name, f'name mismatch row {k}'
    assert bool(np.isfinite(lat_all.astype(np.float32)).all()), 'non-finite latents'

    ssim_q, ssim_fb = _roundtrip(plan, out, rows, manifest)
    print(f"[merge] roundtrip done {_t()}", flush=True)
    print(f'[latents_klein_a] {len(rows)} rows / {shard_idx} shards '
          f'({n_q} klein, {n_fb} gt-fallback) in {time.time()-t0:.0f}s; '
          f'roundtrip ssim klein={ssim_q:.4f} gt={ssim_fb:.4f}', flush=True)
    if min(ssim_q, ssim_fb) < 0.90:
        raise ValueError(f'round-trip SSIM below 0.90: klein={ssim_q:.4f} gt={ssim_fb:.4f}')
    return dict(n_rows=len(rows), klein=n_q, fallback=n_fb,
                ssim_klein=float(ssim_q), ssim_gt=float(ssim_fb))


def _roundtrip(plan, out, rows, manifest, per_group=8):
    """抽样解码并与源 PNG 比 SSIM（合格组 vs Klein、回退组 vs GT）。"""
    from diffusers import AutoencoderKL
    from PIL import Image
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vae = AutoencoderKL.from_pretrained(plan['vae'], local_files_only=True).to(device).eval()
    sf = float(plan['vae_scaling_factor']); shift = float(plan['vae_shift_factor'])
    table = _load_shards(out)
    result = {}
    for group in ('klein', 'gt'):
        want = [r for r in rows
                if (group == 'klein') == (int(manifest[int(r['img_id'])]['qualified']) == 1)][:per_group]
        if not want:
            continue
        lats = torch.from_numpy(np.stack([table[int(r['img_id'])] for r in want])).float().to(device)
        with torch.no_grad():
            pred = vae.decode(lats / sf + shift).sample
        refs = []
        for r in want:
            src = manifest[int(r['img_id'])]['klein_path'] if group == 'klein' else r['image_path']
            im = Image.open(src).convert('RGB')
            a = np.asarray(im, copy=True).astype(np.float32) / 127.5 - 1
            refs.append(a.transpose(2, 0, 1))
        ref = torch.from_numpy(np.stack(refs)).to(device)
        result[group] = float(ssim_pair(luma01(pred), luma01(ref)).mean())
    return result.get('klein', 1.0), result.get('gt', 1.0)


if __name__ == '__main__':
    raise SystemExit('run via tools.klein_posttrain.p0_prepare')
