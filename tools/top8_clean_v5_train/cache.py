"""Rebuild the exact selected latent set; re-encode changed pixels, reuse audited identical inputs."""
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

from .prepare import OLD, OUT, ROOT, save, sha

SF, SHIFT = .17382337054525954, 1.227033472576295


def load_image(row):
    with Image.open(row['image_path']) as image:
        gray = np.asarray(image.convert('L'))
        fingerprint = hashlib.sha256(str(gray.shape).encode() + gray.tobytes()).hexdigest()
        assert fingerprint == row['pixel_sha256'], row['img_id']
        image = image.convert('RGB')
        if image.size != (256, 256):
            image = image.resize((256, 256), Image.Resampling.BICUBIC)
        return (np.asarray(image, dtype=np.float32) / 127.5 - 1).transpose(2, 0, 1)


def main():
    begun = time.monotonic()
    rows = list(csv.DictReader((OUT / 'train.csv').open(encoding='utf-8-sig')))
    old_rows = {int(r['img_id']): r for r in csv.DictReader(
        (OLD / 'train_merged.csv').open(encoding='utf-8-sig'))}
    wanted = {int(r['img_id']): r for r in rows}
    reusable = set()
    for ident, r in wanted.items():
        old = old_rows[ident]
        for k in ('calligrapher_id', 'script_id', 'character_id'):
            assert r[k] == old[k], (ident, k)
        if (r['dataset_group'] == 'new' and r['processing'] == 'preserve_v4_bytes'
                and r['pixel_sha256'] == r['source_pixel_sha256']
                and r['source_image_path'] == old['image_path']):
            reusable.add(ident)
    output = OUT / 'latents'
    output.mkdir(exist_ok=True)
    assert not list(output.glob('shard_*.npz')), 'Refusing to overwrite a partial cache'
    index, seen, shards = 0, set(), []

    def write(latents, ids):
        nonlocal index
        assert len(latents) == len(ids) and latents.shape[1:] == (4, 32, 32)
        assert np.isfinite(latents).all()
        assert not seen.intersection(ids)
        seen.update(ids)
        path = output / f'shard_{index:05d}.npz'
        np.savez(path, latents=latents.astype(np.float16), img_ids=np.asarray(ids, dtype=np.int64),
                 names=np.asarray([os.path.basename(wanted[i]['image_path']) for i in ids]))
        shards.append(dict(path=str(path), rows=len(ids), sha256=sha(path)))
        index += 1
        print(f'cache {path.name}: {len(ids)} rows; total={len(seen)}', flush=True)

    for path in sorted((OLD / 'latents').glob('shard_*.npz')):
        with np.load(path, allow_pickle=False) as shard:
            ids = shard['img_ids']
            take = np.asarray([i for i, ident in enumerate(ids) if int(ident) in reusable])
            if len(take):
                selected = [int(x) for x in ids[take]]
                write(shard['latents'][take], selected)
    assert seen == reusable, 'Missing or duplicate unchanged source latent'
    pending = [r for r in rows if int(r['img_id']) not in reusable]
    print(f'Reused {len(reusable)} audited unchanged inputs; encoding {len(pending)} changed inputs', flush=True)
    vae = AutoencoderKL.from_pretrained(ROOT / 'pretrained_models/sd-vae-ft-ema',
                                      torch_dtype=torch.float16).cuda().eval()
    chunks, ids = [], []
    with ThreadPoolExecutor(max_workers=16) as pool, torch.inference_mode():
        for begin in range(0, len(pending), 192):
            batch = pending[begin:begin + 192]
            images = list(pool.map(load_image, batch))
            tensor = torch.from_numpy(np.stack(images)).to('cuda', dtype=torch.float16)
            z = ((vae.encode(tensor).latent_dist.mode().float() - SHIFT) * SF).half().cpu().numpy()
            chunks.append(z)
            ids.extend(int(r['img_id']) for r in batch)
            if len(ids) >= 10240 or begin + 192 >= len(pending):
                write(np.concatenate(chunks), ids)
                chunks, ids = [], []
            if begin % 1920 == 0:
                print(f'encoded {min(begin+192, len(pending))}/{len(pending)} elapsed={time.monotonic()-begun:.1f}s', flush=True)
    assert seen == set(wanted)
    save(OUT / 'cache_complete.json', dict(rows=len(seen), reused=len(reusable), encoded=len(pending),
         train_csv_sha256=sha(OUT / 'train.csv'), source_csv_sha256=sha(OLD / 'train_merged.csv'),
         source_spec_sha256=sha(OLD / 's4_top8_merged.json'), scaling_factor=SF, shift_factor=SHIFT,
         reuse_rule='same img_id, same condition IDs, original image_path, preserve_v4_bytes and equal audited pixel hashes',
         shards=shards, seconds=time.monotonic()-begun))
    print('CACHE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
