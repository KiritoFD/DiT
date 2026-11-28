"""Cache latents for the pure-clean set: reuse flux rows, encode Klein-cleaned rows."""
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

ROOT = Path('/root/Workspace/DiT')
OUT = ROOT / 'assets/top8_pure_clean_20261129'
OLD_LATENTS = ROOT / 'assets/top8_clean_v5_train_20261128/latents'
SF, SHIFT = .17382337054525954, 1.227033472576295


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_image(row):
    with Image.open(row['image_path']) as image:
        image = image.convert('RGB')
        if image.size != (256, 256):
            image = image.resize((256, 256), Image.Resampling.BICUBIC)
        return (np.asarray(image, dtype=np.float32) / 127.5 - 1).transpose(2, 0, 1)


def main():
    begun = time.monotonic()
    rows = list(csv.DictReader((OUT / 'train.csv').open(encoding='utf-8-sig')))
    wanted = {int(r['img_id']): r for r in rows}
    flux_ids = {int(r['img_id']) for r in rows if r['dataset_group'] == 'flux'}
    output = OUT / 'latents'
    output.mkdir(exist_ok=True)
    assert not list(output.glob('shard_*.npz')), 'Refusing to overwrite a partial cache'
    index, seen, shards = 0, set(), []

    def write(latents, ids):
        nonlocal index
        assert len(latents) == len(ids) and latents.shape[1:] == (4, 32, 32)
        assert np.isfinite(latents).all() and not seen.intersection(ids)
        seen.update(ids)
        path = output / f'shard_{index:05d}.npz'
        np.savez(path, latents=latents.astype(np.float16), img_ids=np.asarray(ids, dtype=np.int64),
                 names=np.asarray([wanted[int(i)]['image_path'].rsplit('/', 1)[-1] for i in ids]))
        shards.append(dict(path=str(path), rows=len(ids), sha256=sha(path)))
        index += 1
        print(f'cache {path.name}: {len(ids)} rows; total={len(seen)}', flush=True)

    for path in sorted(OLD_LATENTS.glob('shard_*.npz')):
        with np.load(path, allow_pickle=False) as shard:
            ids = shard['img_ids']
            take = np.asarray([i for i, ident in enumerate(ids) if int(ident) in flux_ids])
            if len(take):
                write(shard['latents'][take], [int(x) for x in ids[take]])
    assert seen == flux_ids, 'Flux latent reuse incomplete'
    pending = [r for r in rows if int(r['img_id']) not in flux_ids]
    print(f'Reused {len(flux_ids)} flux latents; encoding {len(pending)} cleaned rows', flush=True)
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
                print(f'encoded {min(begin + 192, len(pending))}/{len(pending)} '
                      f'elapsed={time.monotonic() - begun:.1f}s', flush=True)
    assert seen == set(wanted)
    (OUT / 'cache_complete.json').write_text(json.dumps(dict(
        rows=len(seen), reused=len(flux_ids), encoded=len(pending),
        train_csv_sha256=sha(OUT / 'train.csv'), scaling_factor=SF, shift_factor=SHIFT,
        shards=shards, seconds=time.monotonic() - begun), ensure_ascii=False, indent=2),
        encoding='utf-8')
    print('CACHE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
