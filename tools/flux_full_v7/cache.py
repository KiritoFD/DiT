"""Cache latents for the flux-full set: encode all 124,486 cleaned rows."""
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

ROOT = Path('/root/Workspace/DiT')
OUT = ROOT / 'assets/flux-full'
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

    print(f'encoding all {len(rows)} cleaned rows', flush=True)
    vae = AutoencoderKL.from_pretrained(ROOT / 'pretrained_models/sd-vae-ft-ema',
                                        torch_dtype=torch.float16).cuda().eval()
    chunks, ids = [], []
    with ThreadPoolExecutor(max_workers=16) as pool, torch.inference_mode():
        for begin in range(0, len(rows), 192):
            batch = rows[begin:begin + 192]
            images = list(pool.map(load_image, batch))
            tensor = torch.from_numpy(np.stack(images)).to('cuda', dtype=torch.float16)
            z = ((vae.encode(tensor).latent_dist.mode().float() - SHIFT) * SF).half().cpu().numpy()
            chunks.append(z)
            ids.extend(int(r['img_id']) for r in batch)
            if len(ids) >= 10240 or begin + 192 >= len(rows):
                write(np.concatenate(chunks), ids)
                chunks, ids = [], []
            if begin % 1920 == 0:
                print(f'encoded {min(begin + 192, len(rows))}/{len(rows)} '
                      f'elapsed={time.monotonic() - begun:.1f}s', flush=True)
    assert seen == set(wanted)
    (OUT / 'cache_complete.json').write_text(json.dumps(dict(
        rows=len(seen), encoded=len(rows),
        train_csv_sha256=sha(OUT / 'train.csv'), scaling_factor=SF, shift_factor=SHIFT,
        shards=shards, seconds=time.monotonic() - begun), ensure_ascii=False, indent=2),
        encoding='utf-8')
    print('CACHE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
