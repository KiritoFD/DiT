"""Identity and storage contracts shared by the P7 exporter and verifier."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SF = 0.17382337054525954
SHIFT = 1.227033472576295
IDENTITY_FIELDS = ("img_id", "calligrapher_id", "script_id", "character", "character_id")


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows, f"Empty manifest: {path}"
    ids = [int(row["img_id"]) for row in rows]
    assert len(set(ids)) == len(ids), f"Duplicate img_id in {path}"
    return rows


def load_cache(root):
    cache = {}
    for path in sorted(Path(root).glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            z, ids, names = shard["latents"], shard["img_ids"], shard["names"]
            assert z.shape == (len(ids), 4, 32, 32) and z.dtype == np.float16
            assert len(ids) == len(names) and np.isfinite(z).all()
            for latent, img_id, name in zip(z, ids, names):
                img_id = int(img_id)
                assert img_id not in cache, f"Duplicate cached img_id {img_id}"
                cache[img_id] = (latent.copy(), str(name))
    assert cache, f"No latent shards found in {root}"
    return cache


def read_rgb(row, root):
    path = Path(row["image_path"])
    if not path.is_absolute():
        path = Path(root) / path
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (256, 256):
            image = image.resize((256, 256), Image.Resampling.BICUBIC)
        return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1


def encode_rows(vae, rows, root, batch_size):
    import torch

    result = np.empty((len(rows), 4, 32, 32), dtype=np.float16)
    with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            images = list(pool.map(lambda row: read_rgb(row, root), batch))
            x = torch.from_numpy(np.stack(images)).to("cuda", dtype=torch.float16)
            x = x.contiguous(memory_format=torch.channels_last)
            z = ((vae.encode(x).latent_dist.mode().float() - SHIFT) * SF).half()
            assert z.shape == (len(batch), 4, 32, 32)
            assert torch.isfinite(z).all()
            result[start:start + len(batch)] = z.float().cpu().numpy()
    return result
