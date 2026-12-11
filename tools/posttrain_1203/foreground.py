"""One-time target-ink occupancy cache and per-sample spatial FM weights."""
import argparse
import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def _ids(rows):
    ids = np.asarray([int(row['img_id']) for row in rows], dtype=np.int64)
    if len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError('Foreground cache requires nonempty, unique image IDs')
    return ids


def _load_cache(path, ids):
    with np.load(path, allow_pickle=False) as data:
        cached_ids = data['img_ids']
        occupancy = data['occupancy']
    if cached_ids.dtype != np.int64 or not np.array_equal(cached_ids, ids):
        raise ValueError('Foreground cache image IDs/order differ from dataset rows')
    if occupancy.shape != (len(ids), 32, 32) or occupancy.dtype != np.uint8:
        raise ValueError(f'Invalid foreground occupancy: {occupancy.shape}, {occupancy.dtype}')
    return occupancy


def _occupancy(path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError(f'Foreground targets must be 256x256: {path}, {image.size}')
        gray = np.asarray(image.convert('L'), dtype=np.uint8)
    # PIL uses white=255: complement first, then average each nonoverlapping 8x8 cell.
    ink = 255-gray
    return np.rint(ink.reshape(32, 8, 32, 8).mean(axis=(1, 3))).astype(np.uint8)


def prepare_cache(csv_path, path, workers=8):
    """Create an uncompressed cache in CSV order, or validate and reuse it."""
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids = _ids(rows)
    path = Path(path)
    if path.exists():
        _load_cache(path, ids)
        return dict(cache=str(path), rows=len(ids), reused=True, size=path.stat().st_size)
    if workers < 1:
        raise ValueError('Foreground preparation workers must be positive')
    occupancy = np.empty((len(ids), 32, 32), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, image in enumerate(pool.map(_occupancy, (row['image_path'] for row in rows))):
            occupancy[index] = image
            if (index+1) % 10000 == 0:
                print(f'foreground occupancy: {index+1}/{len(ids)}', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with temporary.open('xb') as stream:
        np.savez(stream, img_ids=ids, occupancy=occupancy)
        stream.flush()
        os.fsync(stream.fileno())
    # Publishing a hard link is atomic and refuses to replace an existing cache.
    os.link(temporary, path)
    temporary.unlink()
    return dict(cache=str(path), rows=len(ids), reused=False, size=path.stat().st_size)


class ForegroundDataset(Dataset):
    def __init__(self, base, cache_path, strength):
        self.base = base
        self.samples = base.samples
        self.strength = float(strength)
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError('Foreground strength must be finite and nonnegative')
        occupancy = _load_cache(cache_path, _ids(self.samples))
        self.occupancy = torch.from_numpy(occupancy).share_memory_()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = dict(self.base[index])
        weights = self.occupancy[index].to(torch.float32).div_(255)
        weights.mul_(self.strength).add_(1)
        weights.div_(weights.mean())
        sample['fm_spatial_weights'] = weights.unsqueeze(0)
        return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    print(prepare_cache(args.csv, args.cache, args.workers), flush=True)


if __name__ == '__main__':
    main()
