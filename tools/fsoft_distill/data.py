"""Memory-mapped Fsoft target dataset."""
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset


class GeometryDataset(Dataset):
    def __init__(self, cache_dir: str, max_rows: int = 0):
        root = Path(cache_dir)
        self.targets = np.load(root / "targets.npy", mmap_mode="r")
        self.valid = np.load(root / "valid_bitmap.npy", mmap_mode="r")
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if self.targets.ndim != 4 or self.targets.shape[1] != 5:
            raise ValueError(f"targets must be [N,5,H,W], got {self.targets.shape}")
        if len(self.valid) != len(self.targets) or not np.asarray(self.valid, dtype=bool).all():
            raise ValueError("target cache contains invalid rows")
        self.length = min(len(self.targets), max_rows) if max_rows else len(self.targets)
        if self.length < 1:
            raise ValueError("target cache is empty")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = np.asarray(self.targets[index], dtype=np.float32)
        image = torch.from_numpy(row[:1].copy())
        target = torch.from_numpy(row.copy())
        return image, target

