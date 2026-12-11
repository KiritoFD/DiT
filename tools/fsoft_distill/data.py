"""Streaming reader for the version-2 geometry memmap cache."""
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from tools.geometry_memmap.fields import load_gray


class GeometryDataset(Dataset):
    """Read real grayscale inputs and dequantized fields from one cache."""
    def __init__(self, cache_dir: str, size: int, split: str = "train"):
        self.root = Path(cache_dir)
        self.metadata = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        if int(self.metadata["version"]) != 2:
            raise ValueError("Fsoft requires geometry_memmap metadata version 2")
        self.size = int(size)
        shape = tuple(int(x) for x in self.metadata["shape"])
        if len(shape) != 4 or shape[1:] != (5, self.size, self.size):
            raise ValueError(f"unexpected geometry shape {shape}")
        if self.metadata["dtype"] != "int8" or self.metadata["order"] != "NCHW":
            raise ValueError("geometry cache must be int8 NCHW")
        self.fields = np.memmap(self.root / self.metadata["mmap_path"], mode="r", dtype=np.int8, shape=shape)
        self.scale = np.asarray(self.metadata["scale"], dtype=np.float32).reshape(5, 1, 1)
        self.zero_point = np.asarray(self.metadata["zero_point"], dtype=np.float32).reshape(5, 1, 1)
        manifest = pq.read_table(self.root / self.metadata["manifest_path"]).to_pydict()
        required = {"row_id", "image_path", "split"}
        if not required.issubset(manifest):
            raise KeyError(f"manifest missing {sorted(required - set(manifest))}")
        self.row_ids = np.asarray(manifest["row_id"], dtype=np.int64)
        manifest_paths = np.asarray(manifest["image_path"], dtype=object)
        self.splits = np.asarray(manifest["split"], dtype=object)
        n = shape[0]
        if len(self.row_ids) != n or not np.array_equal(np.sort(self.row_ids), np.arange(n)):
            raise ValueError("manifest row_id must cover all mmap rows")
        self.image_paths = np.empty(n, dtype=object)
        self.image_paths[self.row_ids] = manifest_paths
        root = Path(self.metadata["source_root"])
        self.source_root = root if root.is_absolute() else (Path.cwd() / root).resolve()
        self.train_rows = self.row_ids[self.splits == split]
        if not len(self.train_rows):
            raise ValueError(f"manifest split={split!r} is empty")
        self.valid_path = self.root / self.metadata["valid_bitmap"]
        self.completed_path = self.root / self.metadata["completed_bitmap"]
        self.ready = np.zeros(0, dtype=np.int64)
        self.rows = np.zeros(0, dtype=np.int64)
        self.ready_mask = np.zeros(n, dtype=np.bool_)
        self.completed = False
        self.refresh()

    def refresh(self) -> int:
        valid = np.asarray(np.load(self.valid_path, allow_pickle=False), dtype=np.bool_)
        completed = np.asarray(np.load(self.completed_path, allow_pickle=False), dtype=np.bool_)
        n = self.fields.shape[0]
        if valid.shape != (n,) or completed.shape != (n,):
            raise ValueError(f"bitmap shapes must be {(n,)}, got {valid.shape}/{completed.shape}")
        self.ready_mask = valid & completed
        self.ready = self.train_rows[self.ready_mask[self.train_rows]]
        self.completed = bool(completed.all())
        return int(self.ready.size)

    def __len__(self) -> int:
        return int(self.rows.size)

    def set_rows(self, row_ids: np.ndarray) -> None:
        row_ids = np.asarray(row_ids, dtype=np.int64)
        if row_ids.ndim != 1 or not np.isin(row_ids, self.ready).all():
            raise ValueError("epoch rows must be a subset of currently ready train rows")
        self.rows = row_ids

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row_id = int(self.rows[index])
        path = Path(str(self.image_paths[row_id]))
        path = path if path.is_absolute() else self.source_root / path
        gray = load_gray(str(path), self.size)
        target = (self.fields[row_id].astype(np.float32) - self.zero_point) * self.scale
        return torch.from_numpy(gray[None].copy()), torch.from_numpy(target.copy())

