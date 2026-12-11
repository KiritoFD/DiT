from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class GeometryMemmap(Dataset):
    def __init__(self, metadata_path: str, mode: str):
        metadata_file = Path(metadata_path).resolve()
        meta = json.loads(metadata_file.read_text(encoding="utf-8"))
        self.shape = tuple(meta["shape"])
        self.scale = np.asarray(meta["scale"], dtype=np.float32)
        self.zero_point = np.asarray(meta["zero_point"], dtype=np.float32)
        self.data_path = (metadata_file.parent / meta["mmap_path"]).resolve()
        self.bitmap_path = (metadata_file.parent / meta["valid_bitmap"]).resolve()
        self.mode = mode
        assert meta["dtype"] == "int8"
        assert meta["order"] == "NCHW"
        assert self.shape[1:] == (5, 128, 128)
        assert self.scale.shape == (5,)
        assert self.zero_point.shape == (5,)
        assert mode in ("f0", "f1")
        assert self.data_path.stat().st_size == int(np.prod(self.shape))

        bitmap = np.load(self.bitmap_path, mmap_mode="r")
        assert bitmap.dtype == np.bool_
        assert bitmap.shape == (self.shape[0],)
        self.indices = np.flatnonzero(bitmap)
        self.channels = 1 if mode == "f0" else 5
        self._data = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> torch.Tensor:
        if self._data is None:
            self._data = np.memmap(self.data_path, dtype=np.int8, mode="r", shape=self.shape)
        row = self._data[self.indices[index], : self.channels]
        fields = (row.astype(np.float32) - self.zero_point[: self.channels, None, None])
        fields *= self.scale[: self.channels, None, None]
        return torch.from_numpy(fields)

    def close(self) -> None:
        if self._data is not None:
            self._data._mmap.close()
            self._data = None
