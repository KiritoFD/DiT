"""Strict loader for the C2 batch contract.

The input is a ``torch.save`` payload prepared by the Sprint 1 memmap job.
It must contain tensors ``geom``, ``std_geom``, ``image``, ``writer_id``,
``script_id``, and ``attrs`` plus a two dimensional ``slot_mask`` tensor.
This loader never invents rows or replaces missing values.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


REQUIRED = ("geom", "std_geom", "image", "writer_id", "script_id",
            "character_id", "source_group_id", "attrs", "slot_mask")


class C2Dataset(Dataset):
    def __init__(self, path: str | Path):
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise TypeError("C2 payload must be a dictionary of tensors")
        missing = [key for key in REQUIRED if key not in payload]
        if missing:
            raise KeyError(f"C2 payload missing fields: {missing}")
        self.geom = payload["geom"]
        self.std_geom = payload["std_geom"]
        self.image = payload["image"]
        self.writer_id = payload["writer_id"].long()
        self.script_id = payload["script_id"].long()
        self.character_id = payload["character_id"].long()
        self.source_group_id = payload["source_group_id"].long()
        self.attrs = payload["attrs"].float()
        self.slot_mask = payload["slot_mask"].bool()
        n = self.geom.shape[0]
        if self.geom.shape != (n, 5, 128, 128):
            raise ValueError(f"geom must be [N,5,128,128], got {tuple(self.geom.shape)}")
        if self.geom.dtype != torch.int8 or self.std_geom.dtype != torch.int8:
            raise TypeError("geom and std_geom must be int8 NCHW tensors from the memmap builder")
        if self.std_geom.shape != self.geom.shape:
            raise ValueError("std_geom must match geom shape")
        if self.image.shape != (n, 1, 256, 256):
            raise ValueError(f"image must be [N,1,256,256], got {tuple(self.image.shape)}")
        if self.writer_id.shape != (n,) or self.script_id.shape != (n,):
            raise ValueError("writer_id and script_id must be [N]")
        if self.character_id.shape != (n,) or self.source_group_id.shape != (n,):
            raise ValueError("character_id and source_group_id must be [N]")
        if self.attrs.shape != (n, 24):
            raise ValueError(f"attrs must be [N,24], got {tuple(self.attrs.shape)}")
        if self.slot_mask.ndim != 2 or not self.slot_mask.shape[0]:
            raise ValueError("slot_mask must be [num_scripts,num_slots]")
        if self.script_id.min() < 0 or self.script_id.max() >= self.slot_mask.shape[0]:
            raise ValueError("script_id outside slot_mask rows")
        if self.writer_id.min() < 0 or self.writer_id.max() >= self.slot_mask.shape[1]:
            raise ValueError("writer_id outside slot_mask columns")
        if not self.slot_mask[self.script_id, self.writer_id].all():
            raise ValueError("a target writer is not enabled in its script slot mask")

    def __len__(self) -> int:
        return self.geom.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "geom": self.geom[index],
            "std_geom": self.std_geom[index],
            "image": self.image[index],
            "writer_id": self.writer_id[index],
            "script_id": self.script_id[index],
            "character_id": self.character_id[index],
            "source_group_id": self.source_group_id[index],
            "attrs": self.attrs[index],
        }
