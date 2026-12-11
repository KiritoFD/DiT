"""Direct Parquet, image and int8-memmap loader for C2 training."""
from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler


class C2Dataset(Dataset):
    def __init__(self, metadata_path: str | Path, split: str):
        metadata_file = Path(metadata_path).resolve()
        meta = json.loads(metadata_file.read_text(encoding="utf-8"))
        if meta["dtype"] != "int8" or meta["order"] != "NCHW":
            raise ValueError("C2 requires int8 NCHW geometry memmaps")
        self.shape = tuple(meta["shape"])
        if self.shape[1:] != (5, 128, 128):
            raise ValueError(f"unsupported geometry shape {self.shape}")
        self.scale = np.asarray(meta["scale"], dtype=np.float32).reshape(5, 1, 1)
        self.zero_point = np.asarray(meta["zero_point"], dtype=np.float32).reshape(5, 1, 1)
        if self.scale.shape != (5, 1, 1) or self.zero_point.shape != (5, 1, 1):
            raise ValueError("metadata scale/zero_point must have five channel values")
        root = metadata_file.parent
        self.geom_path = (root / meta["mmap_path"]).resolve()
        self.std_path = (root / meta["std_mmap_path"]).resolve()
        self.bitmap_path = (root / meta["valid_bitmap"]).resolve()
        self.completed_path = (root / meta["completed_bitmap"]).resolve()
        self.attrs_path = (root / meta["attrs_path"]).resolve()
        self.manifest_path = (root / meta["manifest_path"]).resolve()
        for path in (self.geom_path, self.std_path):
            if path.stat().st_size != int(np.prod(self.shape)):
                raise ValueError(f"geometry memmap size mismatch: {path}")
        self.source_root = Path(meta["source_root"]).resolve()
        self.split = split
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        table = pq.read_table(self.manifest_path)
        required = {"row_id", "image_path", "std_image_path", "writer_slot", "script_slot",
                    "writer_id", "script_id",
                    "character_id", "source_group", "source_group_id", "split"}
        missing = required - set(table.column_names)
        if missing:
            raise KeyError(f"manifest missing columns: {sorted(missing)}")
        rows = table.to_pylist()
        self.valid = np.load(self.bitmap_path, mmap_mode="r")
        self.completed = np.load(self.completed_path, mmap_mode="r")
        if self.valid.shape != (self.shape[0],) or self.completed.shape != (self.shape[0],):
            raise ValueError("valid/completed bitmap must have one entry per row_id")
        self.rows = [r for r in rows if r["split"] == split and
                     self.valid[int(r["row_id"])] and self.completed[int(r["row_id"])]]
        if not self.rows:
            raise ValueError(f"manifest has no {split} rows")
        row_ids = [int(row["row_id"]) for row in self.rows]
        if len(set(row_ids)) != len(row_ids) or min(row_ids) < 0 or max(row_ids) >= self.shape[0]:
            raise ValueError(f"invalid row_id values in {split} manifest")
        groups: dict[str, set[str]] = {"train": set(), "val": set()}
        for row in rows:
            groups[row["split"]].add(str(row["source_group"]))
        if groups["train"] & groups["val"]:
            raise ValueError("source_group leakage between train and val")
        if self.split == "train" and len({int(r["writer_id"]) for r in self.rows}) < 2:
            raise ValueError("C2 train split must contain at least two writers")
        if len({int(r["writer_slot"]) for r in rows}) < 2:
            raise ValueError("manifest must provide at least two contiguous writer_slot classes")
        if sorted({int(r["writer_slot"]) for r in rows}) != list(range(max(int(r["writer_slot"]) for r in rows) + 1)):
            raise ValueError("writer_slot values must be contiguous from zero")
        if sorted({int(r["script_slot"]) for r in rows}) != list(range(max(int(r["script_slot"]) for r in rows) + 1)):
            raise ValueError("script_slot values must be contiguous from zero")
        self._geom = None
        self._std = None
        self._attrs = np.load(self.attrs_path, mmap_mode="r")
        if self._attrs.shape != (self.shape[0], 24):
            raise ValueError(f"attrs must have shape [N,24], got {self._attrs.shape}")
        self._valid = self.valid
        self._completed = self.completed

    def __len__(self) -> int:
        return len(self.rows)

    def _open(self) -> None:
        if self._geom is None:
            self._geom = np.memmap(self.geom_path, dtype=np.int8, mode="r", shape=self.shape)
            self._std = np.memmap(self.std_path, dtype=np.int8, mode="r", shape=self.shape)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        row = self.rows[index]
        self._open()
        row_id = int(row["row_id"])
        if not bool(self._valid[row_id]) or not bool(self._completed[row_id]):
            raise ValueError(f"C2 row {row_id} is not valid and complete")
        from tools.geometry_memmap.fields import load_gray

        image_path = self.source_root / str(row["image_path"])
        if "invert_polarity" not in row:
            raise KeyError("manifest missing invert_polarity provenance")
        pixels = load_gray(str(image_path), 256, bool(row["invert_polarity"]))
        image_tensor = torch.from_numpy(pixels.copy()).unsqueeze(0)
        target = (self._geom[row_id].astype(np.float32) - self.zero_point) * self.scale
        standard = (self._std[row_id].astype(np.float32) - self.zero_point) * self.scale
        attrs = np.asarray(self._attrs[row_id], dtype=np.float32).copy()
        if not np.isfinite(attrs).all():
            raise ValueError(f"C2 row {row_id} attributes contain non-finite values")
        return {
            "geom": torch.from_numpy(target.copy()),
            "std_geom": torch.from_numpy(standard.copy()),
            "image": image_tensor,
            "writer_id": int(row["writer_slot"]),
            "script_id": int(row["script_slot"]),
            "character_id": int(row["character_id"]),
            "source_group_id": int(row["source_group_id"]),
            "attrs": torch.from_numpy(attrs),
        }

    def close(self) -> None:
        for mmap in (self._geom, self._std):
            if mmap is not None:
                mmap._mmap.close()
        self._geom = self._std = self._valid = self._completed = None


class SameGlyphPairBatchSampler(Sampler[list[int]]):
    """Ensure same-script, same-character cross-writer pairs reach the rank loss."""

    def __init__(self, dataset: C2Dataset, batch_size: int, seed: int):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        groups: dict[tuple[int, int], dict[int, dict[str, list[int]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list)))
        writers: dict[int, list[int]] = defaultdict(list)
        for index, row in enumerate(dataset.rows):
            key = (int(row["script_id"]), int(row["character_id"]))
            writer = int(row["writer_slot"])
            groups[key][writer][str(row["source_group"])].append(index)
            writers[writer].append(index)
        self.groups = [(key, by_writer) for key, by_writer in groups.items() if len(by_writer) > 1]
        if not self.groups:
            raise ValueError("train split has no same-script/same-character writer pairs")
        self.writers = writers
        self.steps = max(1, len(dataset) // batch_size)

    def __len__(self) -> int:
        return self.steps

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        writer_ids = np.asarray(sorted(self.writers))
        for _ in range(self.steps):
            batch: list[int] = []
            while len(batch) + 2 <= self.batch_size:
                _, by_writer = self.groups[int(rng.integers(len(self.groups)))]
                rivals = rng.choice(np.asarray(sorted(by_writer)), size=2, replace=False)
                for writer in rivals:
                    source_groups = sorted(by_writer[int(writer)])
                    source = source_groups[int(rng.integers(len(source_groups)))]
                    batch.append(int(rng.choice(by_writer[int(writer)][source])))
                if len(batch) >= self.batch_size - 16:
                    break
            while len(batch) < self.batch_size:
                writer = int(rng.choice(writer_ids))
                batch.append(int(rng.choice(self.writers[writer])))
            yield batch


def load_slot_mask(train: C2Dataset) -> torch.Tensor:
    """Create the strict per-script observed-writer CE mask from train rows."""
    slots = max(int(row["writer_slot"]) for row in train.rows) + 1
    scripts = max(int(row["script_slot"]) for row in train.rows) + 1
    mask = torch.zeros(scripts, slots, dtype=torch.bool)
    for row in train.rows:
        mask[int(row["script_slot"]), int(row["writer_slot"])] = True
    if not torch.all(mask.sum(1) >= 2):
        raise ValueError("each trained script must have at least two writer slots")
    return mask
