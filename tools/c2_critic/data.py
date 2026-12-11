"""Direct Parquet, image and int8-memmap loader for C2 training."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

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
        if sorted({int(row["writer_slot"]) for row in rows}) != list(
                range(max(int(row["writer_slot"]) for row in rows) + 1)):
            raise ValueError("manifest writer_slot values must be contiguous from zero")
        if sorted({int(row["script_slot"]) for row in rows}) != list(
                range(max(int(row["script_slot"]) for row in rows) + 1)):
            raise ValueError("manifest script_slot values must be contiguous from zero")
        self.valid = np.load(self.bitmap_path, mmap_mode="r")
        self.completed = np.load(self.completed_path, mmap_mode="r")
        if self.valid.shape != (self.shape[0],) or self.completed.shape != (self.shape[0],):
            raise ValueError("valid/completed bitmap must have one entry per row_id")
        self.all_rows = [r for r in rows if r["split"] == split]
        self.rows = [r.copy() for r in self.all_rows if
                     self.valid[int(r["row_id"])] and self.completed[int(r["row_id"])]]
        if not self.rows:
            raise ValueError(f"manifest has no {split} rows")
        row_ids = [int(row["row_id"]) for row in self.all_rows]
        if len(set(row_ids)) != len(row_ids) or min(row_ids) < 0 or max(row_ids) >= self.shape[0]:
            raise ValueError(f"invalid row_id values in {split} manifest")
        groups: dict[str, set[str]] = {"train": set(), "val": set()}
        for row in rows:
            groups[row["split"]].add(str(row["source_group"]))
        if groups["train"] & groups["val"]:
            raise ValueError("source_group leakage between train and val")
        self._geom = None
        self._std = None
        self._attrs = np.load(self.attrs_path, mmap_mode="r")
        if self._attrs.shape != (self.shape[0], 24):
            raise ValueError(f"attrs must have shape [N,24], got {self._attrs.shape}")
        self._valid = self.valid
        self._completed = self.completed

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def configure_trainable_slots(train: "C2Dataset", val: "C2Dataset") -> dict[str, object]:
        """Keep only scripts with >=2 train writers and remap active slots densely."""
        train_writers: dict[int, set[int]] = defaultdict(set)
        for row in train.rows:
            train_writers[int(row["script_slot"])].add(int(row["writer_slot"]))
        active_scripts = sorted(script for script, writers in train_writers.items()
                                if len(writers) >= 2)
        if not active_scripts:
            raise ValueError("no train script has at least two writer slots")
        active_set = set(active_scripts)
        active_writers = sorted({writer for script in active_scripts
                                 for writer in train_writers[script]})
        writer_map = {raw: index for index, raw in enumerate(active_writers)}
        script_map = {raw: index for index, raw in enumerate(active_scripts)}
        excluded: list[dict[str, object]] = []
        script_coverage = {}
        all_scripts = sorted({int(row["script_slot"]) for row in train.all_rows + val.all_rows})
        for script in all_scripts:
            script_coverage[str(script)] = {
                "raw_script_id": next(int(row["script_id"]) for row in train.all_rows + val.all_rows
                                       if int(row["script_slot"]) == script),
                "train_writer_slots": sorted(train_writers.get(script, set())),
                "train_rows": sum(int(row["script_slot"]) == script for row in train.all_rows),
                "val_rows": sum(int(row["script_slot"]) == script for row in val.all_rows),
                "active_for_c2": script in active_set,
            }

        for dataset in (train, val):
            kept = []
            valid_rows = {int(row["row_id"]): row for row in dataset.rows}
            for row in dataset.all_rows:
                raw_script, raw_writer = int(row["script_slot"]), int(row["writer_slot"])
                reason = ""
                if raw_script not in active_set:
                    reason = "script_has_fewer_than_two_train_writers"
                elif raw_writer not in writer_map:
                    reason = "writer_slot_unseen_in_train"
                elif dataset.split == "val" and raw_writer not in train_writers[raw_script]:
                    reason = "writer_script_slot_unseen_in_train"
                elif int(row["row_id"]) not in valid_rows:
                    reason = "geometry_invalid_or_incomplete"
                if reason:
                    excluded.append({"row_id": int(row["row_id"]), "split": dataset.split,
                                     "writer_id": int(row["writer_id"]),
                                     "script_id": int(row["script_id"]), "reason": reason})
                    continue
                active_row = valid_rows[int(row["row_id"])].copy()
                active_row["c2_writer_slot"] = writer_map[raw_writer]
                active_row["c2_script_slot"] = script_map[raw_script]
                kept.append(active_row)
            dataset.rows = kept

        if not train.rows or not val.rows:
            raise ValueError(f"C2 has an empty active split after slot filtering: train={len(train.rows)} val={len(val.rows)}")
        return {"active_raw_script_slots": active_scripts, "active_raw_writer_slots": active_writers,
                "script_slot_map": {str(key): value for key, value in script_map.items()},
                "writer_slot_map": {str(key): value for key, value in writer_map.items()},
                "script_coverage": script_coverage,
                "train_rows_before_filter": len(train.all_rows), "val_rows_before_filter": len(val.all_rows),
                "train_rows_after_filter": len(train.rows), "val_rows_after_filter": len(val.rows),
                "excluded_rows": excluded}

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
            "writer_id": int(row["c2_writer_slot"]),
            "script_id": int(row["c2_script_slot"]),
            "character_id": int(row["character_id"]),
            "source_group_id": int(row["source_group_id"]),
            "attrs": torch.from_numpy(attrs),
        }

    def close(self) -> None:
        for mmap in (self._geom, self._std):
            if mmap is not None:
                mmap._mmap.close()
        for array in (self._attrs, self.valid, self.completed):
            if isinstance(array, np.memmap):
                array._mmap.close()
        self._geom = self._std = self._valid = self._completed = None
        self._attrs = self.valid = self.completed = None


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
            key = (int(row["c2_script_slot"]), int(row["character_id"]))
            writer = int(row["c2_writer_slot"])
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
    slots = max(int(row["c2_writer_slot"]) for row in train.rows) + 1
    scripts = max(int(row["c2_script_slot"]) for row in train.rows) + 1
    mask = torch.zeros(scripts, slots, dtype=torch.bool)
    for row in train.rows:
        mask[int(row["c2_script_slot"]), int(row["c2_writer_slot"])] = True
    if not torch.all(mask.sum(1) >= 2):
        raise ValueError("each trained script must have at least two writer slots")
    return mask
