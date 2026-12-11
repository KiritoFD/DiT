"""Direct mmap reader and balanced same-glyph cross-writer batch sampler."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


INPUT_CHANNELS = {"M_img": (0,), "M_T": (1, 2, 3), "M_full": (0, 1, 2, 3, 4)}


class FieldDataset(Dataset):
    def __init__(self, metadata: str | Path, split: str, arm: str):
        meta_path = Path(metadata).resolve()
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta["version"] != 2 or self.meta["dtype"] != "int8" or self.meta["order"] != "NCHW":
            raise ValueError("single-trunk reader requires geometry metadata-v2 int8 NCHW")
        if split not in ("train", "val") or arm not in INPUT_CHANNELS:
            raise ValueError(f"unsupported split/arm: {split}/{arm}")
        self.arm = arm
        self.channels = INPUT_CHANNELS[arm]
        self.shape = tuple(self.meta["shape"])
        if self.shape[1:] != (5, 128, 128):
            raise ValueError(f"unsupported cache shape {self.shape}")
        root = meta_path.parent
        self.data_path = root / self.meta["mmap_path"]
        self.bitmap = np.load(root / self.meta["valid_bitmap"], mmap_mode="r")
        self.completed = np.load(root / self.meta["completed_bitmap"], mmap_mode="r")
        self.attrs = np.load(root / self.meta["attrs_path"], mmap_mode="r")
        if self.data_path.stat().st_size != int(np.prod(self.shape)):
            raise ValueError("geometry memmap byte size mismatch")
        if self.bitmap.shape != (self.shape[0],) or self.completed.shape != (self.shape[0],):
            raise ValueError("geometry bitmaps must have one entry per row")
        if self.attrs.shape != (self.shape[0], 24):
            raise ValueError("attribute mmap must have 24 columns")
        self.source_root = Path(self.meta["source_root"]).resolve()
        all_rows = pq.read_table(root / self.meta["manifest_path"]).to_pylist()
        train_writers_by_script = defaultdict(set)
        for row in all_rows:
            if row["split"] == "train":
                train_writers_by_script[int(row["script_slot"])].add(int(row["writer_slot"]))
        self.active_scripts = sorted(script for script, writers in train_writers_by_script.items()
                                     if len(writers) >= 2)
        if not self.active_scripts:
            raise ValueError("no multi-writer training scripts exist")
        self.active_writers = sorted({writer for script in self.active_scripts
                                      for writer in train_writers_by_script[script]})
        self.train_writers_by_script = train_writers_by_script
        self.excluded_scripts = sorted(set(train_writers_by_script) - set(self.active_scripts))
        active_scripts = set(self.active_scripts)
        active_writers = set(self.active_writers)
        self.rows = [row for row in all_rows if row["split"] == split
                     and int(row["script_slot"]) in active_scripts
                     and int(row["writer_slot"]) in active_writers
                     and (split == "train" or int(row["writer_slot"]) in train_writers_by_script[
                         int(row["script_slot"])])
                     and self.bitmap[int(row["row_id"])]
                     and self.completed[int(row["row_id"])]]
        if not self.rows:
            raise ValueError(f"no valid rows in {split} after script/writer filtering")
        self.writer_map = {raw: idx for idx, raw in enumerate(self.active_writers)}
        self.script_map = {raw: idx for idx, raw in enumerate(self.active_scripts)}
        self.attr_mean = np.stack([np.asarray(self.attrs[int(row["row_id"])], dtype=np.float32)
                                   for row in self.rows]).mean(0)
        self.attr_scale = np.stack([np.asarray(self.attrs[int(row["row_id"])], dtype=np.float32)
                                    for row in self.rows]).std(0).clip(1e-4)
        self.geometry = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        if self.geometry is None:
            self.geometry = np.memmap(self.data_path, dtype=np.int8, mode="r", shape=self.shape)
        row_id = int(row["row_id"])
        scale = np.asarray(self.meta["scale"], dtype=np.float32)[:, None, None]
        zero = np.asarray(self.meta["zero_point"], dtype=np.float32)[:, None, None]
        fields = (self.geometry[row_id].astype(np.float32) - zero) * scale
        selected = torch.from_numpy(fields[list(self.channels)].copy())
        image_path = Path(str(row["image_path"]))
        image_path = image_path if image_path.is_absolute() else self.source_root / image_path
        with Image.open(image_path) as source:
            gray = np.asarray(source.convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.uint8)
        if bool(row["invert_polarity"]):
            gray = 255 - gray
        return {"features": selected, "image": torch.from_numpy(gray.copy()).float().div_(255).unsqueeze(0),
                "attrs": torch.from_numpy(np.asarray(self.attrs[row_id], dtype=np.float32).copy()),
                "writer": self.writer_map[int(row["writer_slot"])],
                "script": self.script_map[int(row["script_slot"])],
                "character_id": int(row["character_id"]),
                "source_group_id": int(row["source_group_id"]),
                "row_id": row_id, "writer_raw": int(row["writer_id"]),
                "script_raw": int(row["script_id"])}

    def close(self) -> None:
        if self.geometry is not None:
            self.geometry._mmap.close()
            self.geometry = None


class SameGlyphSampler(Sampler[list[int]]):
    def __init__(self, dataset: FieldDataset, batch_size: int, seed: int):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        grouped = defaultdict(lambda: defaultdict(list))
        self.by_writer = defaultdict(list)
        for index, row in enumerate(dataset.rows):
            key = (int(row["script_slot"]), int(row["character_id"]))
            writer = dataset.writer_map[int(row["writer_slot"])]
            grouped[key][writer].append(index)
            self.by_writer[writer].append(index)
        self.groups = [writers for writers in grouped.values() if len(writers) > 1]
        if not self.groups:
            raise ValueError("no same-script/glyph cross-writer groups")
        self.steps = max(1, len(dataset) // batch_size)
        self.start_batch = 0

    def __len__(self) -> int:
        return self.steps

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        self.epoch = epoch
        self.start_batch = start_batch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        writer_ids = np.asarray(sorted(self.by_writer))
        for batch_index in range(self.steps):
            batch = []
            while len(batch) + 2 <= self.batch_size and len(batch) < self.batch_size - 16:
                group = self.groups[int(rng.integers(len(self.groups)))]
                writers = np.asarray(sorted(group))
                left, right = rng.choice(writers, size=2, replace=False)
                batch.extend((int(rng.choice(group[int(left)])), int(rng.choice(group[int(right)]))))
            while len(batch) < self.batch_size:
                writer = int(rng.choice(writer_ids))
                batch.append(int(rng.choice(self.by_writer[writer])))
            if batch_index >= self.start_batch:
                yield batch
