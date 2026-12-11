#!/usr/bin/env python3
"""Resumable multi-process builder for the Sprint 1 geometry cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .fields import ATTR_NAMES, CHANNEL_NAMES, build_fields, fields_to_attrs, load_gray

QUANT_SCALE = 1.0 / 127.0
VERSION = 2


def _first(row: dict[str, str], names: tuple[str, ...], label: str) -> str:
    for name in names:
        if name in row and row[name] != "":
            return row[name]
    raise KeyError(f"CSV row is missing {label}; tried {names}")


def _integer(row: dict[str, str], names: tuple[str, ...], label: str) -> int:
    return int(_first(row, names, label))


def _source_group(row: dict[str, str]) -> tuple[str, str, str]:
    explicit = row.get("source_group", "").strip()
    source = row.get("source", "").strip()
    works_raw = row.get("original_works", "").strip()
    if explicit:
        return explicit, source, works_raw
    if not source:
        raise KeyError("CSV requires source_group or source; writer_id is not a source fallback")
    if not works_raw:
        return source, source, ""
    works = json.loads(works_raw)
    canonical = json.dumps(works, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{source}|{canonical}", source, canonical


def _path(root: Path, value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def _read_rows(csv_path: Path, max_rows: int | None) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    return rows if max_rows is None else rows[:max_rows]


def _csv_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_parquet(path: Path, table: pa.Table) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary)
    os.replace(temporary, path)


def _open_raw(path: Path, dtype: np.dtype, shape: tuple[int, ...]) -> np.memmap:
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if path.exists() and path.stat().st_size != expected:
        raise ValueError(f"existing mmap has wrong size: {path} ({path.stat().st_size} != {expected})")
    return np.memmap(path, mode="r+" if path.exists() else "w+", dtype=dtype, shape=shape)


def _worker(task: tuple[int, str, str, str, bool, bool, int]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, bool, str, bool, float]:
    row_id, image_path, std_path, root_text, invert, std_invert, size = task
    root = Path(root_text)
    image = load_gray(str(_path(root, image_path)), size, invert)
    std_image = load_gray(str(_path(root, std_path)), size, std_invert)
    fields, reason, dark_fraction = build_fields(image)
    std_fields, std_reason, std_dark_fraction = build_fields(std_image)
    attrs = fields_to_attrs(fields) if not reason else np.full(len(ATTR_NAMES), np.nan, dtype=np.float32)
    std_attrs = fields_to_attrs(std_fields) if not std_reason else np.full(len(ATTR_NAMES), np.nan, dtype=np.float32)
    quality_flag = bool(dark_fraction >= 0.55 or std_dark_fraction >= 0.55)
    if not reason and not std_reason and np.isfinite(attrs[3]) and np.isfinite(std_attrs[3]):
        quality_flag |= bool(attrs[3] / std_attrs[3] < 0.25 or attrs[3] / std_attrs[3] > 4.0)
    valid = not reason and not std_reason
    reject_reason = ";".join(x for x in (reason, f"std:{std_reason}" if std_reason else "") if x)
    if valid:
        quant = lambda value: np.clip(np.rint(value / QUANT_SCALE), -127, 127).astype(np.int8)
        return row_id, quant(fields), quant(std_fields), attrs, True, reject_reason, quality_flag, dark_fraction
    return row_id, np.zeros((5, size, size), np.int8), np.zeros((5, size, size), np.int8), attrs, False, reject_reason, quality_flag, dark_fraction


def _manifest_records(rows: list[dict[str, str]], image_column: str, std_image_column: str,
                      root: Path) -> list[dict[str, object]]:
    groups = [_source_group(row)[0] for row in rows]
    unique = sorted(set(groups))
    ordered_groups = sorted(unique, key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest())
    train_count = min(len(unique) - 1, max(1, int(len(unique) * 0.9))) if len(unique) > 1 else len(unique)
    split_by_group = {group: ("train" if index < train_count else "val")
                      for index, group in enumerate(ordered_groups)}
    group_ids = {group: index for index, group in enumerate(unique)}
    writer_ids = sorted({_integer(row, ("writer_id", "calligrapher_id"), "writer_id/calligrapher_id") for row in rows})
    script_ids = sorted({_integer(row, ("script_id",), "script_id") for row in rows})
    writer_slots = {value: index for index, value in enumerate(writer_ids)}
    script_slots = {value: index for index, value in enumerate(script_ids)}
    records = []
    for row_id, row in enumerate(rows):
        group, source, works = _source_group(row)
        records.append({
            "row_id": row_id,
            "image_path": row[image_column],
            "std_image_path": row[std_image_column],
            "std_cache_row": row_id,
            "writer_id": _integer(row, ("writer_id", "calligrapher_id"), "writer_id/calligrapher_id"),
            "writer_slot": writer_slots[_integer(row, ("writer_id", "calligrapher_id"), "writer_id/calligrapher_id")],
            "script_id": _integer(row, ("script_id",), "script_id"),
            "script_slot": script_slots[_integer(row, ("script_id",), "script_id")],
            "character_id": _integer(row, ("character_id", "glyph_id"), "character_id/glyph_id"),
            "character": row.get("character", ""),
            "source": source,
            "original_works": works,
            "source_group": group,
            "source_group_id": group_ids[group],
            "split": split_by_group[group],
            "invert_polarity": row.get("invert_polarity", "0").strip().lower() in ("1", "true", "yes"),
            "std_invert_polarity": row.get("std_invert_polarity", "0").strip().lower() in ("1", "true", "yes"),
        })
    return records


def _attrs_table(attrs: np.ndarray, valid: np.ndarray, completed: np.ndarray,
                 reasons: list[str], quality: list[bool], dark_fraction: list[float]) -> pa.Table:
    columns: dict[str, object] = {
        "row_id": np.arange(len(valid), dtype=np.int64),
        "geometry_ok": valid.copy(),
        "completed": completed.copy(),
        "reject_reason": reasons,
        "std_shape_ratio_suspicious": quality,
        "dark_fraction": dark_fraction,
    }
    for index, name in enumerate(ATTR_NAMES):
        columns[name] = attrs[:, index].copy()
    return pa.table(columns)


def _status(path: Path, total: int, completed: np.ndarray, valid: np.ndarray, pid: int, complete: bool) -> None:
    _atomic_json(path, {
        "rows_total": total, "rows_completed": int(completed.sum()), "rows_ready": int(valid.sum()),
        "rows_valid": int(valid.sum()), "rows_rejected": int(completed.sum() - valid.sum()),
        "pid": pid, "updated_at": datetime.now(timezone.utc).isoformat(), "complete": complete,
    })


def build_cache(csv_path: Path, root: Path, out_dir: Path, image_column: str = "image_path",
                std_image_column: str = "std_image_path", size: int = 128, max_rows: int | None = None,
                workers: int = 1, batch_size: int = 256, stop_after: int | None = None) -> dict[str, object]:
    if workers < 1 or batch_size < 1:
        raise ValueError("workers and batch_size must be positive")
    csv_path, root = csv_path.resolve(), root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.json"
    rows = _read_rows(csv_path, max_rows)
    if image_column not in rows[0] or std_image_column not in rows[0]:
        raise KeyError(f"CSV requires {image_column!r} and {std_image_column!r}")
    source_hash = _csv_sha256(csv_path)
    paths = {
        "mmap_path": out_dir / f"geom_{size}x5.mmap", "std_mmap_path": out_dir / f"std_geom_{size}x5.mmap",
        "attrs_path": out_dir / "attrs.f32.npy", "attrs_parquet": out_dir / "attrs.parquet",
        "valid_bitmap": out_dir / "valid_bitmap.npy", "completed_bitmap": out_dir / "completed_bitmap.npy",
        "manifest_path": out_dir / "manifest.parquet", "status_path": out_dir / "status.json",
    }
    shape = (len(rows), 5, size, size)
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["version"] != VERSION or tuple(metadata["shape"]) != shape:
            raise ValueError("existing geometry cache metadata is incompatible")
        if metadata["source_csv_sha256"] != source_hash:
            raise ValueError("CSV changed since this cache was created")
        records = pq.read_table(paths["manifest_path"]).to_pylist()
        if len(records) != len(rows):
            raise ValueError("manifest row count changed")
    else:
        records = _manifest_records(rows, image_column, std_image_column, root)
        pq.write_table(pa.Table.from_pylist(records), paths["manifest_path"])
        os.chmod(paths["manifest_path"], stat.S_IREAD)
        fields_mm = _open_raw(paths["mmap_path"], np.int8, shape)
        std_mm = _open_raw(paths["std_mmap_path"], np.int8, shape)
        attrs_mm = np.lib.format.open_memmap(paths["attrs_path"], mode="w+", dtype=np.float32,
                                             shape=(len(rows), len(ATTR_NAMES)))
        attrs_mm[:] = np.nan
        attrs_mm.flush()
        fields_mm.flush(); std_mm.flush()
        initial = np.zeros(len(rows), np.bool_)
        _atomic_npy(paths["completed_bitmap"], initial)
        _atomic_npy(paths["valid_bitmap"], initial)
        _atomic_parquet(paths["attrs_parquet"], _attrs_table(attrs_mm, initial, initial,
                                                              [""] * len(rows), [False] * len(rows),
                                                              [float("nan")] * len(rows)))
        del fields_mm, std_mm, attrs_mm
        metadata = {
            "version": VERSION, "mmap_path": paths["mmap_path"].name, "std_mmap_path": paths["std_mmap_path"].name,
            "shape": list(shape), "dtype": "int8", "scale": [QUANT_SCALE] * 5, "zero_point": [0] * 5,
            "valid_bitmap": paths["valid_bitmap"].name, "completed_bitmap": paths["completed_bitmap"].name,
            "attrs_path": paths["attrs_path"].name, "attrs_shape": [len(rows), len(ATTR_NAMES)],
            "attrs_parquet": paths["attrs_parquet"].name, "manifest_path": paths["manifest_path"].name,
            "status_path": paths["status_path"].name, "channels": list(CHANNEL_NAMES), "attrs": list(ATTR_NAMES),
            "order": "NCHW", "quantization": "x=(q-zero_point)*scale", "source_root": str(root),
        "source_csv": str(csv_path), "source_csv_sha256": source_hash, "manifest_read_only": True, "complete": False,
            "polarity": "explicit invert_polarity flags; source images are otherwise preserved",
            "direction_convention": "x right, y down; theta counterclockwise from +x; V sign uses image y-down",
            "attrs_units": {"stroke_width": "128px at 128px cache resolution", "skeleton_counts": "128px pixel counts"},
        }
        _atomic_json(metadata_path, metadata)

    fields_mm, std_mm = _open_raw(paths["mmap_path"], np.int8, shape), _open_raw(paths["std_mmap_path"], np.int8, shape)
    attrs_mm = np.lib.format.open_memmap(paths["attrs_path"], mode="r+" if paths["attrs_path"].exists() else "w+",
                                         dtype=np.float32, shape=(len(rows), len(ATTR_NAMES)))
    if paths["completed_bitmap"].exists():
        completed, valid = (np.load(paths[key], allow_pickle=False) for key in ("completed_bitmap", "valid_bitmap"))
    else:
        completed, valid = np.zeros(len(rows), np.bool_), np.zeros(len(rows), np.bool_)
        _atomic_npy(paths["completed_bitmap"], completed); _atomic_npy(paths["valid_bitmap"], valid)
    if completed.shape != (len(rows),) or valid.shape != (len(rows),):
        raise ValueError("bitmap shape mismatch")
    reasons, quality, dark_fractions = [""] * len(rows), [False] * len(rows), [float("nan")] * len(rows)
    if paths["attrs_parquet"].exists():
        prior = pq.read_table(paths["attrs_parquet"], columns=["reject_reason", "std_shape_ratio_suspicious", "dark_fraction"]).to_pylist()
        reasons, quality = [str(row["reject_reason"] or "") for row in prior], [bool(row["std_shape_ratio_suspicious"]) for row in prior]
        dark_fractions = [float(row["dark_fraction"]) for row in prior]
    _status(paths["status_path"], len(rows), completed, valid, os.getpid(), bool(completed.all()))
    tasks = [(record["row_id"], record["image_path"], record["std_image_path"], str(root),
              record["invert_polarity"], record["std_invert_polarity"], size)
             for record in records if not completed[int(record["row_id"])] ]
    processed = 0

    def flush_state() -> None:
        fields_mm.flush(); std_mm.flush(); attrs_mm.flush()
        _atomic_npy(paths["valid_bitmap"], valid); _atomic_npy(paths["completed_bitmap"], completed)
        _atomic_parquet(paths["attrs_parquet"], _attrs_table(attrs_mm, valid, completed, reasons, quality, dark_fractions))
        _status(paths["status_path"], len(rows), completed, valid, os.getpid(), bool(completed.all()))

    pool = mp.Pool(processes=workers) if workers > 1 else None
    iterator = map(_worker, tasks) if pool is None else pool.imap_unordered(_worker, tasks, chunksize=1)
    try:
        for row_id, field, std_field, attr, row_valid, reason, suspicious, dark_fraction in iterator:
            fields_mm[row_id], std_mm[row_id], attrs_mm[row_id] = field, std_field, attr
            valid[row_id], completed[row_id] = row_valid, True
            reasons[row_id], quality[row_id] = reason, suspicious
            dark_fractions[row_id] = dark_fraction
            processed += 1
            if processed % batch_size == 0 or (stop_after is not None and processed >= stop_after):
                flush_state()
            if stop_after is not None and processed >= stop_after:
                break
    finally:
        if pool is not None:
            pool.terminate() if stop_after is not None and processed < len(tasks) else pool.close()
            pool.join()
    if processed % batch_size and (stop_after is None or processed < stop_after):
        flush_state()
    if completed.all():
        metadata["complete"] = True
        _atomic_json(metadata_path, metadata)
        _status(paths["status_path"], len(rows), completed, valid, os.getpid(), True)
    del fields_mm, std_mm, attrs_mm
    return metadata


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_parquet(path: Path, table: pa.Table) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary); os.replace(temporary, path)


def _open_raw(path: Path, dtype: np.dtype, shape: tuple[int, ...]) -> np.memmap:
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if path.exists() and path.stat().st_size != expected:
        raise ValueError(f"existing mmap has wrong size: {path} ({path.stat().st_size} != {expected})")
    return np.memmap(path, mode="r+" if path.exists() else "w+", dtype=dtype, shape=shape)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True); parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True); parser.add_argument("--image-column", default="image_path")
    parser.add_argument("--std-image-column", default="std_image_path"); parser.add_argument("--size", type=int, default=128, choices=(128,))
    parser.add_argument("--max-rows", type=int); parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256); parser.add_argument("--stop-after", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = build_cache(args.csv, args.root, args.out, args.image_column, args.std_image_column,
                           args.size, args.max_rows, args.workers, args.batch_size, args.stop_after)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
