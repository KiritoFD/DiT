#!/usr/bin/env python3
"""Build the int8 Sprint 1 geometry cache from a CSV manifest.

The input CSV must contain ``image_path``, ``script_id`` and a writer and
character identifier (``writer_id`` or ``calligrapher_id``; ``character_id``
or ``glyph_id``).  It must also contain ``std_image_path`` unless a separate
standard image column is selected with ``--std-image-column``.  No synthetic
standard glyph or missing-image fallback is created.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .fields import ATTR_NAMES, CHANNEL_NAMES, build_fields, fields_to_attrs, load_gray

QUANT_SCALE = 1.0 / 127.0


def _first(row: dict[str, str], names: tuple[str, ...], label: str) -> str:
    for name in names:
        if name in row and row[name] != "":
            return row[name]
    raise KeyError(f"CSV row is missing {label}; tried {names}")


def _integer(row: dict[str, str], names: tuple[str, ...], label: str) -> int:
    return int(_first(row, names, label))


def _path(root: Path, value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def _rows(csv_path: Path, max_rows: int | None) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    if max_rows is not None:
        rows = rows[:max_rows]
    return rows


def _standard_path(row: dict[str, str], column: str) -> str:
    if column not in row or row[column] == "":
        raise KeyError(f"CSV row is missing the standard image column {column!r}")
    return row[column]


def build_cache(
    csv_path: Path,
    root: Path,
    out_dir: Path,
    image_column: str = "image_path",
    std_image_column: str = "std_image_path",
    size: int = 128,
    max_rows: int | None = None,
) -> dict[str, object]:
    rows = _rows(csv_path, max_rows)
    if image_column not in rows[0]:
        raise KeyError(f"CSV is missing image column {image_column!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    mmap_path = out_dir / f"geom_{size}x5.mmap"
    std_mmap_path = out_dir / f"std_geom_{size}x5.mmap"
    attrs_path = out_dir / "attrs.f32.npy"
    bitmap_path = out_dir / "valid_bitmap.npy"
    manifest_path = out_dir / "manifest.parquet"

    n = len(rows)
    fields_mm = np.memmap(mmap_path, mode="w+", dtype=np.int8, shape=(n, 5, size, size))
    std_fields_mm = np.memmap(std_mmap_path, mode="w+", dtype=np.int8, shape=(n, 5, size, size))
    attrs_mm = np.lib.format.open_memmap(attrs_path, mode="w+", dtype=np.float32,
                                         shape=(n, len(ATTR_NAMES)))
    valid = np.zeros(n, dtype=np.bool_)
    records: list[dict[str, object]] = []

    for row_id, row in enumerate(rows):
        image_rel = row[image_column]
        std_rel = _standard_path(row, std_image_column)
        image_file = _path(root, image_rel)
        std_file = _path(root, std_rel)
        image = load_gray(str(image_file), size)
        std_image = load_gray(str(std_file), size)
        field, reason, _ = build_fields(image)
        std_field, std_reason, _ = build_fields(std_image)
        geometry_ok = not reason and not std_reason
        if geometry_ok:
            fields_mm[row_id] = np.clip(np.rint(field / QUANT_SCALE), -127, 127).astype(np.int8)
            std_fields_mm[row_id] = np.clip(np.rint(std_field / QUANT_SCALE), -127, 127).astype(np.int8)
            attrs_mm[row_id] = fields_to_attrs(field)
            valid[row_id] = True
        else:
            fields_mm[row_id] = 0
            std_fields_mm[row_id] = 0
            attrs_mm[row_id] = np.nan
        records.append({
            "row_id": row_id,
            "image_path": image_rel,
            "std_image_path": std_rel,
            "writer_id": _integer(row, ("writer_id", "calligrapher_id"), "writer_id/calligrapher_id"),
            "script_id": _integer(row, ("script_id",), "script_id"),
            "character_id": _integer(row, ("character_id", "glyph_id"), "character_id/glyph_id"),
            "source_group_id": _integer(row, ("source_group_id", "work_id", "calligrapher_id"),
                                          "source_group_id/work_id/calligrapher_id"),
            "character": row["character"] if "character" in row else "",
            "geometry_ok": bool(geometry_ok),
            "reject_reason": ";".join(x for x in (reason, f"std:{std_reason}" if std_reason else "") if x),
            "attrs_row": row_id,
        })

    fields_mm.flush()
    std_fields_mm.flush()
    attrs_mm.flush()
    np.save(bitmap_path, valid)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, manifest_path)
    metadata = {
        "version": 1,
        "mmap_path": mmap_path.name,
        "std_mmap_path": std_mmap_path.name,
        "shape": [n, 5, size, size],
        "dtype": "int8",
        "scale": [QUANT_SCALE] * 5,
        "zero_point": [0] * 5,
        "valid_bitmap": bitmap_path.name,
        "attrs_path": attrs_path.name,
        "attrs_shape": [n, len(ATTR_NAMES)],
        "manifest_path": manifest_path.name,
        "channels": list(CHANNEL_NAMES),
        "attrs": list(ATTR_NAMES),
        "order": "NCHW",
        "quantization": "x=(q-zero_point)*scale",
        "source_csv": str(csv_path),
        "source_root": str(root),
    }
    metadata_path = out_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="input rows CSV")
    parser.add_argument("--root", type=Path, default=Path("."), help="base directory for relative image paths")
    parser.add_argument("--out", type=Path, required=True, help="output cache directory")
    parser.add_argument("--image-column", default="image_path")
    parser.add_argument("--std-image-column", default="std_image_path")
    parser.add_argument("--size", type=int, default=128, choices=(128,))
    parser.add_argument("--max-rows", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = build_cache(args.csv, args.root, args.out, args.image_column,
                           args.std_image_column, args.size, args.max_rows)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
