#!/usr/bin/env python3
"""Generate two deterministic glyphs and validate a complete cache build."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .build_memmap import build_cache


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="geometry_memmap_smoke_") as temporary:
        root = Path(temporary)
        for name, offset in (("a.png", 0), ("b.png", 8)):
            image = Image.new("L", (160, 160), 255)
            draw = ImageDraw.Draw(image)
            draw.rectangle((40 + offset, 25, 120, 135), fill=0, width=8)
            draw.line((45, 110, 115, 45), fill=0, width=8)
            image.save(root / name)
        rows_path = root / "rows.csv"
        with rows_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=(
                "image_path", "std_image_path", "calligrapher_id", "script_id", "glyph_id", "character", "source", "source_group",
            ))
            writer.writeheader()
            writer.writerow({"image_path": "a.png", "std_image_path": "b.png", "calligrapher_id": 3,
                             "script_id": 0, "glyph_id": 17, "character": "甲", "source": "smoke", "source_group": "smoke-a"})
            writer.writerow({"image_path": "b.png", "std_image_path": "a.png", "calligrapher_id": 4,
                             "script_id": 0, "glyph_id": 17, "character": "甲", "source": "smoke", "source_group": "smoke-b"})
            stream.flush()
        rows = list(csv.DictReader(rows_path.open(encoding="utf-8")))
        for row in rows:
            row["image_path"] = str(root / row["image_path"])
            row["std_image_path"] = str(root / row["std_image_path"])
        with rows_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        out = root / "cache"
        metadata = build_cache(rows_path, root, out, workers=2, batch_size=1, stop_after=1)
        assert not metadata["complete"]
        first_completed = np.load(out / metadata["completed_bitmap"])
        assert int(first_completed.sum()) == 1
        assert len(__import__("pyarrow.parquet", fromlist=["read_table"]).read_table(out / metadata["manifest_path"])) == 2
        metadata = build_cache(rows_path, root, out, workers=2, batch_size=1)
        geom = np.memmap(out / metadata["mmap_path"], dtype=np.int8, mode="r", shape=tuple(metadata["shape"]))
        std_geom = np.memmap(out / metadata["std_mmap_path"], dtype=np.int8, mode="r", shape=tuple(metadata["shape"]))
        attrs = np.load(out / metadata["attrs_path"], mmap_mode="r")
        valid = np.load(out / metadata["valid_bitmap"])
        completed = np.load(out / metadata["completed_bitmap"])
        assert geom.shape == (2, 5, 128, 128)
        assert std_geom.shape == (2, 5, 128, 128)
        assert attrs.shape == (2, 24)
        assert valid.shape == (2,) and bool(valid.all())
        assert bool(completed.all()) and metadata["complete"]
        assert int(np.abs(geom[0]).sum()) > 0
        shape = list(geom.shape)
        valid_count = int(valid.sum())
        split_rows = __import__("pyarrow.parquet", fromlist=["read_table"]).read_table(out / metadata["manifest_path"]).to_pylist()
        assert {row["split"] for row in split_rows} == {"train", "val"}
        del geom, std_geom, attrs
        print(json.dumps({"status": "SMOKE PASS", "shape": shape, "valid": valid_count}))


if __name__ == "__main__":
    main()
