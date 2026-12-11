#!/usr/bin/env python3
"""Generate two deterministic glyphs and validate a complete cache build."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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
                "image_path", "std_image_path", "calligrapher_id", "script_id", "glyph_id", "character",
            ))
            writer.writeheader()
            writer.writerow({"image_path": "a.png", "std_image_path": "b.png", "calligrapher_id": 3,
                             "script_id": 0, "glyph_id": 17, "character": "甲"})
            writer.writerow({"image_path": "b.png", "std_image_path": "a.png", "calligrapher_id": 4,
                             "script_id": 0, "glyph_id": 17, "character": "甲"})
        out = root / "cache"
        metadata = build_cache(rows_path, root, out)
        geom = np.memmap(out / metadata["mmap_path"], dtype=np.int8, mode="r", shape=tuple(metadata["shape"]))
        std_geom = np.memmap(out / metadata["std_mmap_path"], dtype=np.int8, mode="r", shape=tuple(metadata["shape"]))
        attrs = np.load(out / metadata["attrs_path"], mmap_mode="r")
        valid = np.load(out / metadata["valid_bitmap"])
        assert geom.shape == (2, 5, 128, 128)
        assert std_geom.shape == (2, 5, 128, 128)
        assert attrs.shape == (2, 24)
        assert valid.shape == (2,) and bool(valid.all())
        assert int(np.abs(geom[0]).sum()) > 0
        shape = list(geom.shape)
        valid_count = int(valid.sum())
        del geom, std_geom, attrs
        print(json.dumps({"status": "SMOKE PASS", "shape": shape, "valid": valid_count}))


if __name__ == "__main__":
    main()
