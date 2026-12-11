"""Exercise builder -> streaming reader -> CUDA trainer -> atomic resume state."""
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from tools.fsoft_distill.config import Config
from tools.fsoft_distill.data import GeometryDataset
from tools.fsoft_distill.train import train
from tools.geometry_memmap.build_memmap import build_cache


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="fsoft_integration_") as temporary:
        root = Path(temporary)
        for name, shift in (("a.png", 0), ("b.png", 8)):
            image = Image.new("L", (160, 160), 255)
            draw = ImageDraw.Draw(image)
            draw.line((40 + shift, 30, 120, 130), fill=0, width=9)
            draw.line((120, 30, 40 + shift, 130), fill=0, width=9)
            image.save(root / name)
        csv_path = root / "rows.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=(
                "image_path", "std_image_path", "calligrapher_id", "script_id",
                "glyph_id", "character", "source"))
            writer.writeheader()
            writer.writerow({"image_path": str(root / "a.png"), "std_image_path": str(root / "b.png"),
                             "calligrapher_id": 1, "script_id": 0, "glyph_id": 7,
                             "character": "甲", "source": "smoke"})
            writer.writerow({"image_path": str(root / "b.png"), "std_image_path": str(root / "a.png"),
                             "calligrapher_id": 2, "script_id": 0, "glyph_id": 7,
                             "character": "甲", "source": "smoke"})
        cache = root / "cache"
        metadata = build_cache(csv_path, root, cache, workers=1, batch_size=1, stop_after=1)
        dataset = GeometryDataset(str(cache), 128)
        assert dataset.refresh() == 1 and not dataset.completed
        build_cache(csv_path, root, cache, workers=1, batch_size=1)
        assert dataset.refresh() == 2 and dataset.completed
        dataset.set_rows(dataset.ready.copy())
        image, fields = dataset[0]
        assert image.shape == (1, 128, 128) and fields.shape == (5, 128, 128)
        assert image.min() >= 0 and image.max() <= 1
        del dataset
        output = root / "fsoft"
        cfg = Config(cache_dir=str(cache), out_dir=str(output), size=128, base_channels=8,
                     batch_size=2, warmup_rows=1, epochs=1, lr=3e-4, weight_decay=1e-2,
                     num_workers=0, save_every=1, seed=0, device="cuda",
                     compile_model=False, resume="", max_rows=0, poll_seconds=0.1,
                     progress_interval=1)
        result = train(cfg)
        checkpoint = Path(result["checkpoint"])
        state = __import__("torch").load(checkpoint, map_location="cpu", weights_only=False)
        assert state["phase"] == "full" and state["step"] == 1 and state["epoch"] == 1
        assert "optimizer" in state and "batch_position" in state and "epoch_rows" in state
        assert metadata["complete"] is False and (output / "status.json").exists()
        print(json.dumps({"status": "INTEGRATION SMOKE PASS", "rows": 2,
                          "steps": result["step"], "checkpoint": "atomic latest.pt"}))


if __name__ == "__main__":
    main()
