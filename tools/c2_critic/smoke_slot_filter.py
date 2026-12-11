"""End-to-end CUDA smoke for single-writer script exclusion."""
from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from tools.c2_critic.config import Config
from tools.c2_critic.data import C2Dataset
from tools.c2_critic.train import train
from tools.geometry_memmap.build_memmap import build_cache


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("slot-filter smoke requires CUDA")
    with tempfile.TemporaryDirectory(prefix="c2_slot_filter_") as temporary:
        root = Path(temporary)
        rows = []
        for group in range(2):
            for writer, script, glyph in ((10, 3, 42), (20, 3, 42), (30, 8, 99)):
                image_path = f"g{group}_w{writer}_s{script}.png"
                image = Image.new("L", (128, 128), 255)
                draw = ImageDraw.Draw(image)
                offset = group * 3 + writer // 10
                draw.line((24 + offset, 18, 102 - offset, 110), fill=0, width=7)
                draw.line((28, 100 - offset, 100, 30 + offset), fill=0, width=6)
                image.save(root / image_path)
                rows.append({"image_path": image_path, "std_image_path": image_path,
                             "writer_id": writer, "script_id": script, "glyph_id": glyph,
                             "character": "永" if script == 3 else "草",
                             "source_group": f"book-{group}", "source": "synthetic-smoke"})
        csv_path = root / "rows.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        cache = root / "cache"
        build_cache(csv_path, root, cache, workers=1, batch_size=2)
        train_set = C2Dataset(cache / "metadata.json", "train")
        val_set = C2Dataset(cache / "metadata.json", "val")
        filtering = C2Dataset.configure_trainable_slots(train_set, val_set)
        assert filtering["active_raw_script_slots"] == [0]
        assert filtering["train_rows_after_filter"] == 2
        assert filtering["val_rows_after_filter"] == 2
        excluded_scripts = {row["script_id"] for row in filtering["excluded_rows"]}
        assert excluded_scripts == {8}
        train_set.close()
        val_set.close()

        config = Config(metadata=str(cache / "metadata.json"), output=str(root / "out"),
                        batch_size=2, epochs=1, patience=1, num_workers=0, log_every=1)
        result = train(config)
        checkpoint = torch.load(root / "out" / "latest.pt", map_location="cpu", weights_only=False)
        report = json.loads((root / "out" / "slot_filter.json").read_text(encoding="utf-8"))
        assert result["accepted_for_generator"] is False
        assert "optimizer" in checkpoint
        assert report["active_raw_script_slots"] == [0]
        assert {row["script_id"] for row in report["excluded_rows"]} == {8}
        print(json.dumps({"status": "PASS", "single_writer_script_excluded": 8,
                          "trained_script_slots": report["active_raw_script_slots"],
                          "train_rows": report["train_rows_after_filter"],
                          "val_rows": report["val_rows_after_filter"],
                          "optimizer_checkpoint": True,
                          "accepted_for_generator": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
