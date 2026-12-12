"""Apply visually adjudicated glyph changes without editing the source dataset."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from tools.pred_bias.binary.build import ROOT
from tools.pred_bias.glyph.extract import descriptor

DECISIONS = Path(__file__).with_name("decisions.txt")


def main():
    with (ROOT / "train.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    config = json.loads((Path(__file__).parents[1] / "train/s4.json").read_text())
    remap = json.loads(Path(config["char_remap_json"]).read_text())
    ids = {r["character"]: r["character_id"] for r in rows}
    assert all(ids[r["character"]] == r["character_id"] for r in rows)
    pairs = {(r["script_id"], r["character"]) for r in rows}
    shapes = np.load(ROOT / "shapes.npy", mmap_mode="r")
    changes = {}
    for line in DECISIONS.read_text(encoding="utf-8").splitlines():
        (before, after), *indices = line.split()
        for i in map(int, indices):
            r = rows[i]
            script = r["script_id"]
            assert i not in changes and r["character"] == before
            assert (script, after) in pairs and ids[after] in remap
            changes[i] = dict(row=i, img_id=r["img_id"], script_id=script, before=before, after=after,
                              old_id=ids[before], new_id=ids[after])
            r.update(character=after, character_id=ids[after])
    panel = Image.new("L", (8*144, ((len(changes)+7)//8)*53), 155)
    for k, (i, edit) in enumerate(changes.items()):
        with Image.open(rows[i]["image_path"]) as im:
            target = im.copy()
        np.testing.assert_allclose(descriptor(np.asarray(target)), shapes[i], atol=1e-6)
        refs = []
        for key in ("before", "after"):
            path = Path(config["std_soft_root"]) / edit["script_id"] / f"U+{ord(edit[key]):05X}.png"
            with Image.open(path) as im:
                std = ImageOps.invert(im.convert("L"))
            assert std.size == (64, 64) and std.getextrema() == (0, 255)
            edit[f"cos_{key}"] = round(float(descriptor(np.asarray(std)) @ shapes[i]), 5)
            refs.append(std)
        assert refs[0].tobytes() != refs[1].tobytes()
        for j, pic in enumerate((refs[0], target, refs[1])):
            panel.paste(pic.resize((47, 47)), (k%8*144+j*47, k//8*53))
    panel.save(ROOT / "corrections.png")
    for name, records in (("corrections.csv", list(changes.values())), ("train_corrected.csv", rows)):
        with (ROOT / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    for key in ("cos_before", "cos_after"):
        print(key, np.mean([r[key] for r in changes.values()]))
    print(len(changes), "edits", sum(r["cos_after"] > r["cos_before"] for r in changes.values()), "closer")


if __name__ == "__main__":
    main()
