"""Build a metric-targeted, high-resolution panel for direct image review."""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    root = Path(sys.argv[1])
    output = Path(sys.argv[2])
    images = np.load(root / "images.npz")
    with (root / "samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    with (root / "selection.csv").open(encoding="utf-8-sig", newline="") as stream:
        selected = list(csv.DictReader(stream))
    rows = {}
    for sample in samples:
        rows[(sample["method"], sample["seed"], sample["index"])] = sample
    candidates = []
    for seed_index, seed in enumerate(("11", "29")):
        for index, ref in enumerate(selected[seed_index * 200:(seed_index + 1) * 200]):
            parent = rows[("parent", seed, str(index))]
            candidate = rows[("candidate", seed, str(index))]
            delta = {key: float(candidate[key]) - float(parent[key]) for key in
                     ("endpoints", "branches", "fragments", "spur_proxy", "short_gap_pairs",
                      "missing_skeleton_1px", "extra_ink_ratio")}
            changed = float((np.abs(images["candidate"][seed_index * 200 + index].astype(np.int16)
                                    - images["parent"][seed_index * 200 + index].astype(np.int16)) > 12).mean())
            candidates.append((seed_index * 200 + index, ref["character"], seed, delta, changed))
    chosen = []
    for score in (lambda r: r[3]["fragments"], lambda r: -r[3]["fragments"],
                  lambda r: r[3]["missing_skeleton_1px"], lambda r: r[4]):
        chosen.extend(sorted(candidates, key=score, reverse=True)[:4])
    unique = {}
    for item in chosen:
        unique.setdefault(item[0], item)
    chosen = list(unique.values())[:16]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    tile = 192
    top = 30
    row_height = tile + 38
    sheet = Image.new("RGB", (tile * 4 + 210, top + row_height * len(chosen)), "#eef2f4")
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(("GT", "parent", "candidate", "changed pixels")):
        draw.text((205 + column * tile, 4), label, font=small, fill="#172f46")
    for row_index, (flat, char, seed, delta, _) in enumerate(chosen):
        y = top + row_index * row_height
        draw.text((8, y + 5), f"{char}  s{seed}", font=font, fill="#172f46")
        draw.text((8, y + 32), f"frag {delta['fragments']:+.0f}\nmiss {delta['missing_skeleton_1px']:+.3f}\nspur {delta['spur_proxy']:+.0f}",
                  font=small, fill="#394d5c", spacing=2)
        ref, parent, candidate = (images[key][flat] for key in ("gt", "parent", "candidate"))
        difference = np.zeros((*parent.shape, 3), dtype=np.uint8) + 255
        changed = np.abs(candidate.astype(np.int16) - parent.astype(np.int16)) > 12
        difference[changed] = (205, 42, 52)
        for column, image in enumerate((ref, parent, candidate, difference)):
            if image.ndim == 2:
                image = Image.fromarray(image).convert("RGB")
            else:
                image = Image.fromarray(image)
            sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS),
                        (205 + column * tile, y))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    print(output)


if __name__ == "__main__":
    main()
