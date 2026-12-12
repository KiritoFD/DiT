"""Review four aligned views, retaining the original row IDs."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from tools.pred_bias.glyph.extract import MASTER, OUT


def aligned(ids, rows, raw, target: Path):
    sheet = Image.new("L", (2 * 512, 124 * ((len(ids) + 1) // 2)), 232)
    draw = ImageDraw.Draw(sheet)
    for j, i in enumerate(ids):
        row = rows[i]
        x, y = (j % 2) * 512, (j // 2) * 124
        draw.text((x+4, y+47), str(i), fill=30)
        for k, name in enumerate(("raw_scan_path", "raw", "processed_path", "cleaned_path")):
            tile = Image.fromarray(raw[i]) if name == "raw" else Image.open(row[name])
            with tile:
                image = ImageOps.pad(tile.convert("L"), (114, 114), color=206)
                sheet.paste(image, (x + 47 + k*116, y+5))
    sheet.save(target)


def main():
    out = OUT.parent
    raw = np.load(OUT / "raw.npy", mmap_mode="r")
    with MASTER.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    with (out / "review.csv").open(encoding="utf-8") as stream:
        review = list(csv.DictReader(stream))
    assert len(rows) == len(review) == len(raw)
    assert all(a["img_id"] == b["img_id"] for a, b in zip(rows, review))
    ids = [32963, 53574, 89732, 124361, 124425, 124328, 92123, 110361, 117, 11214, 88807, 78566]
    assert all(review[i]["raw_flux"] for i in ids)
    aligned(ids, rows, raw, out / "cases.png")
    top = sorted((i for i, r in enumerate(review) if r["pre_flux"] and r["literal"] != "一"),
                 key=lambda i: float(review[i]["pre_flux"]) - float(review[i]["pre_raw"]), reverse=True)
    aligned(top[:12], rows, raw, out / "ranked.png")
    print([(i, review[i]["literal"]) for i in top[:12]])
    with (out / "cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review[i] for i in ids + top[:12])

    valid = [r for r in review if r["raw_flux"]]
    distances = np.array([[r[k] for k in ("pre_raw", "pre_flux", "raw_flux")] for r in valid], float)
    a, b, c = distances.T
    # Flag large movement away from both agreeing sources, without changing labels.
    flag = (a <= np.median(a)) & (b >= np.percentile(b, 99)) & (c >= np.percentile(c, 99))
    queue = [r for r, keep in zip(valid, flag, strict=True) if keep]
    queue.sort(key=lambda r: -float(r["raw_flux"]))
    with (out / "priority.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(queue)
    print("review candidates", len(queue))
    aligned([int(r["row"]) for r in queue[:12]], rows, raw, out / "priority.png")

    features = np.load(OUT / "features.npy", mmap_mode="r")
    examples = [("一", "0"), ("一", "3"), ("門", "0"), ("三", "3"), ("暑", "3"), ("州", "0")]
    sheet = Image.new("L", (12 * 84 + 16, len(examples) * 104), 232)
    draw = ImageDraw.Draw(sheet)
    for row, (char, script) in enumerate(examples):
        for cluster in (0, 1):
            ids = [i for i, r in enumerate(review) if (r["literal"], r["script"], r["raw_group"]) ==
                   (char, script, str(cluster))]
            view = features[ids, 2]
            order = np.argsort(np.linalg.norm(view - view.mean(0), axis=1))
            for col, idx in enumerate(order[:6]):
                i = ids[idx]
                x, y = cluster * 520 + col * 84, row * 104
                sheet.paste(Image.fromarray(raw[i]).resize((82, 82), Image.Resampling.LANCZOS), (x, y))
                draw.text((x+2, y+84), f"{i} W{review[i]['writer']}", fill=25)
    sheet.save(out / "clusters.png")


if __name__ == "__main__":
    main()
