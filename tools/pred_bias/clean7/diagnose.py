"""Topology diagnostics for guidance and closing, measured before resizing."""

from pathlib import Path
import csv
import json
import cv2
import numpy as np
from skimage.morphology import skeletonize
from .cleanup import clean
from tools.pred_bias.glyph.extract import descriptor

root = Path("runs/clean7_posters/clean7_pair_50000")
out = Path("docs/pred_bias/clean7/repair")
out.mkdir(exist_ok=True, parents=True)
rows = json.loads((root / "manifest.json").read_text(encoding="utf8"))["rows"]


def tiles(name):
    a = cv2.imread(str(root / (name + ".png")), 0)
    return a.reshape(20, 256, 8, 256).transpose(0, 2, 1, 3).reshape(160, 256, 256)


def metrics(gray, ref):
    m = (gray < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    area = stats[1:, 4]
    sk = skeletonize(m > 0).astype(np.uint8)
    ends = np.count_nonzero((sk > 0) & (cv2.filter2D(sk, -1, np.ones((3, 3), np.uint8)) == 2))
    holes = cv2.connectedComponentsWithStats(1 - m)[2][1:, 4]
    return dict(
        cc=n - 1,
        large=int((area >= 32).sum()),
        specks=int((area <= 6).sum()),
        fragments=100 * area[area < max(4, m.sum() * 0.005)].sum() / m.sum(),
        endpoints=ends,
        holes=int((holes >= 20).sum()) - 1,
        ink=100 * m.mean(),
        cosine=float(descriptor(gray) @ descriptor(ref)),
    )


if __name__ == "__main__":
    ref = tiles("refs")
    base = tiles("output")
    groups = {"ref": ref, "vae": tiles("roundtrip"), "original": base}
    for d in (0, 3, 5, 9):
        groups[f"cv{d}"] = np.array([clean(x, d) for x in base])
    for a in (0.5, 1.0, 1.5, 2.0):
        name = f"cfg{a:.1f}"
        assert (root / (name + ".png")).exists()
        groups[name] = tiles(name)
        for d in (3, 5):
            groups[name + f"_cv{d}"] = np.array([clean(x, d) for x in groups[name]])
    groups["ref_cv3"] = np.array([clean(x, 3) for x in ref])
    results = []
    for name, images in groups.items():
        stats = [metrics(x, y) for x, y in zip(images, ref, strict=True)]
        means = {k: round(float(np.mean([s[k] for s in stats])), 5) for k in stats[0]}
        print(name, means, flush=True)
        results.append(dict(method=name, **means))
    with (out / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
