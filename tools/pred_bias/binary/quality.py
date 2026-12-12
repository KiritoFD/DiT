"""Audit the final training PNGs independently of the latent encoder."""
from collections import Counter, defaultdict
import csv
import json
from multiprocessing import Pool

import cv2
import numpy as np

from tools.pred_bias.binary.build import ROOT
from tools.pred_bias.glyph.audit import hidden_pair, partition
from tools.pred_bias.glyph.extract import descriptor


def inspect(path):
    gray = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert gray.shape == (256, 256) and gray.dtype == np.uint8
    assert gray.min() == 0 and gray.max() == 255 and not ((gray > 0) & (gray < 255)).any()
    mask = (gray == 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    assert min(x, y, 256 - x - w, 256 - y - h) >= 20
    return descriptor(gray), cv2.connectedComponents(mask)[0] - 1, mask.mean()


def main():
    cv2.setNumThreads(1)
    with (ROOT / "train.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (ROOT / "audit.csv").open() as stream:
        meta = list(csv.DictReader(stream))
    assert len(rows) == len(meta) == 124486
    for i, (r, m) in enumerate(zip(rows, meta)):
        assert int(m["row"]) == i and r["image_path"] == m["image_path"]
    with Pool(10) as pool:
        vectors, components, ink = zip(*pool.imap(inspect, [r["image_path"] for r in rows], chunksize=32))
    x = np.stack(vectors)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    np.testing.assert_array_equal(ink, [float(m["ink_ratio"]) for m in meta])
    np.save(ROOT / "shapes.npy", x)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["character"], r["script_id"]].append(i)
    summary = dict(rows=len(rows), slots=dict(Counter(r["slot_name"] for r in rows)),
                   glyphs=len(groups), inverted=sum(m["inverted"] == "True" for m in meta),
                   low_confidence=sum(float(m["polarity_confidence"]) < .2 for m in meta),
                   stamps=sum(int(m["stamp"]) for m in meta), grain=sum(int(m["grain"]) for m in meta),
                   percentiles=[0, 1, 5, 50, 95, 99, 100], tests=[])
    for key, values in (("ink", ink), ("components", components)):
        summary[key] = np.percentile(values, summary["percentiles"]).tolist()
    labels = np.full(len(rows), -1)
    with (ROOT / "clusters.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["literal", "script_id", "n0", "n1", "silhouette"])
        for key, ids in groups.items():
            if len(ids) >= 4:
                labels[ids], strength = partition(x[ids])
                writer.writerow([*key, *np.bincount(labels[ids]), strength])
    np.save(ROOT / "clusters.npy", labels)
    summary["partitioned"] = int((labels >= 0).sum())
    for pair in ("一壹", "十拾", "万萬", "人入", "己已"):
        for script in ("0", "3"):
            left, right = [groups[c, script] for c in pair]
            if min(len(left), len(right)) < 2:
                continue
            summary["tests"].append(dict(pair=pair, script=script, **hidden_pair(x, left, right)))
    (ROOT / "quality.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(summary)


if __name__ == "__main__":
    main()
