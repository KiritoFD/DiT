"""Index three renderings of each original row without any recognizer."""
from collections import Counter
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tools.data_audit.g4a_restore_v2 import restore_raw_v2


OUT = Path("runs/pred_bias_1212/glyph/views")
MASTER = Path("data_audit/manifests/master.csv")


def descriptor(gray):
    mask = (gray < 128).astype(np.uint8)
    if not mask.any():
        return np.zeros(320, np.float32)
    # Ignore the outer 0.5% ink mass on each side when fitting the square.
    bounds = []
    for axis in (0, 1):
        cumulative = np.cumsum(mask.sum(axis))
        bounds.append(np.searchsorted(cumulative, [0.005 * cumulative[-1], 0.995 * cumulative[-1]]))
    (x, x1), (y, y1) = bounds
    size = max(x1 - x, y1 - y) + 1
    box = np.zeros((size, size), np.float32)
    top, left = (size - (y1 - y + 1)) // 2, (size - (x1 - x + 1)) // 2
    box[top:top+y1-y+1, left:left+x1-x+1] = mask[y:y1+1, x:x1+1]
    features = []
    for side in (8, 16):
        v = cv2.resize(box, (side, side), interpolation=cv2.INTER_AREA).ravel()
        features.append(v / np.linalg.norm(v))
    return np.concatenate(features) / np.sqrt(np.float32(2))


def process(row):
    raw_path, pre_path, current_path = row
    raw, reason = restore_raw_v2(raw_path)
    pre = cv2.imread(pre_path, cv2.IMREAD_GRAYSCALE)
    current = cv2.imread(current_path, cv2.IMREAD_GRAYSCALE)
    assert pre.shape == current.shape == (256, 256), row
    v = np.stack([descriptor(pre), descriptor(current)])
    if raw is None:
        return reason, None, v
    pixels = np.asarray(Image.fromarray(raw).resize((128, 128), Image.Resampling.BILINEAR))
    return "", pixels, np.vstack([v, descriptor(raw)])


def main():
    cv2.setNumThreads(1)
    with MASTER.open(encoding="utf-8-sig") as stream:
        paths = [(r["raw_scan_path"], r["processed_path"], r["cleaned_path"]) for r in csv.DictReader(stream)]
    OUT.mkdir(parents=True, exist_ok=False)
    raw = np.lib.format.open_memmap(OUT / "raw.npy", "w+", np.uint8, shape=(len(paths), 128, 128))
    features = np.zeros((len(paths), 3, 320), np.float32)
    rejects = {}
    with Pool(8) as workers:
        for i, (reason, pixels, values) in enumerate(workers.imap(process, paths, chunksize=32)):
            features[i, :len(values)] = values
            if reason:
                rejects[i] = reason
            else:
                raw[i] = pixels
            if i % 10000 == 0:
                print(i, len(rejects), flush=True)
    raw.flush()
    assert np.isfinite(features).all()
    np.save(OUT / "features.npy", features)
    (OUT / "rejects.json").write_text(json.dumps(rejects))
    print(len(paths), len(rejects), Counter(v.split("|")[0] for v in rejects.values()))


if __name__ == "__main__":
    main()
