"""Columns: original, plain Otsu, previous local correction, raw binary."""
import csv
from pathlib import Path

import cv2
import numpy as np

from tools.binary_clean.algorithm import clean
from tools.pred_bias.binary.ink import binarize

ROOT = Path("runs/pred_bias_1212")


def compare(indices, name):
    rows = dict()
    with open("data_audit/manifests/master.csv", encoding="utf-8-sig") as f:
        for index, row in enumerate(csv.DictReader(f)):
            if index in indices:
                rows[index] = row["raw_scan_path"]
    tiles = []
    for index in indices:
        src = cv2.imread(rows[index])
        old, _, base, _ = clean(src[:, :, ::-1], size=256)
        new, meta = binarize(src)
        print(index, *(round(float(value), 3) for value in meta.values()))
        tile = np.full((134, 560, 3), 223, np.uint8)
        cv2.putText(tile, str(index), (1, 70), cv2.FONT_HERSHEY_SIMPLEX, .35, (25,)*3, 1, cv2.LINE_AA)
        for k, pic in enumerate((src, base, old, new)):
            h, w = pic.shape[:2]
            scale = 126 / max(h, w)
            h, w = round(h*scale), round(w*scale)
            x, y = 47 + k*128 + (126-w)//2, (134-h)//2
            view = cv2.resize(pic, (w, h), interpolation=cv2.INTER_AREA)
            tile[y:y+h, x:x+w] = view if k == 0 else view[:, :, None]
        tiles.append(tile)
    assert cv2.imwrite(str(ROOT / name), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]))


if __name__ == "__main__":
    compare([16683, 16404, 88807, 32963, 53574, 110361, 124425, 117, 78566, 49001,
             37000, 58002, 76003, 99400, 11214, 8090], "compare.png")
    compare([11223, 11256, 11296, 11410, 11426, 11487, 11514, 11566], "stamp.png")
    compare([94331, 105716, 121742, 11514, 24938, 39091, 89508, 24661,
             39623, 26920, 32963, 8090], "fix.png")
