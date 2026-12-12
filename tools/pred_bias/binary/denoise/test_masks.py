from collections import defaultdict
import csv
import cv2
import numpy as np
from tools.pred_bias.binary.stress import align, degrade, ROOT
from tools.pred_bias.binary.ink import binarize

cv2.setNumThreads(1)
scores = defaultdict(list)
rng = np.random.default_rng(90)
for i, row in enumerate(csv.DictReader((ROOT / "audit.csv").open())):
    if i >= 11214 or i % 43:
        continue
    mask = cv2.imread(row["raw_scan_path"], 0) < 128
    if mask.mean() > 0.5:
        mask = ~mask
    target = align(np.where(mask, 0, 255).astype(np.uint8))
    for case, scan in degrade(mask, rng):
        for use in (False, True):
            pred = align(binarize(scan, denoise=use)[0])
            tp = (target & pred).sum()
            scores[case, str(use)].append([tp / (target | pred).sum(), tp / pred.sum(), tp / target.sum()])
for key, v in scores.items():
    print(key, len(v), np.mean(v, axis=0), np.percentile(np.array(v)[:, 0], 10))
