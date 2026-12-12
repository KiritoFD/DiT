"""Compare shape retention on controlled degradations of scan masks."""
import csv
from collections import defaultdict
import json

import cv2
import numpy as np

from tools.binary_clean.algorithm import clean
from tools.pred_bias.binary.build import ROOT
from tools.pred_bias.binary.ink import binarize


def align(gray):
    mask = (gray < 128).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    scale = 216 / max(w, h)
    out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(mask[y:y+h, x:x+w] * 255, (out_w, out_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((256, 256), bool)
    i, j = (256 - out_h) // 2, (256 - out_w) // 2
    canvas[i:i+out_h, j:j+out_w] = resized >= 128
    return canvas


def degrade(mask, rng):
    y, x = np.indices(mask.shape, dtype=np.float32) / 255
    edge = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), .7)
    light = 210 - 175 * edge
    noise = rng.standard_normal(mask.shape)
    shade = 15 * (x + y - 1)
    for name, gray in (("control", light), ("dim", 78 - 44 * edge + shade + 5 * noise),
                       ("rubbing", 52 + 125 * edge + shade + 41 * noise)):
        bgr = cv2.cvtColor(gray.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        yield name, bgr
    seal = cv2.cvtColor(light.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    stamp = (x < .2) & (y < .4) & ((x < .04) | (x > .16) | (y < .04) | (y > .36))
    seal[stamp & ~mask] = (45, 50, 182)
    yield "red_border", seal


def main():
    cv2.setNumThreads(1)
    scores = defaultdict(list)
    rng = np.random.default_rng(90)
    ids = []
    with (ROOT / "audit.csv").open() as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if i >= 11214 or i % 43:
                continue
            gray = cv2.imread(row["raw_scan_path"], cv2.IMREAD_GRAYSCALE)
            assert gray.shape == (256, 256)
            mask = gray < 128
            if mask.mean() > .5:
                mask = ~mask
            ids.append(i)
            target = align(np.where(mask, 0, 255).astype(np.uint8))
            for case, bgr in degrade(mask, rng):
                local, _, otsu, _ = clean(bgr[:, :, ::-1], size=256)
                raw, _ = binarize(bgr)
                for method, image in (("otsu", otsu), ("local", local), ("v2", raw)):
                    pred = align(image)
                    tp = (target & pred).sum()
                    scores[case, method].append([tp/(target | pred).sum(), tp/pred.sum(), tp/target.sum()])
    report = dict(count=len(ids), rows=ids, results={})
    for (case, method), values in scores.items():
        a = np.asarray(values)
        report["results"].setdefault(case, {})[method] = dict(iou=a[:, 0].mean(),
            p10_iou=np.percentile(a[:, 0], 10), precision=a[:, 1].mean(), recall=a[:, 2].mean())
    (ROOT / "stress.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(len(ids), report["results"])


if __name__ == "__main__":
    main()
