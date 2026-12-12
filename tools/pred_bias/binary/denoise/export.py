"""Build aligned PNGs, recording source and residual fragmentation separately."""

import csv
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
from tools.pred_bias.binary.ink import binarize

BASE = Path("runs/pred_bias_1212").resolve()
OUT = BASE / "denoised_v1"


def render(job):
    i, row, source = job
    assert row["img_id"] == source["img_id"]
    image, m = binarize(cv2.imread(source["raw_scan_path"]), denoise=True)
    path = OUT / "images" / f"{i // 1000:03d}" / (row["img_id"] + ".png")
    assert cv2.imwrite(str(path), image)
    check = cv2.imread(str(path), 0)
    np.testing.assert_array_equal(check, image)
    assert check.shape == (256, 256) and set(np.unique(check)) == {0, 255}
    ink = (check == 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(ink)
    assert min(x, y, 256 - x - w, 256 - y - h) >= 20
    _, _, boxes, _ = cv2.connectedComponentsWithStats(ink)
    areas = boxes[1:, 4]
    small = areas[areas < 50]
    perimeter = cv2.countNonZero(ink - cv2.erode(ink, None))
    old = cv2.imread(row["image_path"], 0)
    overlap = np.count_nonzero((old == 0) & (check == 0)) / np.count_nonzero((old == 0) | (check == 0))
    return dict(
        img_id=row["img_id"],
        image_path=str(path),
        **m,
        cc=len(areas),
        tiny=len(small),
        fragments=small.sum() / ink.sum(),
        rough=perimeter / np.sqrt(ink.sum()),
        iou=overlap,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    rows = list(csv.DictReader((BASE / "raw_binary_v3/train_corrected.csv").open()))
    master = csv.DictReader(open("data_audit/manifests/master.csv"))
    OUT.mkdir(exist_ok=False)
    for j in range(0, len(rows), 1000):
        (OUT / "images" / f"{j // 1000:03d}").mkdir(parents=True)
    with Pool(16) as pool, (OUT / "audit.csv").open("w", newline="") as f:
        jobs = ((i, r, m) for i, (r, m) in enumerate(zip(rows, master, strict=True)))
        for i, result in enumerate(pool.imap(render, jobs, chunksize=32)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            if i % 10000 == 0:
                print(i, flush=True)
    assert i + 1 == 124486
    print("DONE")
