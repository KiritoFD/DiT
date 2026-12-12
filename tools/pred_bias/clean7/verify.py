"""Reproduce the retained non-cursive scans on CPU and index exact duplicates."""

import csv
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from tools.pred_bias.binary.ink import binarize
from tools.pred_bias.binary.denoise.select_train import decide

BASE = Path("runs/pred_bias_1212")
SRC = BASE / "denoised_v1"
WORK = BASE / "clean7_build"
OUT = Path("assets/clean7")


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reproduce(job):
    key, raw, previous = job
    image, _ = binarize(cv2.imread(raw), denoise=True)
    assert np.array_equal(image, cv2.imread(previous, 0)), key
    assert image.shape == (256, 256) and image.min() == 0 and image.max() == 255
    assert not ((image > 0) & (image < 255)).any()
    x, y, w, h = cv2.boundingRect((image == 0).astype(np.uint8))
    assert min(x, y, 256 - x - w, 256 - y - h) >= 20
    return dict(img_id=key, digest=sha256(image.tobytes()).hexdigest())


if __name__ == "__main__":
    cv2.setNumThreads(1)
    WORK.mkdir(exist_ok=False)
    master = read("data_audit/manifests/master.csv")
    quality = read(SRC / "quality.csv")
    rows = read(BASE / "raw_binary_v3/train_corrected.csv")
    assert len({r["img_id"] for r in rows}) == len(rows) == 124486
    jobs = []
    for r, m, q in zip(rows, master, quality, strict=True):
        key = r["img_id"]
        assert key == m["img_id"] == q["img_id"]
        assert r["slot_name"] == m["slot_name"] == q["slot"] and r["character"] == q["character"]
        assert r["script"] == m["script"] and r["script_id"] == m["script_id"]
        assert decide(q, r["character"]) == (q["status"], q["reason"])
        if r["script"] in ("楷", "行") and q["status"] == "keep":
            jobs.append((key, m["raw_scan_path"], q["image_path"]))
    assert len(jobs) == 102509
    with Pool(20) as pool:
        records = []
        for record in pool.imap(reproduce, jobs, chunksize=32):
            records.append(record)
            if len(records) % 10000 == 0:
                print(len(records), flush=True)
    write(WORK / "verified.csv", records)
    print("verified", len(records), len({r["digest"] for r in records}))
