"""Read pixels exclusively from master.raw_scan_path and match labels by identity."""
import csv
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from tools.pred_bias.binary.ink import binarize

ROOT = Path("runs/pred_bias_1212/raw_binary_v2").resolve()
FIELDS = "img_id calligrapher calligrapher_id script script_id character character_id slot_name pair_id source generic dataset_group".split()


def render(job):
    index, path, target = job
    canvas, meta = binarize(cv2.imread(path))
    assert 0 < meta["ink_ratio"] < 1 and np.all((canvas == 0) | (canvas == 255)), path
    assert cv2.imwrite(str(target), canvas), target
    return dict(row=index, image_path=str(target), raw_scan_path=path, **meta)


def main():
    cv2.setNumThreads(1)
    rows, jobs = [], []
    with open("data_audit/manifests/master.csv", encoding="utf-8-sig") as f, open(
            "assets/flux-full/train.csv", encoding="utf-8-sig") as g:
        for i, (raw, old) in enumerate(zip(csv.DictReader(f), csv.DictReader(g), strict=True)):
            for key, label in zip(("img_id", "writer_id", "script_id", "character_literal"),
                                  ("img_id", "calligrapher_id", "script_id", "character")):
                assert raw[key] == old[label], (i, key, raw[key], old[label])
            rows.append({k: old[k] for k in FIELDS})
            target = ROOT / "images" / f"{i//1000:03d}" / f"{raw['img_id']}.png"
            jobs.append((i, raw["raw_scan_path"], target))
    assert len({r["img_id"] for r in rows}) == len(rows) == 124486
    ROOT.mkdir(exist_ok=False)
    for _, _, target in jobs[::1000]:
        target.parent.mkdir(parents=True)
    with Pool(14) as pool, (ROOT / "audit.csv").open("x") as audit:
        for i, result in enumerate(pool.imap(render, jobs, chunksize=32)):
            if i == 0:
                report = csv.DictWriter(audit, fieldnames=list(result))
                report.writeheader()
            report.writerow(result)
            rows[i].update(image_path=result["image_path"], sample_weight=1 / len(rows),
                           processing="raw_binary", ink_ratio=result["ink_ratio"])
            if i % 10000 == 0:
                print(i, flush=True)
    with (ROOT / "train.csv").open("x") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Rendered", len(rows))


if __name__ == "__main__":
    main()
