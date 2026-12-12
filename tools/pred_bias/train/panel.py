import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def split(cache: Path, master: str, excluded: set[int]):
    manifest = pq.read_table(cache / "manifest.parquet").to_pylist()
    counts = Counter()
    writers = defaultdict(set)
    rows = []
    with open(master, encoding="utf-8-sig", newline="") as stream:
        for i, (m, r) in enumerate(zip(manifest, csv.DictReader(stream), strict=True)):
            assert i == m["row_id"] and m["image_path"] == r["cleaned_path"]
            if m["script_id"] != 3 or m["split"] != "train" or not r["source_work"] or r["jdj_multi_char"] != "0":
                continue
            assert m["character"] == r["character_literal"] and m["writer_id"] == int(r["writer_id"])
            title, = json.loads(r["source_work"])
            scan, _ = r["work_hash"].split("/slices/")
            assert title and scan and r["source_pixel_sha256"] and r["pixel_sha256"]
            counts[title] += 1
            writers[title].add(m["writer_id"])
            rows.append((i, m["writer_id"], m["character"], title, scan, r["source_pixel_sha256"], r["pixel_sha256"]))
    titles = [k for k, _ in counts.most_common() if writers[k] == {1, 4, 5, 7}][:3]
    test = [r for r in rows if r[3] in titles]
    scans = {r[4] for r in test}
    fingerprints = {key for r in test for key in r[5:]}
    test = [r for r in test if r[0] not in excluded]
    train = [r for r in rows if r[0] not in excluded and r[3] not in titles and r[4] not in scans
             and fingerprints.isdisjoint(r[5:]) and int(hashlib.sha256(r[2].encode()).hexdigest(), 16) % 5]
    assert len(titles) == 3 and {r[1] for r in train} == {1, 4, 5, 7}
    panel = train + test
    ids, raw, chars, works, scan_ids = map(np.asarray, zip(*(r[:5] for r in panel)))
    for name in ("completed_bitmap.npy", "valid_bitmap.npy"):
        assert np.load(cache / name)[ids].all()
    return dict(ids=ids, writers=raw, chars=chars, works=works, scans=scan_ids, n=len(train), titles=titles)


def schedule(writers, chars, cfg, seed):
    by_char = defaultdict(lambda: defaultdict(list))
    singles = defaultdict(list)
    for i, (w, c) in enumerate(zip(writers, chars, strict=True)):
        by_char[c][w].append(i)
        singles[w].append(i)
    groups = [list(group.values()) for group in by_char.values() if len(group) > 1]
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(cfg.steps):
        batch = []
        for i in rng.integers(len(groups), size=(cfg.batch_size - 16) // 2):
            a, b = rng.choice(len(groups[i]), size=2, replace=False)
            batch.extend((rng.choice(groups[i][a]), rng.choice(groups[i][b])))
        batch.extend(rng.choice(singles[w]) for w in rng.integers(4, size=16))
        batches.append(batch)
    return np.asarray(batches)
