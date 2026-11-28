"""Reproducible Top8 training-only cohort; no evaluation images are admitted."""
import argparse, csv, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "cohort.json"
    if manifest.exists():
        rows = json.loads(manifest.read_text())
        assert len(rows) == 200 and len({r["img_id"] for r in rows}) == 200
        return rows
    source = Path("assets/new8_20261115/train.csv")
    excluded = set()
    for p in Path("assets/new8_20261115/eval").glob("*.csv"):
        excluded.update(r["img_id"] for r in csv.DictReader(open(p, encoding="utf-8-sig")))
    groups = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader(open(source, encoding="utf-8-sig")):
        if row["img_id"] not in excluded:
            groups[row["calligrapher_id"]][row["script_id"]].append(row)
    assert len(groups) == 8
    rng = random.Random(20261116)
    selected = []
    for writer, scripts in sorted(groups.items()):
        quotas = dict.fromkeys(sorted(scripts), 25 // len(scripts))
        for key in sorted(scripts)[:25 % len(scripts)]:
            quotas[key] += 1
        # Cap sparse script quotas and redistribute within the same writer.
        quotas = {key: min(count, len(scripts[key])) for key, count in quotas.items()}
        while sum(quotas.values()) < 25:
            available = [key for key in sorted(scripts) if quotas[key] < len(scripts[key])]
            assert available, writer
            for key in available:
                quotas[key] += 1
                if sum(quotas.values()) == 25:
                    break
        for script, rows in sorted(scripts.items()):
            pool = rng.sample(rows, min(100, len(rows)))
            scored = []
            for row in pool:
                path = Path(row["image_path"])
                with Image.open(path) as im:
                    arr = np.asarray(im.convert("L").resize((256, 256)), np.float32) / 255
                # A coverage proxy, not a ground-truth damage label.
                edge = np.concatenate([arr[:20].ravel(), arr[-20:].ravel(),
                                       arr[:, :20].ravel(), arr[:, -20:].ravel()])
                score = float((edge < .75).mean() + ((arr > .05) & (arr < .95)).mean())
                scored.append((score, row))
            scored.sort(key=lambda pair: (pair[0], pair[1]["img_id"]))
            count = quotas[script]
            # Quantile-spaced selections include clear and noisy-looking inputs.
            for index in np.linspace(0, len(scored) - 1, count).round().astype(int):
                score, row = scored[index]
                selected.append(dict(row, source="gt", source_path=row["image_path"],
                                     source_sha256=sha(row["image_path"]),
                                     quality_coverage_proxy=score,
                                     quality_label="unreviewed"))
    assert len(selected) == 200
    assert len({r["img_id"] for r in selected}) == 200
    assert not ({r["img_id"] for r in selected} & excluded)
    # Round-robin writers: early previews cover all eight.
    buckets = defaultdict(list)
    for row in selected:
        buckets[row["calligrapher_id"]].append(row)
    selected = [buckets[w][i] for i in range(25) for w in sorted(buckets)]
    manifest.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "cohort_summary.json").write_text(json.dumps(dict(
        n=200, writers=dict(Counter(r["calligrapher"] for r in selected)),
        scripts=dict(Counter(r["script"] for r in selected)),
        source_csv=str(source), source_csv_sha256=sha(source),
        excluded_eval_ids=len(excluded), eval_overlap=0,
        selection="25 per writer; legal scripts balanced; noise-proxy quantiles",
        seed=20261116, binary_preprocessing=False), ensure_ascii=False, indent=2))
    return selected

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = prepare(args.out)
    print("COHORT_READY", len(rows), flush=True)
