import csv, json, statistics
import numpy as np
from pathlib import Path
from PIL import Image

root = Path("runs/clean7_posters")
log = [json.loads(l) for l in open("runs/clean7_pair/S4/train.jsonl")]
refs = {}
for x in csv.DictReader(open("assets/clean7/train.csv")):
    refs.setdefault((x["character"], x["slot_name"]), []).append(x["image_path"])
for step in [10000, 30000, 40000, 50000]:
    d = root / f"clean7_pair_{step}"
    rows = json.loads((d / "manifest.json").read_text())["rows"]
    im = (
        np.asarray(Image.open(d / "output.png").convert("L"))
        .reshape(20, 256, 8, 256)
        .transpose(0, 2, 1, 3)
        .reshape(160, 256, 256)
        < 128
    )
    values = []
    high = []
    for a, (_, ch, slot, _) in zip(im, rows):
        candidates = [np.asarray(Image.open(path)) < 128 for path in refs[ch, slot]]
        values.append(max(float((a & b).sum() / (a | b).sum()) for b in candidates))
        if values[-1] > 0.90:
            high.append((ch, slot, round(values[-1], 3), len(candidates)))
    b = [x for x in log if step - 1000 < x["step"] <= step]
    print(
        step,
        *(round(statistics.mean(r[key] for r in b), 6) for key in ["fm", "velocity_pair"]),
        round(np.mean(values), 5),
        sum(v > 0.9 for v in values),
        sum(v > 0.95 for v in values),
        high,
        flush=True,
    )
