"""Same-noise writer changes versus empirical same-glyph attribute differences."""
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from tools.geometry_memmap.fields import build_fields, fields_to_attrs, load_gray


ROOT = Path("runs/pred_bias_1212")
CACHE = Path("runs/kg_s4_agile/cache/geometry_structure_v2")
WRITERS = [1, 4, 5, 7]


def differences(x):
    a, b = np.array(list(combinations(range(4), 2))).T
    return x[:, a] - x[:, b]


def metrics(y, target):
    error = np.abs(y - target)
    dot = (y * target).sum(-1)
    denom = np.linalg.norm(y, axis=-1) * np.linalg.norm(target, axis=-1)
    return dict(huber=float(np.where(error < 1, 0.5 * error**2, error - 0.5).mean()),
                cosine=float((dot / denom.clip(1e-12)).mean()),
                rms_ratio=float(np.sqrt(np.mean(y**2) / np.mean(target**2))))


def main():
    info = json.loads((ROOT / "domain/results.json").read_text())
    chars = info["glyphs"]
    index = {(c, w): [] for c in chars for w in WRITERS}
    with open("data_audit/manifests/master.csv", encoding="utf-8-sig") as stream:
        for i, r in enumerate(csv.DictReader(stream)):
            key = (r["character_literal"], int(r["writer_id"]))
            if r["script_id"] == "3" and key in index and r["source_work"] and r["jdj_multi_char"] == "0":
                index[key].append(i)
    valid = [c for c in chars if all(index[c, w] for w in WRITERS)]
    attrs = np.load(CACHE / "attrs.f32.npy").astype(np.float64)
    panel = np.load(ROOT / "xing/panel.npz")
    scale = attrs[panel["ids"][:int(panel["n"])]].std(0).clip(1e-4)
    reference = np.array([[attrs[index[c, w]].mean(0) for w in WRITERS] for c in valid])
    target = differences(reference / scale)
    result = dict(writers=WRITERS, support={c: [len(index[c, w]) for w in WRITERS] for c in chars},
                  valid=valid, zero_huber=metrics(np.zeros_like(target), target)["huber"])
    sheet = Image.new("L", (8 * 128 + 16, len(chars) * 128), 235)
    for col, arm in enumerate(("parent100", "domain")):
        folder = ROOT / arm
        sample = json.loads((folder / "samples.json").read_text())
        for key in ("vae", "std", "sigma", "script_raw", "script_model", "solver", "steps", "cfg", "shift"):
            assert sample[key] == info["generation"][key]
        images = {(r["char"], r["writer"]): r for r in sample["rows"] if r["stage"] == "final"}
        assert set(images) == set(index)
        features = {}
        for (c, w), row in images.items():
            assert row["seed"] == info["seed_start"] + chars.index(c)
            path = folder / row["path"]
            gray = load_gray(str(path), 128)
            fields, reason, _ = build_fields(gray)
            assert not reason, (c, w, reason)
            features[c, w] = fields_to_attrs(fields)
            with Image.open(path) as im:
                sheet.paste(im.convert("L").resize((128, 128), Image.Resampling.LANCZOS),
                            (col * 528 + WRITERS.index(w) * 128, chars.index(c) * 128))
        values = np.array([[features[c, w] for w in WRITERS] for c in valid])
        y = differences(values / scale)
        stats = {k: metrics(y[:, :, p], target[:, :, p]) for k, p in
                 (("all", slice(None)), ("G", slice(8)), ("T", slice(8, 16)), ("B", slice(16, 24)))}
        stats["by_char"] = {c: metrics(gen, ref) for c, gen, ref in zip(valid, y, target, strict=True)}
        result[str(sample["step"])] = stats
    sheet.save(ROOT / "paired.png")
    (ROOT / "delta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    main()
