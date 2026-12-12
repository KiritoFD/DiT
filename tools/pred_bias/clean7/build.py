"""Publish independent clean7 assets. Reuse only pixel-verified latent rows."""

from collections import Counter
from hashlib import sha256
import json
import shutil
import cv2
import numpy as np
from .verify import BASE, OUT, SRC, WORK, read, write

# Decisions from risk.png, keyed by immutable scan ID.
FIX = {
    "405085": "后後",
    "381658": "后後",
    "1087794": "叶葉",
    "381336": "叶葉",
    "405947": "为為",
    "381650": "为為",
    "392759": "义義",
}
HOLD = {"1047939": "extra ink under second bar"}
V3 = BASE / "raw_binary_v3"


def gather(rows):
    cache = json.loads((SRC / "cache_complete.json").read_text())
    ids = {int(r["img_id"]) for r in rows}
    cursor = 0
    shards = []
    dest = OUT / "latents"
    dest.mkdir()
    for j, info in enumerate(cache["shards"]):
        with np.load(info["path"], allow_pickle=False) as data:
            idx = [i for i, k in enumerate(data["img_ids"]) if k in ids]
            arrays = {k: data[k][idx] for k in ("img_ids", "names", "latents")}
        selected = rows[cursor : cursor + len(idx)]
        np.testing.assert_array_equal(arrays["img_ids"], [int(r["img_id"]) for r in selected])
        np.testing.assert_array_equal(arrays["names"], [r["img_id"] + ".png" for r in selected])
        assert np.isfinite(arrays["latents"]).all()
        path = dest / f"shard_{j:05d}.npz"
        np.savez(path, **arrays)
        with np.load(path, allow_pickle=False) as result:
            for k, a in arrays.items():
                np.testing.assert_array_equal(result[k], a)
        shards.append(dict(path=str(path.resolve()), rows=len(idx), size=path.stat().st_size, fresh=0))
        cursor += len(idx)
    assert cursor == len(rows)
    train = (OUT / "train.csv").resolve()
    cache.update(rows=cursor, encoded=cursor, shards=shards, train_csv=dict(path=str(train), size=train.stat().st_size))
    (OUT / "cache_complete.json").write_text(json.dumps(cache, indent=2))


def main():
    cv2.setNumThreads(1)
    verified = read(WORK / "verified.csv")
    hashes = {r["img_id"]: r["digest"] for r in verified}
    assert len(hashes) == len(set(hashes.values())) == len(verified) == 102509
    prior = {r["img_id"]: r for r in read(SRC / "before_labels.csv")}
    source = read(SRC / "train.csv")
    ids = {r["character"]: r["character_id"] for r in source}
    rows = [r for r in source if r["img_id"] in hashes and r["img_id"] not in HOLD]
    assert len(rows) == 102508 and set(FIX).issubset(hashes)
    assert len({r["calligrapher"] for r in rows}) == 7 and {r["script"] for r in rows} == {"楷", "行"}
    OUT.mkdir(exist_ok=False)
    edits, original = [], []
    for i, r in enumerate(rows):
        key = r["img_id"]
        if key in FIX:
            before, after = FIX[key]
            assert r["character"] == before
            r.update(character=after, character_id=ids[after])
        path = OUT / "images" / f"{i // 1000:03d}" / (key + ".png")
        if i % 1000 == 0:
            path.parent.mkdir(parents=True)
        shutil.copyfile(r["image_path"], path)
        assert sha256(cv2.imread(str(path), 0).tobytes()).hexdigest() == hashes[key]
        r.update(image_path=str(path.resolve()), sample_weight=1 / len(rows), processing="clean7")
        old = prior[key]
        original.append(dict(r, character=old["character"], character_id=old["character_id"]))
        if old["character"] != r["character"]:
            edits.append(
                dict(
                    row=i,
                    img_id=key,
                    before=old["character"],
                    after=r["character"],
                    old_id=old["character_id"],
                    new_id=r["character_id"],
                )
            )
    write(OUT / "train.csv", rows)
    write(OUT / "before_labels.csv", original)
    write(OUT / "corrections.csv", edits)
    pairs = {(r["script_id"], r["character"]) for r in rows}
    bank = OUT / "std_bbox64"
    for sid in ("0", "3"):
        (bank / sid).mkdir(parents=True)
    index = [r for r in read(V3 / "std_bbox64/index.csv") if (r["script_id"], r["character"]) in pairs]
    assert len(index) == len(pairs) == len({r["path"] for r in index})
    for r in index:
        p = bank / r["path"]
        shutil.copyfile(V3 / "std_bbox64" / r["path"], p)
        mask = cv2.imread(str(p), 0)
        assert mask.shape == (64, 64) and mask.min() == 0 and mask.max() > 0
    write(bank / "index.csv", index)
    remap = json.loads((V3 / "char_remap.json").read_text())
    assert all(r["character_id"] in remap and r["character_id"] == ids[r["character"]] for r in rows)
    cfg = json.loads((SRC / "s4.json").read_text())
    for name in ("char_remap", "callig_remap", "font_remap"):
        field = name + "_json"
        target = OUT / (name + ".json")
        shutil.copyfile(cfg[field], target)
        cfg[field] = str(target)
    cfg.update(
        output="runs/clean7/S4",
        data_csv=str(OUT / "train.csv"),
        latent_shards_dir=str(OUT / "latents"),
        std_soft_root=str(bank),
    )
    (OUT / "s4.json").write_text(json.dumps(cfg, indent=2))
    gather(rows)
    audit = OUT / "audit"
    audit.mkdir()
    for name in ["sample.csv", "sample.png", "risk.csv", "risk.png"]:
        shutil.copyfile(WORK / name, audit / name)
    excluded = []
    for q in read(SRC / "quality.csv"):
        key = q["img_id"]
        if q["slot"].endswith("_草"):
            reason = "cursive"
        elif key in HOLD:
            reason = HOLD[key]
        elif q["status"] != "keep":
            reason = q["status"] + "|" + q["reason"]
        else:
            continue
        excluded.append(dict(img_id=key, reason=reason))
    write(audit / "excluded.csv", excluded)
    assert len(rows) + len(excluded) == 124486
    summary = dict(
        rows=len(rows),
        slots=Counter(r["slot_name"] for r in rows),
        chars=len({r["character"] for r in rows}),
        std=len(index),
        edits=len(edits),
        excluded=Counter(r["reason"].split("|")[0] for r in excluded),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
