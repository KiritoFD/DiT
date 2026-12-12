"""Reconstruct the selected pre-edit rows and check every new training condition."""

import csv
import json
from pathlib import Path

root = Path("runs/pred_bias_1212")
out = root / "denoised_v1"
cfg = json.loads((root / "raw_binary_v3/s4.json").read_text())
base = {r["img_id"]: r for r in csv.DictReader((root / "raw_binary_v2/train.csv").open())}
rows = list(csv.DictReader((out / "train.csv").open()))
remap = json.loads(Path(cfg["char_remap_json"]).read_text())
bank = Path(cfg["std_soft_root"])
std = {(r["script_id"], r["character"]): r["path"] for r in csv.DictReader((bank / "index.csv").open())}
original, changes = [], []
for i, r in enumerate(rows):
    k = r["img_id"]
    old = base[k]
    assert old["script_id"] == r["script_id"] and old["slot_name"] == r["slot_name"]
    assert r["character_id"] in remap and (bank / std[r["script_id"], r["character"]]).is_file()
    original.append(dict(r, character=old["character"], character_id=old["character_id"]))
    if old["character"] != r["character"]:
        changes.append(
            dict(
                row=i,
                img_id=k,
                before=old["character"],
                after=r["character"],
                old_id=old["character_id"],
                new_id=r["character_id"],
            )
        )
for name, records in [("before_labels.csv", original), ("corrections.csv", changes)]:
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
cfg.update(output=str(out / "S4"), latent_shards_dir=str(out / "latents"), data_csv=str(out / "train.csv"))
(out / "s4.json").write_text(json.dumps(cfg, indent=2))
print(len(rows), len(changes), len(set((r["script_id"], r["character"]) for r in rows)))
