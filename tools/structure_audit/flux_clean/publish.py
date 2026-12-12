"""Publish a separate training manifest and additive STD bank on the 3090."""

import csv
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from variants import CFG, STD, glyph, read_csv

out = Path("runs/pred_bias_1212/raw_binary_v3")
rows = read_csv(CFG["data_csv"])
by_id = {r["img_id"]: r for r in rows}
master = {r["img_id"]: r for r in read_csv("data_audit/manifests/master.csv")}
assert len(rows) == len(by_id) == 124486 and by_id.keys() == master.keys()
ids = {r["character"]: r["character_id"] for r in rows}
remap = json.loads(Path(CFG["char_remap_json"]).read_text())
index = read_csv(STD / "index.csv")
paths = {(r["script_id"], r["character"]): r["path"] for r in index}
edits = []
bank = out / "std_bbox64"
out.mkdir(exist_ok=False)
shutil.copytree(STD, bank)
for line in Path(__file__).with_name("reviewed.txt").read_text().splitlines():
    key, (old, new) = line.split()
    r = by_id[key]
    sid = r["script_id"]
    assert r["character"] == old and old != new
    if new not in ids:
        ids[new] = str(max(map(int, remap)) + 1)
        remap[ids[new]] = max(remap.values()) + 1
    if (sid, new) not in paths:
        src = glyph(sid, new)
        rel = f"{sid}/{src.name}"
        shutil.copyfile(src, bank / rel)
        paths[sid, new] = rel
        index.append(dict(script_id=sid, character=new, path=rel))
    before, after = paths[sid, old], paths[sid, new]
    a, b = [Image.open(bank / p).convert("L") for p in (before, after)]
    assert a.size == b.size == (64, 64) and b.getextrema() == (0, 255) and a.tobytes() != b.tobytes()
    edits.append(
        dict(
            img_id=key,
            script_id=sid,
            before=old,
            after=new,
            old_id=ids[old],
            new_id=ids[new],
            old_std=before,
            new_std=after,
        )
    )
    r.update(character=new, character_id=ids[new])
assert all(
    ids[r["character"]] == r["character_id"] in remap and (bank / paths[r["script_id"], r["character"]]).is_file()
    for r in rows
)
for path, records in [
    (bank / "index.csv", index),
    (out / "corrections.csv", edits),
    (out / "train_corrected.csv", rows),
]:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
(out / "char_remap.json").write_text(json.dumps(remap))
CFG.update(
    data_csv=str(out / "train_corrected.csv"),
    std_soft_root=str(bank),
    char_remap_json=str(out / "char_remap.json"),
    output=str(out / "S4"),
)
(out / "s4.json").write_text(json.dumps(CFG, indent=2))
print(len(rows), len(edits), len(index), len(remap))
font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18, index=2)
for start in range(0, len(edits), 20):
    group = edits[start : start + 20]
    sheet = Image.new("RGB", (1440, 48 + ((len(group) + 3) // 4) * 120), "#e8eff4")
    draw = ImageDraw.Draw(sheet)
    for i, e in enumerate(group):
        x, y = 8 + i % 4 * 360, 48 + i // 4 * 120
        key = e["img_id"]
        draw.text(
            (x, y), f"{key}   {by_id[key]['slot_name']}    {e['before']} → {e['after']}", font=font, fill="#163952"
        )
        for j, p in enumerate(
            [master[key]["raw_scan_path"], master[key]["cleaned_path"], bank / e["old_std"], bank / e["new_std"]]
        ):
            if i < 4:
                draw.text((x + j * 86, 10), ["原扫描", "Flux", "旧 STD", "新 STD"][j], font=font, fill="#146056")
            im = Image.open(p).convert("L")
            sheet.paste((ImageOps.invert(im) if j >= 2 else im).resize((82, 82)), (x + j * 86, y + 31))
    sheet.save(out / f"review{start}.png")
