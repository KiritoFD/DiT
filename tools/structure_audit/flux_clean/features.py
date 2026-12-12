"""Audit original labels with held-out corrections and cross-writer exemplars."""

from collections import defaultdict
import csv
import json
import numpy as np
from variants import OUT, glyph, read_csv, load_gray
from tools.pred_bias.glyph.extract import descriptor

root = OUT.parent / "raw_binary_v2"
rows = read_csv(root / "train.csv")
assert [r["img_id"] for r in rows] == [r["img_id"] for r in read_csv("data_audit/manifests/master.csv")]
known = {r["img_id"]: r["after"] for r in read_csv(root / "corrections.csv")}
features = np.load(root / "shapes.npy")
views = np.load(OUT.parent / "glyph/views/features.npy")
flux = views[:, 2].copy()
for i in json.loads((OUT.parent / "glyph/views/rejects.json").read_text()):
    flux[int(i)] = views[int(i), 1]
pairs = defaultdict(set)
digits = "零〇 一壹 二贰貳貮 三叁參叄 四肆 五伍 六陆陸 七柒 八捌 九玖 十拾 百佰 千仟 万萬 亿億".split()
for a, chars in json.loads((OUT / "trad.json").read_text()).items():
    for b in chars:
        pairs[a].add(b)
        pairs[b].add(a)
for group in digits:
    for a in group:
        pairs[a].update(group)
refs = defaultdict(list)
for i, r in enumerate(rows):
    if r["img_id"] not in known:
        refs[r["script_id"], r["character"]].append(i)
masks = {}
results = []
for i, r in enumerate(rows):
    sid, a, k = r["script_id"], r["character"], r["img_id"]
    if not pairs[a]:
        continue
    for b in sorted(pairs[a] - {a}):
        for c in (a, b):
            if (sid, c) not in masks:
                p = glyph(sid, c)
                masks[sid, c] = descriptor(255 - load_gray(p)) if p.exists() else None
        if masks[sid, b] is None:
            continue
        diff = masks[sid, b] - masks[sid, a]
        raw_gain, flux_gain = float(features[i] @ diff), float(flux[i] @ diff)
        votes = []
        for c in (a, b):
            idx = [j for j in refs[sid, c] if rows[j]["calligrapher"] != r["calligrapher"]]
            if len(idx) >= 3:
                votes.append(float(np.sort(features[idx] @ features[i])[-3:].mean()))
        nn = votes[1] - votes[0] if len(votes) == 2 else 0.0
        results.append(
            dict(
                img_id=k,
                old=a,
                new=b,
                number=int(any(a in g and b in g for g in digits)),
                raw=raw_gain,
                flux=flux_gain,
                neighbors=nn,
                supported=int(len(votes) == 2),
                dual=min(raw_gain, flux_gain),
                joint=min(raw_gain, flux_gain) + nn,
            )
        )
with (OUT / "features.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
print(len(results), len({x["img_id"] for x in results}), sum(x["number"] for x in results))
for metric in ("raw", "dual", "joint"):
    best = {}
    for x in sorted(results, key=lambda x: x[metric]):
        best[x["img_id"]] = x
    for limit in (500, 2000):
        hits = list(best.values())
        hits.sort(key=lambda x: x[metric], reverse=True)
        print(metric, limit, sum(known.get(x["img_id"]) == x["new"] for x in hits[:limit]))
    for cutoff in [0, 0.05, 0.1]:
        hits = [x for x in best.values() if x[metric] > cutoff]
        print(metric, cutoff, len(hits), sum(known.get(x["img_id"]) == x["new"] for x in hits))
print("eligible", sum(known.get(x["img_id"]) == x["new"] for x in results))

from PIL import Image, ImageDraw, ImageFont, ImageOps

sources = {r["img_id"]: r for r in read_csv("data_audit/manifests/master.csv")}
seen = set(known)
seen.update(r["img_id"] for r in read_csv(OUT.parent / "raw_binary_v3/corrections.csv"))
sheet = Image.new("RGB", (1440, 648), "#e8eff4")
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 17, index=2)
i = 0
for x in sorted(results, key=lambda x: x["joint"], reverse=True):
    k = x["img_id"]
    if not x["number"] or k in seen:
        continue
    seen.add(k)
    r = sources[k]
    a, b = x["old"], x["new"]
    left, top = 8 + i % 4 * 360, 48 + i // 4 * 120
    draw.text((left, top), f"{k}   {a} → {b}  待核  {x['joint']:+.3f}", font=font, fill="#163952")
    for j, p in enumerate([r["raw_scan_path"], r["cleaned_path"], glyph(r["script_id"], a), glyph(r["script_id"], b)]):
        if i < 4:
            draw.text((left + j * 86, 10), ["原扫描", "Flux", "当前 STD", "候选 STD"][j], font=font, fill="#146056")
        im = Image.open(p).convert("L")
        sheet.paste((ImageOps.invert(im) if j >= 2 else im).resize((82, 82)), (left + j * 86, top + 31))
    i += 1
    if i == 20:
        break
sheet.save(OUT / "numbers.png")
