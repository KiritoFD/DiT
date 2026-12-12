"""Retrieve shape mismatches for visual adjudication, without OCR."""
import csv
import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from tools.pred_bias.binary.build import ROOT


def sheet(rows, candidates, path):
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18, index=2)
    sheet = Image.new("L", (10*114, 128*((len(candidates)+9)//10)), 225)
    draw = ImageDraw.Draw(sheet)
    for k, (idx, char) in enumerate(candidates):
        r = rows[idx]
        x, y = k%10*114, k//10*128
        with Image.open(r["image_path"]) as im:
            sheet.paste(ImageOps.pad(im, (108, 96)), (x+3, y+2))
        draw.text((x+1, y+98), f"{idx} {r['character']}{char}", font=font, fill=0)
    sheet.save(path)


def main():
    with (ROOT / "train.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    x = np.load(ROOT / "shapes.npy")
    candidates = []
    for script in ("0", "3", "8"):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            if r["script_id"] == script:
                groups[r["character"]].append(i)
        chars = [c for c, ids in groups.items() if len(ids) >= 4]
        centers = np.stack([x[groups[c]].mean(0) for c in chars])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        ids = np.concatenate([groups[c] for c in chars])
        origins = np.repeat(np.arange(len(chars)), [len(groups[c]) for c in chars])
        for b in range(0, len(ids), 1024):
            indices, src = ids[b:b+1024], origins[b:b+1024]
            score = x[indices] @ centers.T
            current = score[np.arange(len(src)), src]
            pred = score.argmax(1)
            for k in np.flatnonzero(pred != src):
                j = int(indices[k])
                best = float(score[k, pred[k]])
                candidates.append((j, chars[pred[k]], best - float(current[k]), best))
    candidates.sort(key=lambda a: -a[2])
    with (ROOT / "candidates.csv").open("w") as stream:
        csv.writer(stream).writerows(candidates)
    for page in range(4):
        sheet(rows, [(i,c) for i,c,_,_ in candidates[page*100:page*100+100]], ROOT / f"page{page}.png")
    with open("data_audit/manifests/master.csv") as stream:
        aliases = [json.loads(r["jdj_chars_json"] or "[]") for r in csv.DictReader(stream)]
    eligible = [(i,c) for i,c,_,_ in candidates if c in aliases[i]]
    sheet(rows, eligible[:100], ROOT / "aliases.png")
    print(len(candidates), len(eligible))


if __name__ == "__main__":
    main()
