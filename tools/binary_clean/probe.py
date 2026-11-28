"""Same-source 32-image comparison against the existing FLUX experiment."""
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from algorithm import clean


def main():
    root = Path('data/binary_clean_probe')
    output = root / 'output'
    output.mkdir(exist_ok=True)
    rows = json.loads(Path('data/flux_clean_preview/preview.json').read_text(encoding='utf-8'))
    records = []
    cv2.setNumThreads(1)
    for i, row in enumerate(rows):
        with Image.open(root / 'source' / ('%02d.png' % i)) as im:
            rgb = np.asarray(im.convert('RGB'))
        began = time.perf_counter()
        binary, soft, baseline, info = clean(rgb)
        elapsed = time.perf_counter() - began
        for suffix, array in [('binary', binary), ('soft', soft), ('otsu', baseline)]:
            Image.fromarray(array).save(output / ('%02d_%s.png' % (i, suffix)))
        # Negation pairs check polarity invariance, not recognition accuracy.
        inverse, _, _, _ = clean(255-rgb)
        a, b = binary < 128, inverse < 128
        polarity_iou = float((a & b).sum() / max(1, (a | b).sum()))
        records.append(dict(index=i, author=row['author'], char=row['char'], script=row['script'],
                            seconds=elapsed, negation_pair_iou=polarity_iou, **info))
    with (root / 'results.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = dict(images=len(records), inverted=sum(r['inverted'] for r in records),
                   total_cpu_seconds=sum(r['seconds'] for r in records),
                   mean_ms=np.mean([r['seconds'] for r in records])*1000,
                   median_negation_iou=float(np.median([r['negation_pair_iou'] for r in records])),
                   min_negation_iou=min(r['negation_pair_iou'] for r in records),
                   note='Local CPU, 1 OpenCV thread; algorithm timing excludes decode/save; sample is not a full-dataset benchmark')
    (root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 19)
    small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
    for page in range(4):
        canvas = Image.new('RGB', (1200, 980), '#eeeeee')
        draw = ImageDraw.Draw(canvas)
        for j, i in enumerate(range(page*8, (page+1)*8)):
            x, y = j % 2 * 600, j // 2 * 245
            r = records[i]
            draw.text((x+3, y), f"#{i:02d} {r['author']} {','.join(json.loads(r['char']))}  反相={r['inverted']}", font=font, fill='black')
            paths = [root/'source'/('%02d.png'%i), output/('%02d_otsu.png'%i), output/('%02d_binary.png'%i),
                     Path('data/flux_uniform_experiment/uniform_prompt_experiment')/('%02d.png'%i)]
            for k, path in enumerate(paths):
                with Image.open(path) as im:
                    tile = ImageOps.pad(im.convert('RGB'), (140, 180), color='white')
                    canvas.paste(tile, (x+3+k*148, y+29))
                draw.text((x+3+k*148, y+214), ['原图', '反色+Otsu', '保守清洗', 'FLUX'][k], font=small, fill='black')
        canvas.save(root/('comparison_page%d.png'%(page+1)))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
