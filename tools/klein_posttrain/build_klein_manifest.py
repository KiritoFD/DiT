# -*- coding: utf-8 -*-
"""P0a — 逐行给 train.csv 配 Klein 编辑图并打字形保真分。

对每行算二值 ink-IoU（GT vs Klein）与双方墨量；qualified = IoU>=threshold 且
双方墨量在合理窗口内。产物（均落 plan['root'] 下）:
  manifest.csv        img_id,gt_path,klein_path,ink_iou,mass_gt,mass_kl,qualified
  manifest_encode.csv 仅 img_id,image_path(=Klein png)，喂 encode_aug_latents.py
  manifest_report.json 直方图/分位数/合格统计
  fallback_preview.png 最差 32 行 GT|Klein 并排预览（人工抽查用）
"""
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from .imgops import ink_iou_np


def _score(task):
    gt_path, kl_path = task
    gt = np.asarray(Image.open(gt_path).convert('RGB'))
    kl = np.asarray(Image.open(kl_path).convert('RGB'))
    iou, mg, mk = ink_iou_np(gt, kl)
    return iou, mg, mk


def run(plan, threshold):
    root = Path(plan['root'])
    train_csv = plan['train_csv']['path']
    klein_dir = Path(plan['klein_dir'])
    rows = list(csv.DictReader(open(train_csv, encoding='utf-8-sig')))
    tasks, missing = [], []
    for r in rows:
        gt = r['image_path']
        kl = klein_dir / f"{r['img_id']}.png"
        if not Path(gt).exists():
            missing.append(('gt', gt))
        elif not kl.exists():
            missing.append(('klein', str(kl)))
        else:
            tasks.append((gt, str(kl)))
    if missing:
        raise ValueError(f'{len(missing)} rows missing images, e.g. {missing[:3]}')
    print(f"[manifest] {len(rows)} rows, scoring...", flush=True)
    with Pool(min(16, os_cpu())) as pool:
        scores = pool.map(_score, tasks, chunksize=64)

    ious = np.array([s[0] for s in scores])
    mass_gt = np.array([s[1] for s in scores])
    mass_kl = np.array([s[2] for s in scores])
    qualified = (ious >= threshold) & (mass_kl >= .01) & (mass_kl <= .8) & (mass_gt >= .005)
    with open(root / 'manifest.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['img_id', 'gt_path', 'klein_path', 'ink_iou', 'mass_gt', 'mass_kl', 'qualified'])
        for r, (gt, kl), iou, mg, mk, q in zip(rows, tasks, ious, mass_gt, mass_kl, qualified):
            w.writerow([r['img_id'], gt, kl, f'{iou:.6f}', f'{mg:.6f}', f'{mk:.6f}', int(q)])
    with open(root / 'manifest_encode.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['img_id', 'image_path'])
        for r, (_, kl) in zip(rows, tasks):
            w.writerow([r['img_id'], kl])

    qs = np.linspace(0, 100, 11)
    hist, edges = np.histogram(ious, bins=20, range=(0, 1))
    report = dict(
        n=len(rows), threshold=threshold, qualified=int(qualified.sum()),
        fallback=int(len(rows) - qualified.sum()),
        iou_percentiles={f'{q:g}': float(np.percentile(ious, q)) for q in qs},
        iou_histogram=dict(edges=[float(e) for e in edges], counts=[int(c) for c in hist]),
        mass_kl_mean=float(mass_kl.mean()), mass_gt_mean=float(mass_gt.mean()))
    (root / 'manifest_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    _fallback_board(root, rows, tasks, ious, qualified)
    print(f"[manifest] qualified {int(qualified.sum())}/{len(rows)} "
          f"(threshold={threshold}); IoU p10={np.percentile(ious,10):.3f} "
          f"p50={np.percentile(ious,50):.3f} p90={np.percentile(ious,90):.3f}", flush=True)
    return report


def _fallback_board(root, rows, tasks, ious, qualified, n=32):
    """最差 n 行的 GT|Klein 并排预览板。"""
    from PIL import Image, ImageDraw
    idx = np.argsort(ious)[:n]
    thumb = 128
    cols = 8
    rows_n = (n + cols - 1) // cols
    sheet = Image.new('RGB', (cols * 2 * thumb, rows_n * (thumb + 12)), 'white')
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(idx):
        gt = Image.open(tasks[i][0]).convert('RGB').resize((thumb, thumb))
        kl = Image.open(tasks[i][1]).convert('RGB').resize((thumb, thumb))
        x = (k % cols) * 2 * thumb
        y = (k // cols) * (thumb + 12)
        sheet.paste(gt, (x, y))
        sheet.paste(kl, (x + thumb, y))
        draw.text((x + 2, y + thumb + 1), f"iou {ious[i]:.2f} q{int(qualified[i])}", fill='black')
    sheet.save(root / 'fallback_preview.png')


def os_cpu():
    import os
    return os.cpu_count() or 8


if __name__ == '__main__':
    raise SystemExit('run via tools.klein_posttrain.p0_prepare')
