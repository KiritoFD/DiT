# -*- coding: utf-8 -*-
"""P5 图像集指标：对 PNG 目录（如 Enhancer 增强后的模型输出）算 vs GT 的指标。

输入 pairs: name=预测目录:GT目录。GT 目录是 runtime evaluate 的样图目录
（gt{i}.png 与 g{i}.png 同布局），增强目录文件名与预测目录一致（g{i}.png）。
指标: SSIM(灰度,高斯窗)、LPIPS(alex)、ink-IoU(0.5 阈值)、双方墨量、边缘强度。
输出 summary.json + per_image.csv。基座四臂的原始输出指标直接用 evaluate.py 的
result.json（in_mem 协议），本脚本只服务 Enhancer 交叉测试等 PNG 集合。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .imgops import grad_mag, ink_iou_t, luma01, ssim_pair


def _load(dir_path, name, limit):
    p = Path(dir_path) / name
    if not p.exists():
        return None
    im = Image.open(p).convert('RGB')
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.BICUBIC)
    return np.asarray(im, copy=True).astype(np.float32) / 127.5 - 1


def evaluate_set(pred_dir, gt_dir, device, batch=32):
    pairs = []
    i = 0
    while (Path(gt_dir) / f'gt{i}.png').exists() and (Path(pred_dir) / f'g{i}.png').exists():
        pairs.append(f'g{i}.png')
        i += 1
        if i >= 2000:
            break
    if not pairs:
        raise ValueError(f'no paired images under {pred_dir} / {gt_dir}')
    import lpips
    perceptual = lpips.LPIPS(net='alex', verbose=False).to(device).eval().requires_grad_(False)
    rows = []
    for begin in range(0, len(pairs), batch):
        part = pairs[begin:begin + batch]
        pred = torch.from_numpy(np.stack([_load(pred_dir, n, None) for n in part])
                                .transpose(0, 3, 1, 2)).to(device)
        gt = torch.from_numpy(np.stack([_load(gt_dir, n.replace('g', 'gt', 1), None) for n in part])
                              .transpose(0, 3, 1, 2)).to(device)
        lp, ssim, iou, ep, eg, mp, mg = [], [], [], [], [], [], []
        for k in range(len(part)):
            lp.append(float(perceptual(pred[k:k + 1], gt[k:k + 1]).mean()))
            ssim.append(float(ssim_pair(luma01(pred[k:k + 1]), luma01(gt[k:k + 1]))))
            iou.append(float(ink_iou_t(luma01(pred[k:k + 1]), luma01(gt[k:k + 1]))))
            ep.append(float(grad_mag(luma01(pred[k:k + 1])).mean()))
            eg.append(float(grad_mag(luma01(gt[k:k + 1])).mean()))
            mp.append(float((1 - luma01(pred[k:k + 1])).mean()))
            mg.append(float((1 - luma01(gt[k:k + 1])).mean()))
        for k, name in enumerate(part):
            rows.append(dict(image=name, ssim=ssim[k], lpips=lp[k], ink_iou=iou[k],
                             edge_pred=ep[k], edge_gt=eg[k], ink_pred=mp[k], ink_gt=mg[k]))
    def mean(key):
        return float(np.mean([r[key] for r in rows]))
    return dict(n=len(rows), ssim=mean('ssim'), lpips=mean('lpips'), ink_iou=mean('ink_iou'),
                edge_pred=mean('edge_pred'), edge_gt=mean('edge_gt'),
                ink_pred=mean('ink_pred'), ink_gt=mean('ink_gt')), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', action='append', required=True, help='name=pred_dir:gt_dir')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    summary = {}
    per_rows = []
    for item in a.pair:
        name, spec = item.split('=', 1)
        pred_dir, gt_dir = spec.split(':', 1)
        s, rows = evaluate_set(pred_dir, gt_dir, device)
        summary[name] = s
        for r in rows:
            per_rows.append(dict(set=name, **r))
        print(f"[metrics] {name}: {json.dumps(s)}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding='utf-8')
    with open(out / 'per_image.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
        w.writeheader()
        w.writerows(per_rows)
    print(f'[metrics] wrote {out}/summary.json', flush=True)


if __name__ == '__main__':
    main()
