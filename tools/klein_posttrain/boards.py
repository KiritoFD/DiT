# -*- coding: utf-8 -*-
"""P5 盲评板：把各臂样图做成匿名并排对比 + 一张带标签的参考大图。

盲评: --pair A=base:pt_A 形式，每行随机决定左右序（seed 固定可复现），落盘
boards/<pair>/page_*.png + index.html + key.json（key 单独放，盲评时不要看）。
参考: boards/reference_grid.png —— 行=抽样样本，列=[GT, base, base_enh, pt_A0, pt_A, pt_A_enh, pt_B, pt_B_enh]。
样图布局: <arm_dir>/g{i}.png 与 gt{i}.png（runtime evaluate / in_mem_eval 落盘布局）。
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ARMS_GRID = ['base', 'base_enh', 'pt_A0', 'pt_A', 'pt_A_enh', 'pt_B', 'pt_B_enh']


def _indices(dirs, n, seed):
    common = None
    for d in dirs:
        p = Path(d)
        idx = {int(f.stem[1:]) for f in p.glob('g*.png')}
        common = idx if common is None else (common & idx)
    idx = sorted(common)
    rng = random.Random(seed)
    if len(idx) > n:
        idx = rng.sample(idx, n)
        idx.sort()
    return idx


def _thumb(path, size):
    im = Image.open(path).convert('RGB')
    if im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC)
    return im


def blind_pair(arm_l, arm_r, name, n, seed, out_root, thumb=256):
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    idx = _indices([arm_l, arm_r], n, seed)
    key = []
    rng = random.Random(seed + 777)
    per_page = 4
    pages = []
    for start in range(0, len(idx), per_page):
        rows = idx[start:start + per_page]
        sheet = Image.new('RGB', (2 * thumb + 80, per_page * (thumb + 24)), 'white')
        draw = ImageDraw.Draw(sheet)
        for k, i in enumerate(rows):
            flip = rng.random() < 0.5
            left, right = (arm_l, arm_r) if not flip else (arm_r, arm_l)
            sheet.paste(_thumb(Path(left) / f'g{i}.png', thumb), (40, k * (thumb + 24)))
            sheet.paste(_thumb(Path(right) / f'g{i}.png', thumb), (thumb + 40, k * (thumb + 24)))
            draw.text((4, k * (thumb + 24) + thumb // 2), f'{i}', fill='black')
            key.append(dict(index=i, left=Path(left).name, right=Path(right).name))
        page = out / f'page_{start//per_page:02d}.png'
        sheet.save(page)
        pages.append(page.name)
    (out / 'key.json').write_text(json.dumps(dict(pair=name, seed=seed, key=key),
                                             ensure_ascii=False, indent=2), encoding='utf-8')
    html = ['<html><head><meta charset="utf-8"><title>' + name + '</title></head><body>',
            '<h2>' + name + ' (匿名: 左右含义见 key.json，勿先看)</h2>']
    for p in pages:
        html.append(f'<img src="{p}" style="max-width:100%"><hr>')
    html.append('</body></html>')
    (out / 'index.html').write_text('\n'.join(html), encoding='utf-8')
    print(f'[boards] blind {name}: {len(idx)} rows, {len(pages)} pages -> {out}', flush=True)


def reference_grid(arm_dirs, idx, out_path, thumb=192):
    cols = ['GT'] + [a for a in ARMS_GRID if a in arm_dirs]
    sheet = Image.new('RGB', (len(cols) * (thumb + 8) + 60, len(idx) * (thumb + 8) + 20), 'white')
    draw = ImageDraw.Draw(sheet)
    for c, name in enumerate(cols):
        draw.text((c * (thumb + 8) + 70, 2), name, fill='black')
    for r, i in enumerate(idx):
        draw.text((4, r * (thumb + 8) + thumb // 2), f'{i}', fill='black')
        gt = Path(arm_dirs['base']) / f'gt{i}.png'
        if gt.exists():
            sheet.paste(_thumb(gt, thumb), (60 + 0 * (thumb + 8), 18 + r * (thumb + 8)))
        for c, name in enumerate(cols[1:], start=1):
            p = Path(arm_dirs[name]) / f'g{i}.png'
            if p.exists():
                sheet.paste(_thumb(p, thumb), (60 + c * (thumb + 8), 18 + r * (thumb + 8)))
    sheet.save(out_path)
    print(f'[boards] reference grid {len(idx)}x{len(cols)} -> {out_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', required=True, help='name=样图目录（含 g{i}.png/gt{i}.png）')
    ap.add_argument('--pairs', default='base:pt_A,base:pt_A0,base:pt_B,base_enh:pt_A_enh')
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--seed', type=int, default=90)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    arm_dirs = {}
    for item in a.arm:
        name, d = item.split('=', 1)
        arm_dirs[name] = Path(d)
    for name, d in arm_dirs.items():
        if not (d / 'gt0.png').exists():
            raise ValueError(f'arm {name}: gt0.png missing under {d} -- wrong sample dir?')
    out_root = Path(a.out); out_root.mkdir(parents=True, exist_ok=True)
    for item in a.pairs.split(','):
        l, r = item.split(':')
        if l not in arm_dirs or r not in arm_dirs:
            raise ValueError(f'pair {l}:{r} missing arm dirs')
        blind_pair(arm_dirs[l], arm_dirs[r], f'{a.seed}_{l}_vs_{r}', a.n, a.seed, out_root)
    idx = _indices(list(arm_dirs.values()), min(a.n, 24), a.seed)
    reference_grid(arm_dirs, idx, out_root / 'reference_grid.png')


if __name__ == '__main__':
    main()
