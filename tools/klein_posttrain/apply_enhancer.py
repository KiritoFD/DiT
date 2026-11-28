# -*- coding: utf-8 -*-
"""C 路线推理端：把 Enhancer 批量套在一个 PNG 目录上（保持相对路径/文件名）。

用法:
  python -m tools.klein_posttrain.apply_enhancer --ckpt .../enh_0015000.pt \
      --in assets/klein_posttrain_20261116/eval/pt_A/eval_samples_ctrl/... --out .../pt_A_enh
推理输入不加扰动（扰动只在训练侧模拟 S4 输出分布）。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .train_enhancer import Enhancer


def load_model(ckpt_path, device='cuda'):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = Enhancer().to(device).eval().requires_grad_(False)
    model.load_state_dict(ck['model'])
    return model, ck.get('config', {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    model, _ = load_model(a.ckpt)
    files = sorted(p for p in src.rglob('*.png'))
    if not files:
        raise ValueError(f'no PNGs under {src}')
    done = out / '.apply_done.json'
    if done.exists() and json.loads(done.read_text())['n'] == len(files):
        print('[apply] already done, skip', flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for begin in range(0, len(files), a.batch):
            part = files[begin:begin + a.batch]
            imgs = []
            for p in part:
                im = Image.open(p).convert('RGB')
                if im.size != (256, 256):
                    im = im.resize((256, 256), Image.BICUBIC)
                imgs.append(np.asarray(im, copy=True).astype(np.float32) / 127.5 - 1)
            x = torch.from_numpy(np.stack(imgs).transpose(0, 3, 1, 2)).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                y = model(x)
            y = (y.float() * 127.5 + 127.5).round().clamp(0, 255).byte().cpu().numpy()
            for p, arr in zip(part, y):
                dst = out / p.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr.transpose(1, 2, 0)).save(dst)
            print(f'[apply] {begin + len(part)}/{len(files)}', flush=True)
    done.write_text(json.dumps(dict(n=len(files), ckpt=a.ckpt)))
    print(f'[apply] DONE -> {out}', flush=True)


if __name__ == '__main__':
    main()
